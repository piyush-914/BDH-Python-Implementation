import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


class RoPEPositionalEncoding(nn.Module):

    def __init__(self, d: int, max_len: int = 10000):
        super().__init__()
        self.d = d
        # Create frequency bands
        inv_freq = 1.0 / (10000 ** (torch.arange(0, d, 2).float() / d))
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Apply RoPE to input tensor."""
        # x: (B, H, T, n//H)
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)

        cos = emb.cos()[:, None, :]  # (T, 1, d)
        sin = emb.sin()[:, None, :]  # (T, 1, d)

        # Rotate pairs of features
        x1 = x[..., ::2]
        x2 = x[..., 1::2]

        rotated = torch.stack([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], dim=-1)

        return rotated.flatten(-2)


class LinearAttentionWithState(nn.Module):

    def __init__(self, d: int, n_per_head: int, use_rope: bool = True):
        super().__init__()
        self.d = d
        self.n_per_head = n_per_head
        self.use_rope = use_rope

        if use_rope:
            self.rope = RoPEPositionalEncoding(d)

        
        self.register_buffer(
            'rho',
            torch.zeros(n_per_head, d),
            persistent=False  # Don't save in checkpoint
        )

    def reset_state(self):
        """Reset state between different narratives."""
        self.rho.zero_()

    def forward(
            self,
            Q: torch.Tensor,  # (B, H, T, n//H)
            K: torch.Tensor,  # (B, H, T, n//H)
            V: torch.Tensor,  # (B, H, T, d)
            update_state: bool = True
    ) -> torch.Tensor:
        """
        Linear attention with state updates.

        Key insight from paper Section 3.2:
        a*_t = Σ(v*_τ x_τ^T U^(t-τ)) x_t

        This is implemented as:
        1. Update state: ρ += v ⊗ x^T (Hebbian rule)
        2. Query state: a = ρ @ x
        """
        B, H, T, n_h = Q.shape

        # Apply RoPE for temporal decay (ALiBi alternative)
        if self.use_rope:
            Q_rot = self.rope(Q, T)
            K_rot = self.rope(K, T)
        else:
            Q_rot = Q
            K_rot = K

        # Output accumulator
        output = torch.zeros(B, H, T, self.d, device=Q.device)

        # Process each timestep sequentially (crucial for state)
        for t in range(T):
            q_t = Q_rot[:, :, t, :]  # (B, H, n//H)
            k_t = K_rot[:, :, t, :]  # (B, H, n//H)
            v_t = V[:, :, t, :]  # (B, H, d)

            # Query current state: a_t = ρ @ q_t
            # ρ shape: (n//H, d)
            # q_t shape: (B, H, n//H)
            # output: (B, H, d)
            a_t = torch.einsum('nd,bhn->bhd', self.rho, q_t)
            output[:, :, t, :] = a_t

            # Update state with Hebbian rule: ρ += v_t ⊗ k_t^T
            # This is the KEY innovation from BDH paper!
            if update_state:
                # Average over batch for single state
                v_avg = v_t.mean(dim=0)  # (H, d)
                k_avg = k_t.mean(dim=0)  # (H, n//H)

                # Outer product update: ρ += v ⊗ k^T
                for h in range(H):
                    self.rho += torch.outer(k_avg[h], v_avg[h])

                # Optional: Decay old state (ALiBi-like)
                self.rho *= 0.99

        return output


class ReLULowRank(nn.Module):
    """
    ReLU-lowrank feedforward network from BDH paper Section 5.2.

    This implements: x_new = (D @ E @ x_old)+
    where D ∈ ℝ^(n×d), E ∈ ℝ^(d×n)

    Key properties:
    - Creates sparse positive activations (~5% sparsity)
    - Enables modular graph structure to emerge
    - Supports in-cluster signal propagation
    """

    def __init__(self, n: int, d: int, H: int):
        super().__init__()
        self.n = n
        self.d = d
        self.H = H
        self.n_per_head = n // H

        # Encoder: n → d (shared across heads)
        self.encoder = nn.Parameter(
            torch.zeros(n, d).normal_(std=0.02)
        )

        # Decoder: d → n (per head)
        self.decoder = nn.Parameter(
            torch.zeros(H, d, self.n_per_head).normal_(std=0.02)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: (D @ E @ x)+

        Args:
            x: (B, 1, T, n) or (B, H, T, n//H)
        Returns:
            (B, H, T, n//H) with sparse positive activations
        """
        B, _, T, _ = x.shape

        # Reshape to separate heads if needed
        if x.shape[1] == 1:
            x = x.reshape(B, self.H, T, self.n_per_head)

        # E @ x: (n, d) @ (B, H, T, n//H) → (B, H, T, d)
        # We need to handle heads properly
        x_flat = x.reshape(B, T, self.n)  # Flatten heads
        hidden = x_flat @ self.encoder  # (B, T, d)
        hidden = hidden.unsqueeze(1)  # (B, 1, T, d)

        # D @ hidden: (H, d, n//H) @ (B, 1, T, d) → (B, H, T, n//H)
        output = torch.einsum('hdn,bhtd->bhtn', self.decoder, hidden)

        # ReLU creates sparsity (key BDH property!)
        output = F.relu(output)

        return output


class BDHLayer(nn.Module):
    """
    Single layer of BDH-GPU architecture.
    Implements Equation (8) from paper Section 3.2.
    """

    def __init__(self, n: int, d: int, H: int, dropout: float = 0.1):
        super().__init__()
        self.n = n
        self.d = d
        self.H = H

        # Layer norm (non-parametric as in paper)
        self.ln = nn.LayerNorm(d, elementwise_affine=False, bias=False)

        # ReLU-lowrank for x and y paths
        self.ff_x = ReLULowRank(n, d, H)
        self.ff_y = ReLULowRank(n, d, H)

        # Linear attention with state
        self.attention = LinearAttentionWithState(d, n // H)

        self.dropout = nn.Dropout(dropout)

    def forward(
            self,
            v_ast: torch.Tensor,  # (B, 1, T, d)
            update_state: bool = True
    ) -> torch.Tensor:
        """
        Single layer forward pass.

        Following paper Eq. (8):
        1. x_l = x_{l-1} + (D_x @ v*_{l-1})+
        2. a*_l = LinearAttention(x_l, ρ_{l-1})
        3. y_l = (D_y @ a*_l)+ ⊙ x_l
        4. v*_l = LN(y @ E)
        """
        B, _, T, _ = v_ast.shape

        # Step 1: x = ReLU-lowrank(v)
        x = self.ff_x(v_ast)  # (B, H, T, n//H)

        # Step 2: Linear attention
        # Prepare inputs for attention
        Q = x  # Use x as query
        K = x  # Use x as key
        V = v_ast.expand(B, self.H, T, self.d)  # Expand v to heads

        a_ast = self.attention(Q, K, V, update_state=update_state)
        a_ast = self.ln(a_ast)  # (B, H, T, d)

        # Step 3: y with multiplicative gating (⊙)
        y = self.ff_y(a_ast) * x  # Element-wise multiplication
        y = self.dropout(y)

        # Step 4: Project back and residual
        # Reshape y to (B, 1, T, n)
        y_flat = y.reshape(B, 1, T, self.n)

        # Use encoder as projection back to d
        # We need a learnable projection here
        # For simplicity, use the encoder transpose
        v_new = y_flat @ self.ff_x.encoder  # (B, 1, T, d)
        v_new = self.ln(v_new)

        # Residual connection
        v_out = v_ast + v_new
        v_out = self.ln(v_out)

        return v_out


class BDHNarrativeModel(nn.Module):
    """
    Complete BDH model for narrative consistency checking.

    Architecture overview:
    1. Token embedding
    2. L layers of BDH
    3. Classification head

    Key innovations for narrative task:
    - Processes novel chunks sequentially
    - Maintains state (ρ) across chunks
    - Checks backstory consistency via state comparison
    """

    def __init__(
            self,
            vocab_size: int,
            n: int = 32768,
            d: int = 256,
            L: int = 8,
            H: int = 4,
            dropout: float = 0.1
    ):
        super().__init__()
        self.n = n
        self.d = d
        self.L = L
        self.H = H

        # Token embedding
        self.token_embed = nn.Embedding(vocab_size, d)

        # BDH layers
        self.layers = nn.ModuleList([
            BDHLayer(n, d, H, dropout) for _ in range(L)
        ])

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2)  # Binary: consistent/inconsistent
        )

        # Layer norm
        self.ln = nn.LayerNorm(d, elementwise_affine=False, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights following paper guidelines."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def reset_state(self):
        """Reset attention state between different narratives."""
        for layer in self.layers:
            layer.attention.reset_state()

    def forward(
            self,
            input_ids: torch.Tensor,  # (B, T)
            update_state: bool = True
    ) -> torch.Tensor:
        """
        Forward pass through BDH.

        Args:
            input_ids: Token IDs (B, T)
            update_state: Whether to update ρ state
        Returns:
            Final hidden state (B, T, d)
        """
        B, T = input_ids.shape

        # Token embedding
        x = self.token_embed(input_ids)  # (B, T, d)
        x = self.ln(x)
        x = x.unsqueeze(1)  # (B, 1, T, d)

        # Pass through BDH layers
        v_ast = x
        for layer in self.layers:
            v_ast = layer(v_ast, update_state=update_state)

        # Return final state
        return v_ast.squeeze(1)  # (B, T, d)

    def encode_sequence(
            self,
            input_ids: torch.Tensor,
            update_state: bool = True
    ) -> torch.Tensor:
        """Encode a sequence and return pooled representation."""
        hidden = self.forward(input_ids, update_state=update_state)

        # Pool over sequence (mean pooling)
        pooled = hidden.mean(dim=1)  # (B, d)

        return pooled

    def classify_consistency(
            self,
            novel_chunks: List[torch.Tensor],
            backstory_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Main method for consistency classification.

        Args:
            novel_chunks: List of token ID tensors for novel chunks
            backstory_ids: Token IDs for backstory (B, T)
        Returns:
            Logits (B, 2) for consistent/inconsistent
        """
        self.reset_state()

        # Process novel chunks sequentially
        # This builds up the ρ state with narrative constraints
        for chunk in novel_chunks:
            _ = self.forward(chunk, update_state=True)

        # Save novel state
        novel_state = self.get_state_representation()

        # Process backstory WITHOUT updating state
        # We want to see if it conflicts with accumulated state
        backstory_hidden = self.forward(
            backstory_ids,
            update_state=False
        )
        backstory_pooled = backstory_hidden.mean(dim=1)  # (B, d)

        # Compute state conflict measure
        # From paper Section 3.3: measure distance between states
        conflict = self.compute_state_conflict(
            novel_state,
            backstory_pooled
        )

        # Classify based on conflict
        logits = self.classifier(conflict)

        return logits

    def get_state_representation(self) -> torch.Tensor:
        """
        Extract current state representation from ρ matrices.
        Returns a single vector representing accumulated state.
        """
        states = []
        for layer in self.layers:
            # Get ρ matrix from each layer
            rho = layer.attention.rho  # (n//H, d)
            # Pool to single vector
            pooled = rho.mean(dim=0)  # (d,)
            states.append(pooled)

        # Concatenate and pool
        state_vector = torch.stack(states).mean(dim=0)  # (d,)
        return state_vector.unsqueeze(0)  # (1, d)

    def compute_state_conflict(
            self,
            novel_state: torch.Tensor,
            backstory_state: torch.Tensor
    ) -> torch.Tensor:
        """
        Measure conflict between novel and backstory states.

        Multiple measures from paper Section 3.3:
        1. Cosine distance
        2. L2 distance
        3. Combination
        """
        # Normalize
        novel_norm = F.normalize(novel_state, p=2, dim=-1)
        backstory_norm = F.normalize(backstory_state, p=2, dim=-1)

        # Cosine similarity
        cos_sim = (novel_norm * backstory_norm).sum(dim=-1, keepdim=True)
        cos_dist = 1 - cos_sim

        # L2 distance
        l2_dist = torch.norm(
            novel_state - backstory_state,
            p=2,
            dim=-1,
            keepdim=True
        )
        l2_dist = l2_dist / (torch.norm(novel_state) + 1e-8)

        # Combine measures
        conflict = torch.cat([
            cos_dist,
            l2_dist,
            novel_state - backstory_state  # Direct difference
        ], dim=-1)

        return conflict


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test model
    print("Testing BDH Narrative Model...")

    model = BDHNarrativeModel(
        vocab_size=50000,
        n=8192,  # Smaller for testing
        d=256,
        L=4,
        H=4
    )

    print(f"Parameters: {count_parameters(model):,}")

    # Test forward pass
    batch_size = 2
    seq_len = 128

    input_ids = torch.randint(0, 50000, (batch_size, seq_len))

    # Test encoding
    hidden = model.forward(input_ids)
    print(f"Hidden shape: {hidden.shape}")

    # Test classification
    novel_chunks = [
        torch.randint(0, 50000, (batch_size, 128)) for _ in range(3)
    ]
    backstory = torch.randint(0, 50000, (batch_size, 64))

    logits = model.classify_consistency(novel_chunks, backstory)
    print(f"Logits shape: {logits.shape}")

    print("✓ Model test passed!")