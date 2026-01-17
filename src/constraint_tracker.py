"""
BDH-specific constraint tracking and analysis.
Leverages BDH's synaptic state (ρ/σ) to identify and track narrative constraints.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class NarrativeConstraint:
    """Represents a single narrative constraint."""
    constraint_type: str  # 'character_trait', 'world_rule', 'causal_chain', 'timeline'
    description: str
    strength: float  # How strong this constraint is (0-1)
    synapse_indices: List[Tuple[int, int]]  # Which synapses track this
    evidence: List[str]  # Text excerpts supporting this constraint


class ConstraintTracker:
    """
    Track narrative constraints using BDH's natural synapse representation.

    Key insight from paper Section 2.3:
    σ(i,j) represents: "if fact i is true, then fact j follows with weight σ(i,j)"

    This is PERFECT for narrative constraints!
    """

    def __init__(self, model, tokenizer, top_k: int = 100):
        """
        Args:
            model: Trained BDH model
            tokenizer: Tokenizer for decoding
            top_k: Number of top synapses to track
        """
        self.model = model
        self.tokenizer = tokenizer
        self.top_k = top_k

    @torch.no_grad()
    def extract_constraints(
            self,
            novel_chunks: List[torch.Tensor],
            threshold_percentile: float = 95.0
    ) -> Dict[str, List[NarrativeConstraint]]:
        """
        Extract narrative constraints from processed novel.

        Returns constraints organized by type.
        """
        # Reset and process novel
        self.model.reset_state()

        for chunk in novel_chunks:
            _ = self.model.forward(chunk, update_state=True)

        # Extract synapse states from each layer
        constraints = {
            'character_traits': [],
            'world_rules': [],
            'causal_chains': [],
            'timeline': []
        }

        for layer_idx, layer in enumerate(self.model.layers):
            # Get ρ matrix (compressed σ)
            rho = layer.attention.rho  # (n//H, d)

            # Compute threshold for "strong" synapses
            flat_rho = rho.flatten()
            threshold = torch.quantile(
                flat_rho.abs(),
                threshold_percentile / 100.0
            )

            # Find strong synapses
            strong_mask = rho.abs() > threshold
            strong_indices = strong_mask.nonzero(as_tuple=False)

            # Analyze top-k strongest synapses
            values = rho[strong_mask]
            sorted_indices = values.abs().argsort(descending=True)[:self.top_k]

            for idx in sorted_indices:
                i, j = strong_indices[idx].tolist()
                value = rho[i, j].item()

                # Create constraint
                constraint = NarrativeConstraint(
                    constraint_type=self._classify_constraint_type(
                        layer_idx, i, j, value
                    ),
                    description=f"Layer {layer_idx}: Neuron {i} → {j}",
                    strength=abs(value),
                    synapse_indices=[(i, j)],
                    evidence=[]  # Would need text alignment for full evidence
                )

                # Add to appropriate category
                constraints[constraint.constraint_type].append(constraint)

        return constraints

    def _classify_constraint_type(
            self,
            layer_idx: int,
            i: int,
            j: int,
            value: float
    ) -> str:
        """
        Heuristic to classify constraint type based on layer and pattern.

        General pattern (observed in BDH paper experiments):
        - Lower layers: Character traits, basic facts
        - Middle layers: Causal relationships
        - Upper layers: Complex reasoning, world rules
        """
        if layer_idx < self.model.L // 3:
            return 'character_traits'
        elif layer_idx < 2 * self.model.L // 3:
            return 'causal_chains'
        else:
            return 'world_rules'

    @torch.no_grad()
    def check_constraint_violations(
            self,
            novel_constraints: Dict[str, List[NarrativeConstraint]],
            backstory_chunks: List[torch.Tensor]
    ) -> List[Dict]:
        """
        Check if backstory violates novel constraints.

        Returns list of violations with evidence.
        """
        violations = []

        # Save novel state
        novel_states = []
        for layer in self.model.layers:
            novel_states.append(layer.attention.rho.clone())

        # Process backstory WITHOUT updating state
        # This shows conflicts
        for chunk in backstory_chunks:
            _ = self.model.forward(chunk, update_state=False)

        # Compare states
        for layer_idx, layer in enumerate(self.model.layers):
            backstory_rho = layer.attention.rho
            novel_rho = novel_states[layer_idx]

            # Compute difference
            diff = (backstory_rho - novel_rho).abs()

            # Find large differences (potential violations)
            threshold = diff.mean() + 2 * diff.std()
            violation_mask = diff > threshold
            violation_indices = violation_mask.nonzero(as_tuple=False)

            for idx in violation_indices:
                i, j = idx.tolist()

                # Check if this synapse was in novel constraints
                # (This is simplified - in practice would match to actual constraints)
                violation = {
                    'layer': layer_idx,
                    'synapse': (i, j),
                    'novel_value': novel_rho[i, j].item(),
                    'backstory_value': backstory_rho[i, j].item(),
                    'difference': diff[i, j].item(),
                    'severity': self._compute_severity(diff[i, j].item())
                }

                violations.append(violation)

        # Sort by severity
        violations.sort(key=lambda x: x['severity'], reverse=True)

        return violations

    def _compute_severity(self, difference: float) -> float:
        """Compute severity of constraint violation."""
        # Normalize to 0-1 scale
        return min(difference / 10.0, 1.0)

    @torch.no_grad()
    def analyze_monosemantic_synapses(
            self,
            novel_chunks: List[torch.Tensor],
            concept_keywords: List[str]
    ) -> Dict[str, List[Tuple[int, int, float]]]:
        """
        Identify monosemantic synapses for specific concepts.

        Inspired by paper Section 6.3 - finding synapses that activate
        for specific concepts (like "currency" or "country").

        Args:
            novel_chunks: Chunks of novel
            concept_keywords: Keywords to track
        Returns:
            Dictionary mapping concepts to their synapses
        """
        concept_synapses = {kw: [] for kw in concept_keywords}

        # Track synapse changes for each chunk
        for chunk in novel_chunks:
            # Get text (for keyword matching)
            chunk_text = self.tokenizer.decode(chunk.squeeze().tolist())

            # Save states before
            states_before = []
            for layer in self.model.layers:
                states_before.append(layer.attention.rho.clone())

            # Process chunk
            _ = self.model.forward(chunk, update_state=True)

            # Check state changes
            for layer_idx, layer in enumerate(self.model.layers):
                state_after = layer.attention.rho
                state_change = (state_after - states_before[layer_idx]).abs()

                # For each concept keyword
                for keyword in concept_keywords:
                    if keyword.lower() in chunk_text.lower():
                        # Find synapses that changed most
                        top_changes = state_change.flatten().topk(10)

                        for value, flat_idx in zip(
                                top_changes.values,
                                top_changes.indices
                        ):
                            i = flat_idx.item() // state_change.shape[1]
                            j = flat_idx.item() % state_change.shape[1]

                            concept_synapses[keyword].append(
                                (layer_idx, i, j, value.item())
                            )

        # Aggregate and rank
        for keyword in concept_keywords:
            # Group by synapse, sum activation changes
            synapse_dict = {}
            for layer, i, j, val in concept_synapses[keyword]:
                key = (layer, i, j)
                synapse_dict[key] = synapse_dict.get(key, 0) + val

            # Sort by total activation
            sorted_synapses = sorted(
                synapse_dict.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]

            concept_synapses[keyword] = sorted_synapses

        return concept_synapses

    def visualize_constraint_graph(
            self,
            constraints: Dict[str, List[NarrativeConstraint]],
            output_path: str = 'constraint_graph.png'
    ):
        """
        Visualize constraint network structure.
        Shows scale-free property from paper Section 5.
        """
        try:
            import matplotlib.pyplot as plt
            import networkx as nx
        except ImportError:
            print("Warning: matplotlib/networkx not installed, skipping visualization")
            return

        # Build graph
        G = nx.DiGraph()

        for constraint_type, constraint_list in constraints.items():
            for constraint in constraint_list:
                for i, j in constraint.synapse_indices:
                    G.add_edge(
                        i, j,
                        weight=constraint.strength,
                        type=constraint_type
                    )

        # Compute degree distribution (should be power-law!)
        degrees = [G.degree(n) for n in G.nodes()]

        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Degree distribution
        ax1.hist(degrees, bins=50, alpha=0.7)
        ax1.set_xlabel('Degree')
        ax1.set_ylabel('Count')
        ax1.set_title('Degree Distribution (Should be Power-Law)')
        ax1.set_yscale('log')

        # Network visualization (sample)
        if len(G.nodes()) > 100:
            # Sample for visualization
            nodes_sample = list(G.nodes())[:100]
            G_sample = G.subgraph(nodes_sample)
        else:
            G_sample = G

        pos = nx.spring_layout(G_sample)
        nx.draw(
            G_sample, pos,
            node_size=50,
            node_color='lightblue',
            edge_color='gray',
            alpha=0.6,
            ax=ax2
        )
        ax2.set_title('Constraint Network Structure')

        plt.tight_layout()
        plt.savefig(output_path)
        print(f"✓ Saved constraint graph to {output_path}")


class StateComparator:
    """
    Compare BDH states between novel and backstory.
    Implements methods from paper Section 3.3.
    """

    @staticmethod
    def cosine_distance(state1: torch.Tensor, state2: torch.Tensor) -> float:
        """Cosine distance between states."""
        state1_flat = state1.flatten()
        state2_flat = state2.flatten()

        sim = F.cosine_similarity(
            state1_flat.unsqueeze(0),
            state2_flat.unsqueeze(0)
        ).item()

        return 1 - sim

    @staticmethod
    def l2_distance(state1: torch.Tensor, state2: torch.Tensor) -> float:
        """L2 distance between states."""
        return torch.norm(state1 - state2).item()

    @staticmethod
    def synapse_mismatch_count(
            state1: torch.Tensor,
            state2: torch.Tensor,
            threshold: float = 0.5
    ) -> int:
        """
        Count synapses with large differences.
        From paper: sparse activation mismatch.
        """
        # Binarize
        state1_active = (state1.abs() > threshold).float()
        state2_active = (state2.abs() > threshold).float()

        # Count mismatches
        mismatch = (state1_active != state2_active).sum().item()

        return mismatch

    @staticmethod
    def compute_all_distances(
            state1: torch.Tensor,
            state2: torch.Tensor
    ) -> Dict[str, float]:
        """Compute all distance measures."""
        return {
            'cosine_distance': StateComparator.cosine_distance(state1, state2),
            'l2_distance': StateComparator.l2_distance(state1, state2),
            'synapse_mismatch': StateComparator.synapse_mismatch_count(state1, state2)
        }


if __name__ == "__main__":
    print("Testing constraint tracker...")

    # This would need a trained model
    # Here we just show the interface

    print("✓ Constraint tracker module ready")