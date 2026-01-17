"""
Utility functions for BDH narrative consistency project.
"""

import torch
import numpy as np
import random
import os
import json
from pathlib import Path
from typing import Dict, Any, List
import matplotlib.pyplot as plt
import seaborn as sns


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model: torch.nn.Module) -> float:
    """Get model size in MB."""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()

    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_mb = (param_size + buffer_size) / 1024 ** 2
    return size_mb


def save_config(config: Dict[str, Any], path: str):
    """Save configuration to JSON."""
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✓ Saved config to {path}")


def load_config(path: str) -> Dict[str, Any]:
    """Load configuration from JSON."""
    with open(path, 'r') as f:
        config = json.load(f)
    return config


class MetricsTracker:
    """Track and save training metrics."""

    def __init__(self, save_dir: str = './logs/'):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.metrics = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': []
        }

    def update(self, **kwargs):
        """Update metrics."""
        for key, value in kwargs.items():
            if key in self.metrics:
                self.metrics[key].append(value)

    def save(self, filename: str = 'metrics.json'):
        """Save metrics to JSON."""
        path = self.save_dir / filename
        with open(path, 'w') as f:
            json.dump(self.metrics, f, indent=2)

    def plot(self, output_path: str = './logs/training_curves.png'):
        """Plot training curves."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Loss
        axes[0, 0].plot(self.metrics['train_loss'], label='Train')
        axes[0, 0].plot(self.metrics['val_loss'], label='Val')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Accuracy
        axes[0, 1].plot(self.metrics['train_acc'], label='Train')
        axes[0, 1].plot(self.metrics['val_acc'], label='Val')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Accuracy Curves')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Learning rate
        axes[1, 0].plot(self.metrics['learning_rate'])
        axes[1, 0].set_xlabel('Step')
        axes[1, 0].set_ylabel('LR')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].grid(True, alpha=0.3)

        # Val accuracy zoomed
        if len(self.metrics['val_acc']) > 5:
            axes[1, 1].plot(self.metrics['val_acc'])
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Val Accuracy')
            axes[1, 1].set_title('Validation Accuracy (Detail)')
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        print(f"✓ Saved training curves to {output_path}")


def plot_sparsity_analysis(
        activations: torch.Tensor,
        output_path: str = './logs/sparsity.png'
):
    """
    Plot activation sparsity analysis.
    From paper Section 6.4.
    """
    # Compute sparsity (% of non-zero elements)
    sparsity = (activations != 0).float().mean(dim=-1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Histogram of sparsity
    axes[0].hist(sparsity.cpu().numpy(), bins=50, alpha=0.7)
    axes[0].axvline(
        sparsity.mean().item(),
        color='red',
        linestyle='--',
        label=f'Mean: {sparsity.mean().item():.3f}'
    )
    axes[0].set_xlabel('Sparsity (fraction non-zero)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Activation Sparsity Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Activation values distribution
    axes[1].hist(
        activations.flatten().cpu().numpy(),
        bins=100,
        alpha=0.7,
        log=True
    )
    axes[1].set_xlabel('Activation Value')
    axes[1].set_ylabel('Count (log scale)')
    axes[1].set_title('Activation Value Distribution')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"✓ Saved sparsity analysis to {output_path}")


def plot_synapse_heatmap(
        synapse_matrix: torch.Tensor,
        output_path: str = './logs/synapse_heatmap.png',
        max_size: int = 100
):
    """
    Visualize synapse matrix (ρ or σ).
    From paper Section 6.2.
    """
    # Sample if too large
    n, d = synapse_matrix.shape
    if n > max_size:
        indices = torch.linspace(0, n - 1, max_size).long()
        synapse_matrix = synapse_matrix[indices]

    # Plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        synapse_matrix.cpu().numpy(),
        cmap='RdBu_r',
        center=0,
        cbar_kws={'label': 'Synapse Weight'}
    )
    plt.xlabel('Hidden Dimension (d)')
    plt.ylabel('Neurons (n)')
    plt.title('BDH Synapse State Matrix (ρ)')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"✓ Saved synapse heatmap to {output_path}")


def analyze_degree_distribution(
        adjacency_matrix: torch.Tensor,
        output_path: str = './logs/degree_distribution.png'
):
    """
    Analyze and plot degree distribution.
    Should show power-law for scale-free networks (paper Section 5.5).
    """
    # Threshold to get binary graph
    threshold = adjacency_matrix.abs().mean() + adjacency_matrix.abs().std()
    binary_adj = (adjacency_matrix.abs() > threshold).float()

    # Compute degrees
    in_degree = binary_adj.sum(dim=0).cpu().numpy()
    out_degree = binary_adj.sum(dim=1).cpu().numpy()

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # In-degree
    axes[0].hist(in_degree, bins=50, alpha=0.7, log=True)
    axes[0].set_xlabel('In-Degree')
    axes[0].set_ylabel('Count (log scale)')
    axes[0].set_title('In-Degree Distribution')
    axes[0].grid(True, alpha=0.3)

    # Out-degree
    axes[1].hist(out_degree, bins=50, alpha=0.7, log=True)
    axes[1].set_xlabel('Out-Degree')
    axes[1].set_ylabel('Count (log scale)')
    axes[1].set_title('Out-Degree Distribution (Should be Power-Law)')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"✓ Saved degree distribution to {output_path}")


def compute_modularity(adjacency_matrix: torch.Tensor) -> float:
    """
    Compute Newman modularity of network.
    From paper Section 5.1.
    """
    try:
        import networkx as nx
    except ImportError:
        print("Warning: networkx not installed, cannot compute modularity")
        return 0.0

    # Convert to NetworkX graph
    threshold = adjacency_matrix.abs().mean()
    binary_adj = (adjacency_matrix.abs() > threshold).cpu().numpy()

    G = nx.from_numpy_array(binary_adj, create_using=nx.DiGraph)

    # Compute communities (using Louvain)
    try:
        from networkx.algorithms import community
        communities = community.greedy_modularity_communities(
            G.to_undirected()
        )
        modularity = community.modularity(G.to_undirected(), communities)
        return modularity
    except:
        return 0.0


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience: int = 5, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_metric: float):
        """
        Args:
            val_metric: Validation metric (higher is better)
        """
        if self.best_score is None:
            self.best_score = val_metric
        elif val_metric < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_metric
            self.counter = 0


if __name__ == "__main__":
    print("Testing utils...")

    # Test seed
    set_seed(42)

    # Test metrics tracker
    tracker = MetricsTracker()
    tracker.update(train_loss=0.5, train_acc=0.8)
    tracker.update(val_loss=0.6, val_acc=0.75)

    print("✓ Utils module ready")