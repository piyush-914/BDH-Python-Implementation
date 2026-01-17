"""
Inference script to generate results.csv for submission.
Handles both test set prediction and optional evidence rationale generation.
"""

import torch
import torch.nn.functional as F
import pandas as pd
import yaml
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Optional
import argparse

from bdh_model import BDHNarrativeModel
from data_processing import (
    create_dataloaders,
    TokenizerSimple,
    NarrativeChunker,
    NarrativeDataset,
    collate_fn
)
from torch.utils.data import DataLoader
from constraint_tracker import ConstraintTracker, StateComparator


class Predictor:
    """Generate predictions for test set with optional evidence rationale."""

    def __init__(
            self,
            model: BDHNarrativeModel,
            tokenizer: TokenizerSimple,
            device: str = 'cuda',
            generate_rationale: bool = False
    ):
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.generate_rationale = generate_rationale

        # Initialize constraint tracker if needed
        if generate_rationale:
            self.constraint_tracker = ConstraintTracker(
                model=model,
                tokenizer=tokenizer
            )

    @torch.no_grad()
    def predict_single(
            self,
            chunk_ids: torch.Tensor,
            backstory_ids: torch.Tensor,
            num_chunks: int,
            story_id: str = None
    ) -> Dict:
        """
        Predict consistency for single example.

        Args:
            chunk_ids: (num_chunks, chunk_len) - novel chunks
            backstory_ids: (backstory_len,) - backstory
            num_chunks: actual number of chunks (for padding)
            story_id: story identifier for rationale

        Returns:
            Dictionary with prediction, confidence, and optional rationale
        """
        # Reset state for new narrative
        self.model.reset_state()

        # Prepare novel chunks as list
        chunk_list = []
        for i in range(num_chunks):
            chunk = chunk_ids[i].unsqueeze(0).to(self.device)  # (1, chunk_len)
            chunk_list.append(chunk)

        # Prepare backstory
        backstory = backstory_ids.unsqueeze(0).to(self.device)  # (1, backstory_len)

        # Get novel state BEFORE processing backstory
        # This captures constraints from the novel
        novel_state_representation = None
        if self.generate_rationale:
            novel_state_representation = self.model.get_state_representation()

        # Get logits
        logits = self.model.classify_consistency(chunk_list, backstory)

        # Get prediction and probabilities
        probs = torch.softmax(logits, dim=-1)
        pred = torch.argmax(logits, dim=-1).item()
        confidence = probs[0, pred].item()

        result = {
            'prediction': pred,
            'confidence': confidence,
            'prob_consistent': probs[0, 1].item(),
            'prob_inconsistent': probs[0, 0].item()
        }

        # Generate rationale if requested
        if self.generate_rationale and story_id:
            rationale = self._generate_rationale(
                pred=pred,
                confidence=confidence,
                novel_chunks=chunk_list,
                backstory=backstory,
                story_id=story_id,
                novel_state=novel_state_representation
            )
            result['rationale'] = rationale
        else:
            result['rationale'] = self._generate_simple_rationale(pred, confidence)

        return result

    def _generate_simple_rationale(self, pred: int, confidence: float) -> str:
        """Generate brief rationale without deep analysis."""
        if pred == 1:  # Consistent
            if confidence > 0.8:
                return f"Backstory is consistent with narrative (high confidence: {confidence:.3f})"
            else:
                return f"Backstory appears consistent (confidence: {confidence:.3f})"
        else:  # Inconsistent
            if confidence > 0.8:
                return f"Backstory contradicts narrative constraints (high confidence: {confidence:.3f})"
            else:
                return f"Backstory likely inconsistent (confidence: {confidence:.3f})"

    def _generate_rationale(
            self,
            pred: int,
            confidence: float,
            novel_chunks: List[torch.Tensor],
            backstory: torch.Tensor,
            story_id: str,
            novel_state: torch.Tensor
    ) -> str:
        """
        Generate detailed evidence rationale.

        This is optional for Track B but demonstrates BDH's interpretability.
        """
        # Reset and process novel to extract constraints
        self.model.reset_state()
        for chunk in novel_chunks:
            _ = self.model.forward(chunk, update_state=True)

        # Get backstory state (without updating model state)
        backstory_hidden = self.model.forward(backstory, update_state=False)
        backstory_state = backstory_hidden.mean(dim=1)

        # Compare states
        distances = StateComparator.compute_all_distances(
            novel_state,
            backstory_state
        )

        # Build rationale
        if pred == 1:  # Consistent
            rationale = f"Backstory is CONSISTENT with narrative.\n"
            rationale += f"Confidence: {confidence:.3f}\n"
            rationale += f"State similarity metrics:\n"
            rationale += f"  - Cosine distance: {distances['cosine_distance']:.4f} (low = similar)\n"
            rationale += f"  - L2 distance: {distances['l2_distance']:.4f}\n"
            rationale += f"Analysis: The backstory aligns well with established narrative constraints. "
            rationale += f"BDH's synaptic state shows minimal conflict between backstory elements and novel."
        else:  # Inconsistent
            rationale = f"Backstory is INCONSISTENT with narrative.\n"
            rationale += f"Confidence: {confidence:.3f}\n"
            rationale += f"State conflict metrics:\n"
            rationale += f"  - Cosine distance: {distances['cosine_distance']:.4f} (high = different)\n"
            rationale += f"  - L2 distance: {distances['l2_distance']:.4f}\n"
            rationale += f"  - Synapse mismatches: {distances['synapse_mismatch']}\n"
            rationale += f"Analysis: The backstory contradicts constraints established in the novel. "
            rationale += f"BDH detected {distances['synapse_mismatch']} synaptic conflicts, "
            rationale += f"indicating incompatible narrative elements."

        # Add layer-wise analysis
        rationale += f"\n\nLayer-wise state analysis:\n"
        for layer_idx, layer in enumerate(self.model.layers):
            rho = layer.attention.rho
            activation_sparsity = (rho != 0).float().mean().item()
            rationale += f"  Layer {layer_idx}: {activation_sparsity * 100:.1f}% active synapses\n"

        return rationale

    def predict_test_set(
            self,
            test_loader: DataLoader,
            output_path: str = 'results.csv',
            save_intermediate: bool = True
    ) -> pd.DataFrame:
        """
        Generate predictions for entire test set.
        Output format: story_id, prediction, rationale
        """
        results = []

        print(f"Generating predictions for {len(test_loader.dataset)} examples...")
        print(f"Generate rationale: {self.generate_rationale}")

        batch_count = 0

        for batch in tqdm(test_loader, desc="Predicting"):
            ids = batch['ids']  # CHANGED from story_ids
            chunk_ids = batch['chunk_ids']
            backstory_ids = batch['backstory_ids']
            num_chunks_list = batch['num_chunks']

            B = len(ids)

            for i in range(B):
                example_id = ids[i]
                n_chunks = num_chunks_list[i].item()

                try:
                    result = self.predict_single(
                        chunk_ids=chunk_ids[i, :n_chunks],
                        backstory_ids=backstory_ids[i],
                        num_chunks=n_chunks,
                        story_id=str(example_id)
                    )

                    # Format: story_id, prediction, rationale
                    results.append({
                        'story_id': example_id,
                        'prediction': result['prediction'],
                        'rationale': result['rationale']
                    })

                except Exception as e:
                    print(f"\nError processing {example_id}: {e}")
                    results.append({
                        'story_id': example_id,
                        'prediction': 0,
                        'rationale': f"Error: {str(e)}"
                    })

            batch_count += 1

            if save_intermediate and batch_count % 5 == 0:
                temp_df = pd.DataFrame(results)
                temp_path = output_path.replace('.csv', f'_temp_{batch_count}.csv')
                temp_df.to_csv(temp_path, index=False)

        # Create final DataFrame
        df = pd.DataFrame(results)

        # Ensure correct column order: story_id, prediction, rationale
        df = df[['story_id', 'prediction', 'rationale']]

        # Save to CSV
        df.to_csv(output_path, index=False)
        print(f"\n✓ Saved predictions to {output_path}")

        # Statistics
        print(f"\nPrediction Statistics:")
        print(f"  Total: {len(df)}")
        print(f"  Consistent (1): {(df['prediction'] == 1).sum()}")
        print(f"  Inconsistent (0): {(df['prediction'] == 0).sum()}")

        return df

    def analyze_predictions(self, results_df: pd.DataFrame):
        """Analyze and visualize predictions."""
        import matplotlib.pyplot as plt

        # Distribution
        pred_counts = results_df['prediction'].value_counts()

        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        pred_counts.plot(kind='bar', ax=ax, color=['#ff6b6b', '#51cf66'])
        ax.set_xlabel('Prediction')
        ax.set_ylabel('Count')
        ax.set_title('Prediction Distribution')
        ax.set_xticklabels(['Inconsistent (0)', 'Consistent (1)'], rotation=0)
        ax.grid(True, alpha=0.3, axis='y')

        # Add counts on bars
        for i, v in enumerate(pred_counts):
            ax.text(i, v + 5, str(v), ha='center', fontweight='bold')

        plt.tight_layout()
        plt.savefig('prediction_distribution.png', dpi=150)
        print("✓ Saved prediction distribution to prediction_distribution.png")


def load_model_from_checkpoint(
        checkpoint_path: str,
        config: Dict,
        device: str
) -> BDHNarrativeModel:
    """
    Load trained model from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        config: Model configuration
        device: Device to load model on

    Returns:
        Loaded BDH model
    """
    model = BDHNarrativeModel(
        vocab_size=256,  # Character-level tokenization
        n=config['model']['n'],
        d=config['model']['d'],
        L=config['model']['L'],
        H=config['model']['H'],
        dropout=0.0  # No dropout during inference
    )

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"✓ Loaded model from {checkpoint_path}")
    print(f"  Checkpoint info:")
    print(f"    Epoch: {checkpoint['epoch']}")
    print(f"    Val Accuracy: {checkpoint['metrics']['accuracy']:.4f}")
    print(f"    Val Loss: {checkpoint['metrics']['loss']:.4f}")

    return model


def main(args):
    """Main inference script."""
    # Load config
    config_path = args.config if args.config else 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Override config with command line args
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    else:
        checkpoint_path = Path(config['paths']['checkpoint_dir']) / 'best_model.pt'

    if args.output:
        output_path = args.output
    else:
        output_path = config['paths']['results_csv']

    # Set device
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print(f"Using device: {device}")

    # Check if checkpoint exists
    if not Path(checkpoint_path).exists():
        print(f"ERROR: Checkpoint not found at {checkpoint_path}")
        print("Please train the model first or specify correct checkpoint path.")
        return

    # Load model
    print("\nLoading model...")
    model = load_model_from_checkpoint(checkpoint_path, config, device)

    # Create test dataloader
    print("\nLoading test data...")

    tokenizer = TokenizerSimple(vocab_size=256)
    chunker = NarrativeChunker(
        chunk_size=config['data']['chunk_size'],
        overlap=config['data']['overlap'],
        strategy='paragraph'
    )

    test_dataset = NarrativeDataset(
        csv_path=config['paths']['test_csv'],
        books_dir=config['paths']['books_dir'],
        tokenizer=tokenizer,
        chunker=chunker,
        max_chunks=config['data']['max_chunks'],
        chunk_max_length=config['data']['chunk_size'],
        cache_dir='./cache/test'
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,  # Use 0 for debugging, increase for speed
        pin_memory=True if device == 'cuda' else False
    )

    print(f"✓ Loaded {len(test_dataset)} test examples")

    # Create predictor
    print("\nInitializing predictor...")
    predictor = Predictor(
        model=model,
        tokenizer=tokenizer,
        device=device,
        generate_rationale=args.rationale
    )

    # Generate predictions
    print("\n" + "=" * 60)
    print("GENERATING PREDICTIONS")
    print("=" * 60)

    results_df = predictor.predict_test_set(
        test_loader=test_loader,
        output_path=output_path,
        save_intermediate=True
    )

    # Analyze predictions
    if args.analyze:
        print("\nAnalyzing predictions...")
        predictor.analyze_predictions(results_df)

    print("\n" + "=" * 60)
    print("INFERENCE COMPLETE")
    print("=" * 60)
    print(f"\nOutput saved to: {output_path}")

    # Validate output format
    print("\nValidating output format...")
    required_cols = ['story_id', 'prediction']
    if not all(col in results_df.columns for col in required_cols):
        print("WARNING: Missing required columns in output!")
    else:
        print("✓ Output format is valid")

    # Check for any errors
    if results_df['prediction'].isna().any():
        print(f"WARNING: {results_df['prediction'].isna().sum()} predictions are NaN!")

    print("\nDone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='BDH Narrative Consistency - Inference Script'
    )

    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to config file'
    )

    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to model checkpoint (default: checkpoints/best_model.pt)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for results.csv (default: from config)'
    )

    parser.add_argument(
        '--rationale',
        action='store_true',
        help='Generate detailed evidence rationale (optional for Track B)'
    )

    parser.add_argument(
        '--analyze',
        action='store_true',
        help='Generate analysis plots'
    )

    parser.add_argument(
        '--cpu',
        action='store_true',
        help='Force CPU usage (default: use CUDA if available)'
    )

    args = parser.parse_args()

    main(args)