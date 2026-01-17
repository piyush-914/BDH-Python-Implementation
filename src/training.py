"""
Training loop for BDH narrative consistency model.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
import yaml
from tqdm import tqdm
from pathlib import Path
import json
from typing import Dict, Optional
import wandb

from bdh_model import BDHNarrativeModel, count_parameters
from data_processing import create_dataloaders


class Trainer:
    """Trainer for BDH narrative model."""

    def __init__(
            self,
            model: nn.Module,
            train_loader: DataLoader,
            val_loader: DataLoader,
            config: Dict,
            device: str = 'cuda',
            checkpoint_dir: str = './checkpoints/',
            use_wandb: bool = False
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.use_wandb = use_wandb

        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )

        # Scheduler
        total_steps = len(train_loader) * config['training']['epochs']
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=config['training']['learning_rate'],
            total_steps=total_steps,
            pct_start=0.1
        )

        # Loss
        self.criterion = nn.CrossEntropyLoss()

        # Tracking
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.global_step = 0

        # Gradient clipping
        self.max_grad_norm = config['training'].get('gradient_clip', 1.0)

        if use_wandb:
            wandb.init(
                project="bdh-narrative-consistency",
                config=config
            )
            wandb.watch(model)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1} [Train]"
        )

        for batch in pbar:
            # Move to device
            ids = batch['ids']
            chunk_ids = batch['chunk_ids'].to(self.device)
            ids = batch['ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            num_chunks = batch['num_chunks']

            B = chunk_ids.shape[0]

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass for each example (sequential processing)
            batch_logits = []

            for i in range(B):
                # Reset state for new narrative
                self.model.reset_state()

                # Get chunks for this example
                n_chunks = num_chunks[i].item()
                example_chunks = chunk_ids[i, :n_chunks]  # (n_chunks, chunk_len)

                # Convert to list of tensors
                chunk_list = [
                    example_chunks[j].unsqueeze(0)  # (1, chunk_len)
                    for j in range(n_chunks)
                ]

                # Get backstory
                example_backstory = backstory_ids[i].unsqueeze(0)  # (1, backstory_len)

                # Classify
                logits = self.model.classify_consistency(
                    chunk_list,
                    example_backstory
                )

                batch_logits.append(logits)

            # Stack logits
            logits = torch.cat(batch_logits, dim=0)  # (B, 2)

            # Compute loss
            loss = self.criterion(logits, labels)

            # Backward
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.max_grad_norm
            )

            # Optimizer step
            self.optimizer.step()
            self.scheduler.step()

            # Metrics
            preds = torch.argmax(logits, dim=-1)
            correct = (preds == labels).sum().item()

            total_loss += loss.item() * B
            total_correct += correct
            total_samples += B

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'acc': correct / B,
                'lr': self.scheduler.get_last_lr()[0]
            })

            # Log to wandb
            if self.use_wandb:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/lr': self.scheduler.get_last_lr()[0],
                    'train/step': self.global_step
                })

            self.global_step += 1

        # Epoch metrics
        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples

        return {
            'loss': avg_loss,
            'accuracy': avg_acc
        }

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        pbar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch + 1} [Val]"
        )

        for batch in pbar:
            chunk_ids = batch['chunk_ids'].to(self.device)
            backstory_ids = batch['backstory_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            num_chunks = batch['num_chunks']

            B = chunk_ids.shape[0]

            batch_logits = []

            for i in range(B):
                self.model.reset_state()

                n_chunks = num_chunks[i].item()
                example_chunks = chunk_ids[i, :n_chunks]

                chunk_list = [
                    example_chunks[j].unsqueeze(0)
                    for j in range(n_chunks)
                ]

                example_backstory = backstory_ids[i].unsqueeze(0)

                logits = self.model.classify_consistency(
                    chunk_list,
                    example_backstory
                )

                batch_logits.append(logits)

            logits = torch.cat(batch_logits, dim=0)
            loss = self.criterion(logits, labels)

            preds = torch.argmax(logits, dim=-1)
            correct = (preds == labels).sum().item()

            total_loss += loss.item() * B
            total_correct += correct
            total_samples += B

            pbar.set_postfix({
                'loss': loss.item(),
                'acc': correct / B
            })

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples

        # Log to wandb
        if self.use_wandb:
            wandb.log({
                'val/loss': avg_loss,
                'val/accuracy': avg_acc,
                'val/epoch': epoch
            })

        return {
            'loss': avg_loss,
            'accuracy': avg_acc
        }

    def save_checkpoint(
            self,
            epoch: int,
            metrics: Dict[str, float],
            is_best: bool = False
    ):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config
        }

        # Save latest
        path = self.checkpoint_dir / 'latest.pt'
        torch.save(checkpoint, path)

        # Save best
        if is_best:
            path = self.checkpoint_dir / 'best_model.pt'
            torch.save(checkpoint, path)
            print(f"✓ Saved best model (acc: {metrics['accuracy']:.4f})")

    def load_checkpoint(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        print(f"✓ Loaded checkpoint from {path}")
        return checkpoint['epoch'], checkpoint['metrics']

    def train(self):
        """Full training loop."""
        print(f"Starting training for {self.config['training']['epochs']} epochs")
        print(f"Model parameters: {count_parameters(self.model):,}")

        for epoch in range(self.config['training']['epochs']):
            # Train
            train_metrics = self.train_epoch(epoch)
            print(f"Epoch {epoch + 1} - Train Loss: {train_metrics['loss']:.4f}, "
                  f"Acc: {train_metrics['accuracy']:.4f}")

            # Validate
            val_metrics = self.validate(epoch)
            print(f"Epoch {epoch + 1} - Val Loss: {val_metrics['loss']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.4f}")

            # Save checkpoint
            is_best = val_metrics['accuracy'] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics['accuracy']
                self.best_val_loss = val_metrics['loss']

            self.save_checkpoint(epoch, val_metrics, is_best)

        print(f"\nTraining complete!")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")


def main():
    """Main training script."""
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Create dataloaders
    train_loader, val_loader, tokenizer = create_dataloaders(
        train_csv=config['paths']['train_csv'],
        test_csv=config['paths']['test_csv'],
        books_dir=config['paths']['books_dir'],
        config=config,
        cache_dir='./cache/'
    )

    # Create model
    model = BDHNarrativeModel(
        vocab_size=tokenizer.vocab_size,
        n=config['model']['n'],
        d=config['model']['d'],
        L=config['model']['L'],
        H=config['model']['H'],
        dropout=config['model']['dropout']
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        checkpoint_dir=config['paths']['checkpoint_dir'],
        use_wandb=False  # Set True if you have wandb setup
    )

    # Train
    trainer.train()


if __name__ == "__main__":
    main()