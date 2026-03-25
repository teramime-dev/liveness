#!/usr/bin/env python3
"""
Fast Stage 3 Training: EBM-based deepfake detection with optimized data loading.
Uses pre-loaded cached data for maximum GPU utilization.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))
from src.dataset_deepfake_fast import FastDeepfakeDataset
from src.model import LivenessEBM


def setup_logging(log_dir: str, name: str = "stage3_fast"):
    """Setup logging configuration."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{name}.log")

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


class Stage3Trainer:
    """Fast trainer for Stage 3 EBM-based deepfake detection."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        margin: float = 1.0,
        save_dir: str = "checkpoints",
        log_dir: str = "runs",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.margin = margin
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100, eta_min=1e-6
        )

        self.writer = SummaryWriter(log_dir=os.path.join(log_dir, f"stage3_fast_{datetime.now().strftime('%Y%m%d_%H%M%S')}"))
        self.logger = logging.getLogger(__name__)

        self.best_auc = 0.0
        self.global_step = 0

    def train_epoch(self, epoch: int) -> dict:
        """Train one epoch with contrastive EBM loss."""
        self.model.train()

        total_loss = 0.0
        total_real_energy = 0.0
        total_fake_energy = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for batch in pbar:
            features = batch['features'].to(self.device)  # (B, T, N, 5)
            labels = batch['label'].to(self.device)  # (B,)
            mask = batch['mask'].to(self.device)  # (B, T)

            # Split into real and fake
            real_mask = labels == 0
            fake_mask = labels == 1

            if real_mask.sum() == 0 or fake_mask.sum() == 0:
                continue

            real_features = features[real_mask]
            fake_features = features[fake_mask]
            real_seq_mask = mask[real_mask]
            fake_seq_mask = mask[fake_mask]

            # Balance the batch
            min_size = min(len(real_features), len(fake_features))
            if min_size == 0:
                continue

            real_features = real_features[:min_size]
            fake_features = fake_features[:min_size]
            real_seq_mask = real_seq_mask[:min_size]
            fake_seq_mask = fake_seq_mask[:min_size]

            # Forward pass
            self.optimizer.zero_grad()

            real_energy = self.model(real_features, real_seq_mask)
            fake_energy = self.model(fake_features, fake_seq_mask)

            # Hinge loss: max(0, margin + E(real) - E(fake))
            # We want E(real) < E(fake), so loss = 0 when E(fake) - E(real) > margin
            loss = torch.relu(self.margin + real_energy - fake_energy).mean()

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Logging
            total_loss += loss.item()
            total_real_energy += real_energy.mean().item()
            total_fake_energy += fake_energy.mean().item()
            num_batches += 1

            gap = fake_energy.mean().item() - real_energy.mean().item()

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'E_r': f'{real_energy.mean().item():.2f}',
                'E_f': f'{fake_energy.mean().item():.2f}',
                'gap': f'{gap:.2f}'
            })

            self.global_step += 1

        if num_batches == 0:
            return {'loss': 0, 'real_energy': 0, 'fake_energy': 0, 'gap': 0}

        avg_loss = total_loss / num_batches
        avg_real = total_real_energy / num_batches
        avg_fake = total_fake_energy / num_batches

        return {
            'loss': avg_loss,
            'real_energy': avg_real,
            'fake_energy': avg_fake,
            'gap': avg_fake - avg_real
        }

    @torch.no_grad()
    def validate(self, epoch: int) -> dict:
        """Validate the model."""
        self.model.eval()

        all_energies = []
        all_labels = []

        for batch in tqdm(self.val_loader, desc="Validating"):
            features = batch['features'].to(self.device)
            labels = batch['label']
            mask = batch['mask'].to(self.device)

            energy = self.model(features, mask)

            all_energies.extend(energy.cpu().numpy())
            all_labels.extend(labels.numpy())

        all_energies = np.array(all_energies)
        all_labels = np.array(all_labels)

        if len(all_energies) == 0:
            return {'auc': 0.5, 'real_energy': 0, 'fake_energy': 0, 'gap': 0}

        # Compute metrics
        real_energies = all_energies[all_labels == 0]
        fake_energies = all_energies[all_labels == 1]

        if len(real_energies) == 0 or len(fake_energies) == 0:
            return {'auc': 0.5, 'real_energy': 0, 'fake_energy': 0, 'gap': 0}

        # AUC: probability that fake energy > real energy
        from sklearn.metrics import roc_auc_score
        # For AUC, we want higher energy = fake (positive class)
        # So we use energy as the score directly
        try:
            auc = roc_auc_score(all_labels, all_energies)
        except:
            auc = 0.5

        return {
            'auc': auc,
            'real_energy': real_energies.mean(),
            'fake_energy': fake_energies.mean(),
            'gap': fake_energies.mean() - real_energies.mean()
        }

    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
        }

        # Save latest
        torch.save(checkpoint, self.save_dir / "stage3_fast_latest.pt")

        # Save best
        if is_best:
            torch.save(checkpoint, self.save_dir / "stage3_fast_best.pt")
            self.logger.info(f"New best model saved with AUC: {metrics['auc']:.4f}")

        # Save periodic
        if (epoch + 1) % 5 == 0:
            torch.save(checkpoint, self.save_dir / f"stage3_fast_epoch{epoch+1}.pt")

    def train(self, epochs: int):
        """Full training loop."""
        self.logger.info(f"Starting Stage 3 Fast training for {epochs} epochs")
        self.logger.info(f"Margin: {self.margin}")

        for epoch in range(epochs):
            # Train
            train_metrics = self.train_epoch(epoch)

            # Log training metrics
            self.logger.info(
                f"Epoch {epoch}/{epochs} - "
                f"Loss: {train_metrics['loss']:.4f}, "
                f"E+: {train_metrics['real_energy']:.4f}, "
                f"E-: {train_metrics['fake_energy']:.4f}, "
                f"Gap: {train_metrics['gap']:.4f}"
            )

            self.writer.add_scalar('train/loss', train_metrics['loss'], epoch)
            self.writer.add_scalar('train/real_energy', train_metrics['real_energy'], epoch)
            self.writer.add_scalar('train/fake_energy', train_metrics['fake_energy'], epoch)
            self.writer.add_scalar('train/gap', train_metrics['gap'], epoch)

            # Validate
            val_metrics = self.validate(epoch)

            self.logger.info(
                f"Validation - "
                f"AUC: {val_metrics['auc']:.4f}, "
                f"E+: {val_metrics['real_energy']:.4f}, "
                f"E-: {val_metrics['fake_energy']:.4f}, "
                f"Gap: {val_metrics['gap']:.4f}"
            )

            self.writer.add_scalar('val/auc', val_metrics['auc'], epoch)
            self.writer.add_scalar('val/real_energy', val_metrics['real_energy'], epoch)
            self.writer.add_scalar('val/fake_energy', val_metrics['fake_energy'], epoch)
            self.writer.add_scalar('val/gap', val_metrics['gap'], epoch)

            # Save checkpoint
            is_best = val_metrics['auc'] > self.best_auc
            if is_best:
                self.best_auc = val_metrics['auc']

            self.save_checkpoint(epoch, val_metrics, is_best)

            # Update scheduler
            self.scheduler.step()

        self.writer.close()
        self.logger.info(f"Training complete! Best AUC: {self.best_auc:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Stage 3 Fast Training')

    # Data
    parser.add_argument('--deepfake_dir', type=str,
                        default='/home/work/003.딥페이크/1.Training')
    parser.add_argument('--cache_dir', type=str,
                        default='/home/work/deepfake_cache')
    parser.add_argument('--metadata_path', type=str,
                        default='data/aihub_metadata.pkl')
    parser.add_argument('--max_seq_len', type=int, default=90)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--max_samples', type=int, default=None)

    # Model
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoints/v1/stage2_latest.pt')
    parser.add_argument('--hidden_channels', type=int, default=128)
    parser.add_argument('--num_blocks', type=int, default=8)

    # Training
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--margin', type=float, default=1.0)

    # Logging
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs')

    # Device
    parser.add_argument('--device', type=str, default='cuda')

    args = parser.parse_args()

    # Setup logging
    logger = setup_logging(args.log_dir, "stage3_fast")
    logger.info(f"Using device: {args.device}")

    # Load metadata for edge index
    logger.info("Loading metadata...")
    import pickle
    with open(args.metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    edge_index = np.array(metadata['edge_index'])
    logger.info(f"Edge index shape: {edge_index.shape}")

    # Create dataset
    logger.info("Creating fast dataset (loading all data into memory)...")

    real_dirs = [
        os.path.join(args.deepfake_dir, '원천데이터', 'train_원본', '원본1'),
        os.path.join(args.deepfake_dir, '원천데이터', 'train_원본', '원본10'),
    ]
    fake_dirs = [
        os.path.join(args.deepfake_dir, '원천데이터', 'train_변조', 'fsgan5'),
        os.path.join(args.deepfake_dir, '원천데이터', 'train_변조', 'fo4'),
        os.path.join(args.deepfake_dir, '원천데이터', 'train_변조', 'dfl3'),
        os.path.join(args.deepfake_dir, '원천데이터', 'train_변조', 'dffs2'),
    ]

    dataset = FastDeepfakeDataset(
        real_dirs=real_dirs,
        fake_dirs=fake_dirs,
        edge_index=edge_index,
        cache_dir=args.cache_dir,
        max_seq_len=args.max_seq_len,
        max_samples=args.max_samples,
        precompute_features=True,
    )

    # Split into train/val (80/20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if args.num_workers > 0 else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True if args.num_workers > 0 else False,
    )

    # Create model
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    model = LivenessEBM(
        in_channels=5,
        hidden_channels=args.hidden_channels,
        num_nodes=57,
        num_blocks=args.num_blocks,
        edge_index=torch.from_numpy(edge_index).long().to(device)
    )

    # Load checkpoint
    if args.checkpoint and os.path.exists(args.checkpoint):
        logger.info(f"Loading checkpoint from {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)
        logger.info("Checkpoint loaded")

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create trainer
    trainer = Stage3Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=args.lr,
        weight_decay=args.weight_decay,
        margin=args.margin,
        save_dir=args.save_dir,
        log_dir="runs",
    )

    # Train
    trainer.train(args.epochs)


if __name__ == '__main__':
    main()
