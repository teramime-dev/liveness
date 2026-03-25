"""
Stage 1: Warm-up Training

Train EBM with real samples and near-negative augmentations.
Goal: Stabilize initial EBM + develop sensitivity to lip-chin synchronization.
"""
import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import LivenessEBM
from src.dataset import LandmarkDataset, get_dataloader
from src.augmentation import ScheduledAugmentor, NearNegativeAugmentor


def setup_logging(log_dir: str) -> logging.Logger:
    """Setup logging"""
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger('warmup')
    logger.setLevel(logging.INFO)

    # File handler
    fh = logging.FileHandler(os.path.join(log_dir, 'train.log'))
    fh.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


class WarmupTrainer:
    """Trainer for Warm-up stage"""

    def __init__(
        self,
        model: LivenessEBM,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: optim.Optimizer,
        scheduler: Optional[optim.lr_scheduler._LRScheduler],
        augmentor: ScheduledAugmentor,
        device: torch.device,
        config: Dict[str, Any],
        logger: logging.Logger,
        writer: SummaryWriter,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.augmentor = augmentor
        self.device = device
        self.config = config
        self.logger = logger
        self.writer = writer

        self.margin = config.get('margin', 1.0)
        self.save_dir = Path(config.get('save_dir', 'checkpoints'))
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.best_val_loss = float('inf')
        self.global_step = 0

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()

        # Get augmentor for current epoch
        aug = self.augmentor.get_augmentor(epoch)

        total_loss = 0.0
        total_pos_energy = 0.0
        total_neg_energy = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            # Move to device
            features = batch['features'].to(self.device)  # (B, T, N, C)
            landmarks = batch['landmarks'].to(self.device)  # (B, T, N, 2)
            mask = batch['mask'].to(self.device)  # (B, T)
            edge_index = batch['edge_index'][0].to(self.device)  # (E, 2)

            # Set graph structure (only once)
            if self.global_step == 0:
                self.model.set_graph(edge_index)

            # Skip invalid batches
            if mask.sum() == 0:
                continue

            # Generate near-negatives
            neg_landmarks, neg_features = aug(landmarks, features, mask)

            # Forward pass
            self.optimizer.zero_grad()

            # Positive (real) energy
            pos_energy = self.model(features, mask)  # (B,)

            # Negative (near-negative) energy
            neg_energy = self.model(neg_features, mask)  # (B,)

            # Hinge loss: max(0, m + E(pos) - E(neg))
            loss = torch.relu(self.margin + pos_energy - neg_energy).mean()

            # Backward
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # Logging
            total_loss += loss.item()
            total_pos_energy += pos_energy.mean().item()
            total_neg_energy += neg_energy.mean().item()
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'E+': pos_energy.mean().item(),
                'E-': neg_energy.mean().item(),
            })

            # TensorBoard
            self.writer.add_scalar('train/loss', loss.item(), self.global_step)
            self.writer.add_scalar('train/pos_energy', pos_energy.mean().item(), self.global_step)
            self.writer.add_scalar('train/neg_energy', neg_energy.mean().item(), self.global_step)
            self.writer.add_scalar('train/energy_gap', (neg_energy - pos_energy).mean().item(), self.global_step)

            self.global_step += 1

        # Epoch metrics
        metrics = {
            'loss': total_loss / num_batches,
            'pos_energy': total_pos_energy / num_batches,
            'neg_energy': total_neg_energy / num_batches,
        }

        return metrics

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate model"""
        self.model.eval()

        # Use fixed augmentor for validation
        aug = NearNegativeAugmentor(
            phase_prob=0.5, warp_prob=0.3, jitter_prob=0.2
        )

        total_loss = 0.0
        total_pos_energy = 0.0
        total_neg_energy = 0.0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc='Validation'):
            features = batch['features'].to(self.device)
            landmarks = batch['landmarks'].to(self.device)
            mask = batch['mask'].to(self.device)

            if mask.sum() == 0:
                continue

            # Generate near-negatives
            neg_landmarks, neg_features = aug(landmarks, features, mask)

            # Forward
            pos_energy = self.model(features, mask)
            neg_energy = self.model(neg_features, mask)

            loss = torch.relu(self.margin + pos_energy - neg_energy).mean()

            total_loss += loss.item()
            total_pos_energy += pos_energy.mean().item()
            total_neg_energy += neg_energy.mean().item()
            num_batches += 1

        metrics = {
            'val_loss': total_loss / num_batches,
            'val_pos_energy': total_pos_energy / num_batches,
            'val_neg_energy': total_neg_energy / num_batches,
        }

        # TensorBoard
        for k, v in metrics.items():
            self.writer.add_scalar(f'val/{k}', v, epoch)

        return metrics

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'global_step': self.global_step,
            'config': self.config,
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        # Save latest
        torch.save(checkpoint, self.save_dir / 'warmup_latest.pt')

        # Save periodic
        if (epoch + 1) % self.config.get('save_every', 10) == 0:
            torch.save(checkpoint, self.save_dir / f'warmup_epoch_{epoch+1}.pt')

        # Save best
        if is_best:
            torch.save(checkpoint, self.save_dir / 'warmup_best.pt')
            self.logger.info(f'Saved best model at epoch {epoch+1}')

    def train(self, num_epochs: int):
        """Full training loop"""
        self.logger.info(f'Starting Warm-up training for {num_epochs} epochs')

        for epoch in range(num_epochs):
            # Train
            train_metrics = self.train_epoch(epoch)

            # Log
            self.logger.info(
                f'Epoch {epoch+1}/{num_epochs} - '
                f'Loss: {train_metrics["loss"]:.4f}, '
                f'E+: {train_metrics["pos_energy"]:.4f}, '
                f'E-: {train_metrics["neg_energy"]:.4f}'
            )

            # Validate
            if (epoch + 1) % self.config.get('val_every', 5) == 0:
                val_metrics = self.validate(epoch)

                self.logger.info(
                    f'Validation - '
                    f'Loss: {val_metrics["val_loss"]:.4f}, '
                    f'E+: {val_metrics["val_pos_energy"]:.4f}, '
                    f'E-: {val_metrics["val_neg_energy"]:.4f}'
                )

                # Save best
                is_best = val_metrics['val_loss'] < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_metrics['val_loss']

                self.save_checkpoint(epoch, is_best)
            else:
                self.save_checkpoint(epoch, is_best=False)

            # Scheduler step
            if self.scheduler is not None:
                self.scheduler.step()

        self.logger.info('Warm-up training completed')

        # Log edge importance
        edge_importance = self.model.get_edge_importance()
        self.logger.info(f'Final edge importance stats:')
        for i, block_imp in enumerate(edge_importance):
            self.logger.info(f'  Block {i}: mean={block_imp.mean():.4f}, std={block_imp.std():.4f}')


def main():
    parser = argparse.ArgumentParser(description='Stage 1: Warm-up Training')

    # Data
    parser.add_argument('--data_dir', type=str, default='/home/work/ai-hub-lipreading/aihub_landmarks_preprocess',
                        help='Path to data directory')
    parser.add_argument('--max_seq_len', type=int, default=90,
                        help='Maximum sequence length')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')

    # Model
    parser.add_argument('--hidden_channels', type=int, default=64,
                        help='Hidden channels in ST-GCN')
    parser.add_argument('--num_blocks', type=int, default=6,
                        help='Number of ST-GCN blocks')
    parser.add_argument('--temporal_kernel', type=int, default=5,
                        help='Temporal convolution kernel size')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')

    # Training
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--margin', type=float, default=1.0,
                        help='Hinge loss margin')

    # Augmentation
    parser.add_argument('--phase_jitter_min', type=int, default=1,
                        help='Minimum phase jitter frames')
    parser.add_argument('--phase_jitter_max', type=int, default=2,
                        help='Maximum phase jitter frames')
    parser.add_argument('--time_warp_min', type=float, default=0.95,
                        help='Minimum time warp factor')
    parser.add_argument('--time_warp_max', type=float, default=1.05,
                        help='Maximum time warp factor')

    # Saving
    parser.add_argument('--save_dir', type=str, default='/home/work/liveness_detection_4.0/checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='/home/work/liveness_detection_4.0/logs',
                        help='Directory for logs')
    parser.add_argument('--save_every', type=int, default=10,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--val_every', type=int, default=5,
                        help='Validate every N epochs')

    # Device
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')

    args = parser.parse_args()

    # Setup
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = os.path.join(args.log_dir, f'warmup_{timestamp}')

    logger = setup_logging(log_dir)
    writer = SummaryWriter(log_dir)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')

    # Data
    logger.info('Loading data...')
    train_loader = get_dataloader(
        args.data_dir,
        split='train',
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        num_workers=args.num_workers,
        shuffle=True,
    )

    val_loader = get_dataloader(
        args.data_dir,
        split='val',
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        num_workers=args.num_workers,
        shuffle=False,
    )

    logger.info(f'Train samples: {len(train_loader.dataset)}')
    logger.info(f'Val samples: {len(val_loader.dataset)}')

    # Model
    model = LivenessEBM(
        in_channels=5,
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
        temporal_kernel=args.temporal_kernel,
        dropout=args.dropout,
    ).to(device)

    logger.info(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')

    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6,
    )

    # Augmentor
    augmentor = ScheduledAugmentor(
        total_epochs=args.epochs,
        phase_jitter_range=(args.phase_jitter_min, args.phase_jitter_max),
        time_warp_range=(args.time_warp_min, args.time_warp_max),
    )

    # Config
    config = vars(args)
    config['save_dir'] = args.save_dir

    # Trainer
    trainer = WarmupTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        augmentor=augmentor,
        device=device,
        config=config,
        logger=logger,
        writer=writer,
    )

    # Train
    trainer.train(args.epochs)

    writer.close()
    logger.info('Done!')


if __name__ == '__main__':
    main()
