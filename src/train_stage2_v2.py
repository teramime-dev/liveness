"""
Stage 2 V2: Multi-Head EBM Training

Uses MultiHeadLivenessEBM with specialized heads (temporal, spatial, frequency).
Loads warmup checkpoint for encoder + energy_head, trains new specialized heads.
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

from src.v2.model import MultiHeadLivenessEBM
from src.dataset import LandmarkDataset, get_dataloader
from src.langevin import (
    LangevinSampler, LocalPrior, PriorConfig,
    EdgeStatistics, create_prior_from_data
)


def setup_logging(log_dir: str) -> logging.Logger:
    """Setup logging"""
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger('stage2_v2')
    logger.setLevel(logging.INFO)

    # Clear existing handlers
    logger.handlers = []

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


class Stage2V2Trainer:
    """Trainer for Stage 2 V2: Multi-Head EBM"""

    def __init__(
        self,
        model: MultiHeadLivenessEBM,
        train_loader: DataLoader,
        val_loader: DataLoader,
        langevin_sampler: LangevinSampler,
        optimizer: optim.Optimizer,
        scheduler: Optional[optim.lr_scheduler._LRScheduler],
        device: torch.device,
        config: Dict[str, Any],
        logger: logging.Logger,
        writer: SummaryWriter,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.sampler = langevin_sampler
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.logger = logger
        self.writer = writer

        self.use_hinge = config.get('use_hinge', False)
        self.margin = config.get('margin', 1.0)
        self.reg_weight = config.get('reg_weight', 0.01)

        self.save_dir = Path(config.get('save_dir', 'checkpoints'))
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.best_val_loss = float('-inf')  # Want larger gap
        self.global_step = 0

        # Replay buffer for negative samples
        self.use_replay_buffer = config.get('use_replay_buffer', True)
        self.replay_buffer = []
        self.replay_buffer_size = config.get('replay_buffer_size', 10000)
        self.replay_ratio = config.get('replay_ratio', 0.5)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()

        total_loss = 0.0
        total_pos_energy = 0.0
        total_neg_energy = 0.0
        total_reg = 0.0
        head_energies = {k: 0.0 for k in ['general', 'temporal', 'spatial', 'frequency']}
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

            B = features.shape[0]

            self.optimizer.zero_grad()

            # Positive (real) energy with head breakdown
            pos_energies = self.model(features, mask, return_heads=True)
            pos_energy = pos_energies['total']

            # Generate negative samples via Langevin
            if self.use_replay_buffer and len(self.replay_buffer) > 0 and np.random.rand() < self.replay_ratio:
                # Sample from replay buffer
                with torch.no_grad():
                    buffer_indices = np.random.choice(
                        len(self.replay_buffer),
                        size=min(B, len(self.replay_buffer)),
                        replace=False
                    )
                    neg_landmarks = torch.stack([self.replay_buffer[i][0] for i in buffer_indices]).to(self.device)
                    neg_features = torch.stack([self.replay_buffer[i][1] for i in buffer_indices]).to(self.device)
                    neg_mask = mask[:len(buffer_indices)]
            else:
                # Generate new samples via Langevin
                neg_landmarks, neg_features = self.sampler.sample(
                    landmarks, features, mask
                )

                # Add to replay buffer
                if self.use_replay_buffer:
                    with torch.no_grad():
                        for b in range(B):
                            self.replay_buffer.append((
                                neg_landmarks[b].cpu(),
                                neg_features[b].cpu(),
                            ))
                            if len(self.replay_buffer) > self.replay_buffer_size:
                                self.replay_buffer.pop(0)

                neg_mask = mask

            # Negative energy
            neg_energies = self.model(neg_features, neg_mask, return_heads=True)
            neg_energy = neg_energies['total']

            # Loss
            if self.use_hinge:
                loss = torch.relu(self.margin + pos_energy - neg_energy).mean()
            else:
                # Contrastive divergence: E(pos) - E(neg)
                loss = pos_energy.mean() - neg_energy.mean()

            # Regularization
            reg = self.reg_weight * (pos_energy ** 2 + neg_energy ** 2).mean()
            loss = loss + reg

            # Backward
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # Logging
            total_loss += loss.item()
            total_pos_energy += pos_energy.mean().item()
            total_neg_energy += neg_energy.mean().item()
            total_reg += reg.item()

            for key in head_energies:
                head_energies[key] += pos_energies[key].mean().item()

            num_batches += 1

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'E+': pos_energy.mean().item(),
                'E-': neg_energy.mean().item(),
                'gap': (neg_energy - pos_energy).mean().item(),
            })

            # TensorBoard
            self.writer.add_scalar('train/loss', loss.item(), self.global_step)
            self.writer.add_scalar('train/pos_energy', pos_energy.mean().item(), self.global_step)
            self.writer.add_scalar('train/neg_energy', neg_energy.mean().item(), self.global_step)
            self.writer.add_scalar('train/energy_gap', (neg_energy - pos_energy).mean().item(), self.global_step)

            # Log head energies
            for key in head_energies:
                self.writer.add_scalar(f'train/head_{key}', pos_energies[key].mean().item(), self.global_step)

            self.global_step += 1

        # Epoch metrics
        metrics = {
            'loss': total_loss / num_batches,
            'pos_energy': total_pos_energy / num_batches,
            'neg_energy': total_neg_energy / num_batches,
            'reg': total_reg / num_batches,
        }

        for key in head_energies:
            metrics[f'head_{key}'] = head_energies[key] / num_batches

        return metrics

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate model"""
        self.model.eval()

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

            # Positive energy
            pos_energy = self.model(features, mask)

            # Generate negatives
            with torch.enable_grad():
                neg_landmarks, neg_features = self.sampler.sample(
                    landmarks, features, mask
                )

            # Negative energy
            neg_energy = self.model(neg_features.detach(), mask)

            if self.use_hinge:
                loss = torch.relu(self.margin + pos_energy - neg_energy).mean()
            else:
                loss = pos_energy.mean() - neg_energy.mean()

            total_loss += loss.item()
            total_pos_energy += pos_energy.mean().item()
            total_neg_energy += neg_energy.mean().item()
            num_batches += 1

        metrics = {
            'val_loss': total_loss / num_batches,
            'val_pos_energy': total_pos_energy / num_batches,
            'val_neg_energy': total_neg_energy / num_batches,
            'val_energy_gap': (total_neg_energy - total_pos_energy) / num_batches,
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
            'head_weights': self.model.head_weights,
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        # Save latest
        torch.save(checkpoint, self.save_dir / 'stage2_v2_latest.pt')

        # Save periodic
        if (epoch + 1) % self.config.get('save_every', 10) == 0:
            torch.save(checkpoint, self.save_dir / f'stage2_v2_epoch_{epoch+1}.pt')

        # Save best
        if is_best:
            torch.save(checkpoint, self.save_dir / 'stage2_v2_best.pt')
            self.logger.info(f'Saved best model at epoch {epoch+1}')

    def train(self, num_epochs: int, start_epoch: int = 0):
        """Full training loop"""
        self.logger.info(f'Starting Stage 2 V2 training for {num_epochs} epochs (from epoch {start_epoch})')

        for epoch in range(start_epoch, num_epochs):
            # Train
            train_metrics = self.train_epoch(epoch)

            # Log
            self.logger.info(
                f'Epoch {epoch+1}/{num_epochs} - '
                f'Loss: {train_metrics["loss"]:.4f}, '
                f'E+: {train_metrics["pos_energy"]:.4f}, '
                f'E-: {train_metrics["neg_energy"]:.4f}, '
                f'Gap: {train_metrics["neg_energy"] - train_metrics["pos_energy"]:.4f}'
            )

            # Log head energies
            self.logger.info(
                f'  Heads - G: {train_metrics["head_general"]:.2f}, '
                f'T: {train_metrics["head_temporal"]:.2f}, '
                f'S: {train_metrics["head_spatial"]:.2f}, '
                f'F: {train_metrics["head_frequency"]:.2f}'
            )

            # Validate
            if (epoch + 1) % self.config.get('val_every', 1) == 0:
                val_metrics = self.validate(epoch)

                self.logger.info(
                    f'Validation - '
                    f'Loss: {val_metrics["val_loss"]:.4f}, '
                    f'E+: {val_metrics["val_pos_energy"]:.4f}, '
                    f'E-: {val_metrics["val_neg_energy"]:.4f}, '
                    f'Gap: {val_metrics["val_energy_gap"]:.4f}'
                )

                # Save best (larger gap is better)
                is_best = val_metrics['val_energy_gap'] > self.best_val_loss
                if is_best:
                    self.best_val_loss = val_metrics['val_energy_gap']

                self.save_checkpoint(epoch, is_best)
            else:
                self.save_checkpoint(epoch, is_best=False)

            # Scheduler step
            if self.scheduler is not None:
                self.scheduler.step()

        self.logger.info('Stage 2 V2 training completed')


def main():
    parser = argparse.ArgumentParser(description='Stage 2 V2: Multi-Head EBM Training')

    # Data
    parser.add_argument('--data_dir', type=str, default='/home/work/ai-hub-lipreading/aihub_landmarks_preprocess',
                        help='Path to data directory')
    parser.add_argument('--max_seq_len', type=int, default=90,
                        help='Maximum sequence length')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=16,
                        help='Number of data loading workers')

    # Model
    parser.add_argument('--hidden_channels', type=int, default=128,
                        help='Hidden channels in ST-GCN')
    parser.add_argument('--num_blocks', type=int, default=8,
                        help='Number of ST-GCN blocks')
    parser.add_argument('--temporal_kernel', type=int, default=5,
                        help='Temporal convolution kernel size')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')
    parser.add_argument('--head_hidden', type=int, default=64,
                        help='Hidden dim for specialized heads')

    # Load from warmup
    parser.add_argument('--warmup_ckpt', type=str, default='checkpoints/warmup_best.pt',
                        help='Path to warmup checkpoint to load')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to stage2_v2 checkpoint to resume training')

    # Training
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--use_hinge', action='store_true',
                        help='Use hinge loss instead of CD loss')
    parser.add_argument('--margin', type=float, default=1.0,
                        help='Hinge loss margin')
    parser.add_argument('--reg_weight', type=float, default=0.01,
                        help='Energy regularization weight')

    # Langevin
    parser.add_argument('--langevin_steps', type=int, default=20,
                        help='Number of Langevin steps')
    parser.add_argument('--langevin_step_size', type=float, default=0.01,
                        help='Langevin step size')
    parser.add_argument('--langevin_noise', type=float, default=0.005,
                        help='Langevin noise scale')
    parser.add_argument('--prior_weight', type=float, default=1.0,
                        help='Weight for prior energy in Langevin')

    # Replay buffer
    parser.add_argument('--use_replay_buffer', action='store_true',
                        help='Use replay buffer for negatives')
    parser.add_argument('--replay_buffer_size', type=int, default=10000,
                        help='Replay buffer size')
    parser.add_argument('--replay_ratio', type=float, default=0.5,
                        help='Ratio of samples from replay buffer')

    # Saving
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='Directory for logs')
    parser.add_argument('--save_every', type=int, default=10,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--val_every', type=int, default=1,
                        help='Validate every N epochs')

    # Device
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')

    args = parser.parse_args()

    # Setup
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = os.path.join(args.log_dir, f'stage2_v2_{timestamp}')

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

    # Model - MultiHeadLivenessEBM
    model = MultiHeadLivenessEBM(
        in_channels=5,
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
        temporal_kernel=args.temporal_kernel,
        dropout=args.dropout,
        head_hidden=args.head_hidden,
    ).to(device)

    # Load warmup checkpoint (encoder + energy_head)
    if args.warmup_ckpt and os.path.exists(args.warmup_ckpt):
        logger.info(f'Loading warmup checkpoint: {args.warmup_ckpt}')
        loaded_params = model.load_warmup_checkpoint(args.warmup_ckpt)
        logger.info(f'Loaded {loaded_params} parameters from warmup')
    else:
        logger.warning('No warmup checkpoint provided, training from scratch')

    # Resume if provided
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        logger.info(f'Resuming from: {args.resume}')
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        logger.info(f'Resuming from epoch {start_epoch}')

    # Log model info
    trainable = model.get_trainable_params()
    logger.info(f'Model parameters:')
    for k, v in trainable.items():
        logger.info(f'  {k}: {v:,}')

    # Initialize graph structure
    first_batch = next(iter(train_loader))
    edge_index = first_batch['edge_index'][0].to(device)
    model.set_graph(edge_index)
    logger.info('Graph structure initialized')

    # Create prior from training data
    logger.info('Computing edge statistics from training data...')
    prior_config = PriorConfig(
        lambda_lip_outer=1.0,
        lambda_lip_inner=1.0,
        lambda_lip_outer_inner=0.6,
        lambda_lip_corner=0.6,
        lambda_chin=0.2,
        lambda_chin_lip=0.05,
        lambda_align=0.3,
    )
    prior = create_prior_from_data(
        train_loader,
        device=device,
        config=prior_config,
        num_samples=1000,
    )

    # Langevin sampler
    sampler = LangevinSampler(
        model=model,
        prior=prior,
        num_steps=args.langevin_steps,
        step_size=args.langevin_step_size,
        noise_scale=args.langevin_noise,
        prior_weight=args.prior_weight,
    )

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

    # Config
    config = vars(args)

    # Trainer
    trainer = Stage2V2Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        langevin_sampler=sampler,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config,
        logger=logger,
        writer=writer,
    )

    # Train
    trainer.train(args.epochs, start_epoch)

    writer.close()
    logger.info('Done!')


if __name__ == '__main__':
    main()
