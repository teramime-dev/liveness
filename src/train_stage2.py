"""
Stage 2: Prior-guided Langevin Training

Train EBM with real samples and Langevin-generated negative samples.
Goal: Form precise real manifold energy landscape using model-generated negatives.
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
from src.langevin import (
    LangevinSampler, LocalPrior, PriorConfig,
    EdgeStatistics, create_prior_from_data
)


def setup_logging(log_dir: str) -> logging.Logger:
    """Setup logging"""
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger('stage2')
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


class Stage2Trainer:
    """Trainer for Stage 2: Prior-guided Langevin"""

    def __init__(
        self,
        model: LivenessEBM,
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

        self.best_val_loss = float('inf')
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
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            # Move to device
            features = batch['features'].to(self.device)  # (B, T, N, C)
            landmarks = batch['landmarks'].to(self.device)  # (B, T, N, 2)
            mask = batch['mask'].to(self.device)  # (B, T)
            edge_index = batch['edge_index'][0].to(self.device)  # (E, 2)

            # Graph structure is pre-initialized before DataParallel wrapping

            # Skip invalid batches
            if mask.sum() == 0:
                continue

            B = features.shape[0]

            self.optimizer.zero_grad()

            # Positive (real) energy
            pos_energy = self.model(features, mask)  # (B,)

            # Generate negative samples via Langevin
            # Generate negative samples (Langevin needs gradient internally, but we don't backprop through it)
            # Optionally use replay buffer
            if self.use_replay_buffer and len(self.replay_buffer) > 0 and np.random.rand() < self.replay_ratio:
                # Sample from replay buffer (no grad needed)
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
                # Generate new samples via Langevin (needs grad internally)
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

            # Negative energy (need grad for model update)
            neg_energy = self.model(neg_features, neg_mask)  # (B,)

            # Loss
            if self.use_hinge:
                # Hinge loss
                loss = torch.relu(self.margin + pos_energy - neg_energy).mean()
            else:
                # Contrastive divergence style: E(pos) - E(neg)
                loss = pos_energy.mean() - neg_energy.mean()

            # Regularization: penalize large energy magnitudes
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
            self.writer.add_scalar('train/reg', reg.item(), self.global_step)

            self.global_step += 1

        # Epoch metrics
        metrics = {
            'loss': total_loss / num_batches,
            'pos_energy': total_pos_energy / num_batches,
            'neg_energy': total_neg_energy / num_batches,
            'reg': total_reg / num_batches,
        }

        return metrics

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

            # Positive energy (no grad needed)
            with torch.no_grad():
                pos_energy = self.model(features, mask)

            # Generate negatives (needs grad for Langevin dynamics)
            with torch.enable_grad():
                neg_landmarks, neg_features = self.sampler.sample(
                    landmarks, features, mask
                )

            # Negative energy (no grad needed)
            with torch.no_grad():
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
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        # Save latest
        torch.save(checkpoint, self.save_dir / 'stage2_latest.pt')

        # Save periodic
        if (epoch + 1) % self.config.get('save_every', 5) == 0:
            torch.save(checkpoint, self.save_dir / f'stage2_epoch_{epoch+1}.pt')

        # Save best
        if is_best:
            torch.save(checkpoint, self.save_dir / 'stage2_best.pt')
            self.logger.info(f'Saved best model at epoch {epoch+1}')

    def train(self, num_epochs: int, start_epoch: int = 0):
        """Full training loop"""
        self.logger.info(f'Starting Stage 2 training for {num_epochs} epochs (from epoch {start_epoch})')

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

            # Validate
            if (epoch + 1) % self.config.get('val_every', 5) == 0:
                val_metrics = self.validate(epoch)

                self.logger.info(
                    f'Validation - '
                    f'Loss: {val_metrics["val_loss"]:.4f}, '
                    f'E+: {val_metrics["val_pos_energy"]:.4f}, '
                    f'E-: {val_metrics["val_neg_energy"]:.4f}, '
                    f'Gap: {val_metrics["val_energy_gap"]:.4f}'
                )

                # Save best
                is_best = val_metrics['val_energy_gap'] > self.best_val_loss  # Want larger gap
                if is_best:
                    self.best_val_loss = val_metrics['val_energy_gap']

                self.save_checkpoint(epoch, is_best)
            else:
                self.save_checkpoint(epoch, is_best=False)

            # Scheduler step
            if self.scheduler is not None:
                self.scheduler.step()

        self.logger.info('Stage 2 training completed')

        # Log edge importance
        edge_importance = self.model.get_edge_importance()
        self.logger.info(f'Final edge importance stats:')
        for i, block_imp in enumerate(edge_importance):
            self.logger.info(f'  Block {i}: mean={block_imp.mean():.4f}, std={block_imp.std():.4f}')


def main():
    parser = argparse.ArgumentParser(description='Stage 2: Prior-guided Langevin Training')

    # Data
    parser.add_argument('--data_dir', type=str, default='/home/neuron/liveness_detection/data',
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

    # Load from warmup
    parser.add_argument('--warmup_ckpt', type=str, default=None,
                        help='Path to warmup checkpoint to load')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to stage2 checkpoint to resume training')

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

    # Prior
    parser.add_argument('--lambda_lip_outer', type=float, default=1.0)
    parser.add_argument('--lambda_lip_inner', type=float, default=1.0)
    parser.add_argument('--lambda_lip_outer_inner', type=float, default=0.6)
    parser.add_argument('--lambda_lip_corner', type=float, default=0.6)
    parser.add_argument('--lambda_chin', type=float, default=0.2)
    parser.add_argument('--lambda_chin_lip', type=float, default=0.05)
    parser.add_argument('--lambda_align', type=float, default=0.3)

    # Replay buffer
    parser.add_argument('--use_replay_buffer', action='store_true',
                        help='Use replay buffer for negatives')
    parser.add_argument('--replay_buffer_size', type=int, default=10000,
                        help='Replay buffer size')
    parser.add_argument('--replay_ratio', type=float, default=0.5,
                        help='Ratio of samples from replay buffer')

    # Saving
    parser.add_argument('--save_dir', type=str, default='/home/neuron/liveness_detection/checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='/home/neuron/liveness_detection/logs',
                        help='Directory for logs')
    parser.add_argument('--save_every', type=int, default=10,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--val_every', type=int, default=5,
                        help='Validate every N epochs')

    # Device
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    parser.add_argument('--gpus', type=str, default=None,
                        help='GPU ids to use (e.g., "0,1" for DataParallel)')

    args = parser.parse_args()

    # Setup
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = os.path.join(args.log_dir, f'stage2_{timestamp}')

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

    # If resuming, load config from checkpoint first
    if args.resume:
        logger.info(f'Loading config from resume checkpoint: {args.resume}')
        resume_ckpt = torch.load(args.resume, map_location=device)
        resume_config = resume_ckpt.get('config', {})
        # Override model architecture args with checkpoint config
        args.hidden_channels = resume_config.get('hidden_channels', args.hidden_channels)
        args.num_blocks = resume_config.get('num_blocks', args.num_blocks)
        args.temporal_kernel = resume_config.get('temporal_kernel', args.temporal_kernel)
        args.dropout = resume_config.get('dropout', args.dropout)
        logger.info(f'Using hidden_channels={args.hidden_channels}, num_blocks={args.num_blocks}')

    # Model
    model = LivenessEBM(
        in_channels=5,
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
        temporal_kernel=args.temporal_kernel,
        dropout=args.dropout,
    ).to(device)

    # Load warmup checkpoint if provided
    if args.warmup_ckpt:
        logger.info(f'Loading warmup checkpoint: {args.warmup_ckpt}')
        ckpt = torch.load(args.warmup_ckpt, map_location=device)
        # Use strict=False to handle minor architecture differences
        missing, unexpected = model.load_state_dict(ckpt['model_state_dict'], strict=False)
        if missing:
            logger.warning(f'Missing keys: {missing}')
        if unexpected:
            logger.warning(f'Unexpected keys (ignored): {unexpected}')
        logger.info('Warmup checkpoint loaded')

    # Pre-initialize graph structure before DataParallel
    first_batch = next(iter(train_loader))
    edge_index = first_batch['edge_index'][0].to(device)
    model.set_graph(edge_index)
    logger.info('Graph structure initialized')

    # Wrap with DataParallel if multiple GPUs specified
    gpu_ids = None
    if args.gpus:
        gpu_ids = [int(x) for x in args.gpus.split(',')]
        if len(gpu_ids) > 1:
            model = nn.DataParallel(model, device_ids=gpu_ids)
            logger.info(f'Using DataParallel with GPUs: {gpu_ids}')

    logger.info(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')

    # Create prior
    prior_config = PriorConfig(
        lambda_lip_outer=args.lambda_lip_outer,
        lambda_lip_inner=args.lambda_lip_inner,
        lambda_lip_outer_inner=args.lambda_lip_outer_inner,
        lambda_lip_corner=args.lambda_lip_corner,
        lambda_chin=args.lambda_chin,
        lambda_chin_lip=args.lambda_chin_lip,
        lambda_align=args.lambda_align,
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
        step_size=args.langevin_step_size,
        noise_scale=args.langevin_noise,
        num_steps=args.langevin_steps,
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
    config['save_dir'] = args.save_dir

    # Trainer
    trainer = Stage2Trainer(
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

    # Resume from checkpoint if provided
    start_epoch = 0
    if args.resume:
        logger.info(f'Resuming from checkpoint: {args.resume}')
        ckpt = resume_ckpt  # Already loaded above
        # Use strict=False to handle buffer keys like _edge_i, _edge_j
        model.load_state_dict(ckpt['model_state_dict'], strict=False)
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt and scheduler is not None:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt.get('epoch', 0) + 1
        trainer.global_step = ckpt.get('global_step', 0)
        logger.info(f'Resumed from epoch {start_epoch}')

    # Train
    trainer.train(args.epochs, start_epoch=start_epoch)

    writer.close()
    logger.info('Done!')


if __name__ == '__main__':
    main()
