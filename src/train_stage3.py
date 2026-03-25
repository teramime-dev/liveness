"""
Stage 3: Fine-tuning with Real Deepfake Data

Train EBM to discriminate between real and fake videos using actual deepfakes.
Loss: max(0, margin + E(real) - E(fake))
"""

import os
import sys
import argparse
import logging
import pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import LivenessEBM
from src.dataset_deepfake import DeepfakeDataset


def setup_logging(log_dir: str) -> logging.Logger:
    """Setup logging."""
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger('stage3')
    logger.setLevel(logging.INFO)

    # Clear existing handlers
    logger.handlers = []

    fh = logging.FileHandler(os.path.join(log_dir, 'train.log'))
    fh.setLevel(logging.INFO)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


class Stage3Trainer:
    """Trainer for Stage 3: Fine-tuning with real deepfakes."""

    def __init__(
        self,
        model: LivenessEBM,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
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
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.logger = logger
        self.writer = writer

        self.margin = config.get('margin', 1.0)
        self.save_dir = Path(config.get('save_dir', 'checkpoints'))
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.best_val_acc = 0.0
        self.best_val_auc = 0.0
        self.global_step = 0

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        total_loss = 0.0
        total_real_energy = 0.0
        total_fake_energy = 0.0
        correct = 0
        total = 0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            features = batch['features'].to(self.device)  # (B, T, N, C)
            mask = batch['mask'].to(self.device)  # (B, T)
            labels = batch['label'].to(self.device)  # (B,)
            edge_index = batch['edge_index'][0].to(self.device)

            # Set graph structure
            if self.model.edge_index is None:
                self.model.set_graph(edge_index)

            # Skip if all masks are zero
            if mask.sum() == 0:
                continue

            # Separate real and fake
            real_mask = labels == 0
            fake_mask = labels == 1

            if real_mask.sum() == 0 or fake_mask.sum() == 0:
                continue

            real_features = features[real_mask]
            fake_features = features[fake_mask]
            real_seq_mask = mask[real_mask]
            fake_seq_mask = mask[fake_mask]

            # Forward pass
            self.optimizer.zero_grad()

            # Real energy (should be LOW)
            real_energy = self.model(real_features, real_seq_mask)

            # Fake energy (should be HIGH)
            fake_energy = self.model(fake_features, fake_seq_mask)

            # Hinge loss: max(0, margin + E(real) - E(fake))
            # We want E(real) < E(fake), so loss = 0 when E(fake) - E(real) > margin
            min_size = min(len(real_energy), len(fake_energy))
            if min_size == 0:
                continue

            real_e = real_energy[:min_size]
            fake_e = fake_energy[:min_size]

            loss = torch.relu(self.margin + real_e - fake_e).mean()

            # Add regularization to prevent energy collapse
            reg_loss = 0.01 * (real_energy.mean() ** 2 + fake_energy.mean() ** 2)
            total_loss_val = loss + reg_loss

            # Backward
            total_loss_val.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Compute accuracy (energy-based)
            with torch.no_grad():
                all_energy = self.model(features, mask)
                threshold = 0.0  # Simple threshold
                predictions = (all_energy > threshold).long()
                correct += (predictions == labels).sum().item()
                total += len(labels)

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
                'gap': f'{gap:.2f}',
            })

            # TensorBoard
            self.writer.add_scalar('train/loss', loss.item(), self.global_step)
            self.writer.add_scalar('train/real_energy', real_energy.mean().item(), self.global_step)
            self.writer.add_scalar('train/fake_energy', fake_energy.mean().item(), self.global_step)
            self.writer.add_scalar('train/energy_gap', gap, self.global_step)

            self.global_step += 1

        metrics = {
            'loss': total_loss / max(num_batches, 1),
            'real_energy': total_real_energy / max(num_batches, 1),
            'fake_energy': total_fake_energy / max(num_batches, 1),
            'accuracy': correct / max(total, 1),
        }

        return metrics

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate model."""
        if self.val_loader is None:
            return {}

        self.model.eval()

        all_energies = []
        all_labels = []
        total_loss = 0.0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc='Validation'):
            features = batch['features'].to(self.device)
            mask = batch['mask'].to(self.device)
            labels = batch['label'].to(self.device)

            if mask.sum() == 0:
                continue

            energy = self.model(features, mask)

            all_energies.extend(energy.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

            # Compute loss for real/fake pairs
            real_mask = labels == 0
            fake_mask = labels == 1

            if real_mask.sum() > 0 and fake_mask.sum() > 0:
                real_e = energy[real_mask]
                fake_e = energy[fake_mask]
                min_size = min(len(real_e), len(fake_e))
                if min_size > 0:
                    loss = torch.relu(self.margin + real_e[:min_size] - fake_e[:min_size]).mean()
                    total_loss += loss.item()
                    num_batches += 1

        # Compute metrics
        energies = np.array(all_energies)
        labels = np.array(all_labels)

        if len(energies) == 0:
            return {'val_loss': 0, 'val_accuracy': 0, 'val_best_accuracy': 0,
                    'val_best_threshold': 0, 'val_auc': 0.5,
                    'val_real_energy_mean': 0, 'val_fake_energy_mean': 0,
                    'val_energy_gap': 0}

        # Find optimal threshold
        real_energies = energies[labels == 0]
        fake_energies = energies[labels == 1]

        if len(real_energies) == 0 or len(fake_energies) == 0:
            return {'val_loss': total_loss / max(num_batches, 1),
                    'val_accuracy': 0.5, 'val_best_accuracy': 0.5,
                    'val_best_threshold': 0, 'val_auc': 0.5,
                    'val_real_energy_mean': real_energies.mean() if len(real_energies) > 0 else 0,
                    'val_fake_energy_mean': fake_energies.mean() if len(fake_energies) > 0 else 0,
                    'val_energy_gap': 0}

        # AUC-like metric
        correct_pairs = 0
        total_pairs = 0
        for r_e in real_energies[:100]:  # Sample for speed
            for f_e in fake_energies[:100]:
                total_pairs += 1
                if r_e < f_e:
                    correct_pairs += 1

        auc = correct_pairs / max(total_pairs, 1)

        # Accuracy at threshold=0
        predictions = (energies > 0).astype(int)
        accuracy = (predictions == labels).mean()

        # Best threshold search
        thresholds = np.percentile(energies, np.arange(0, 100, 5))
        best_acc = 0
        best_thresh = 0
        for thresh in thresholds:
            pred = (energies > thresh).astype(int)
            acc = (pred == labels).mean()
            if acc > best_acc:
                best_acc = acc
                best_thresh = thresh

        metrics = {
            'val_loss': total_loss / max(num_batches, 1),
            'val_accuracy': accuracy,
            'val_best_accuracy': best_acc,
            'val_best_threshold': best_thresh,
            'val_auc': auc,
            'val_real_energy_mean': real_energies.mean(),
            'val_fake_energy_mean': fake_energies.mean(),
            'val_energy_gap': fake_energies.mean() - real_energies.mean(),
        }

        # TensorBoard
        for k, v in metrics.items():
            self.writer.add_scalar(f'val/{k}', v, epoch)

        return metrics

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'global_step': self.global_step,
            'config': self.config,
            'best_val_acc': self.best_val_acc,
            'best_val_auc': self.best_val_auc,
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        # Save latest
        torch.save(checkpoint, self.save_dir / 'stage3_latest.pt')

        # Save periodic
        if (epoch + 1) % self.config.get('save_every', 10) == 0:
            torch.save(checkpoint, self.save_dir / f'stage3_epoch_{epoch+1}.pt')

        # Save best
        if is_best:
            torch.save(checkpoint, self.save_dir / 'stage3_best.pt')
            self.logger.info(f'Saved best model at epoch {epoch+1}')

    def train(self, num_epochs: int):
        """Full training loop."""
        self.logger.info(f'Starting Stage 3 training for {num_epochs} epochs')
        self.logger.info(f'Margin: {self.margin}')

        for epoch in range(num_epochs):
            # Train
            train_metrics = self.train_epoch(epoch)

            self.logger.info(
                f'Epoch {epoch+1}/{num_epochs} - '
                f'Loss: {train_metrics["loss"]:.4f}, '
                f'E_real: {train_metrics["real_energy"]:.4f}, '
                f'E_fake: {train_metrics["fake_energy"]:.4f}, '
                f'Acc: {train_metrics["accuracy"]:.4f}'
            )

            # Validate
            if (epoch + 1) % self.config.get('val_every', 1) == 0:
                val_metrics = self.validate(epoch)

                if val_metrics:
                    self.logger.info(
                        f'Validation - '
                        f'Loss: {val_metrics["val_loss"]:.4f}, '
                        f'Acc: {val_metrics["val_accuracy"]:.4f}, '
                        f'BestAcc: {val_metrics["val_best_accuracy"]:.4f}, '
                        f'AUC: {val_metrics["val_auc"]:.4f}, '
                        f'Gap: {val_metrics["val_energy_gap"]:.4f}'
                    )

                    # Check for best
                    is_best = val_metrics['val_auc'] > self.best_val_auc
                    if is_best:
                        self.best_val_auc = val_metrics['val_auc']
                        self.best_val_acc = val_metrics['val_best_accuracy']

                    self.save_checkpoint(epoch, is_best)
                else:
                    self.save_checkpoint(epoch, is_best=False)
            else:
                self.save_checkpoint(epoch, is_best=False)

            # Scheduler step
            if self.scheduler is not None:
                self.scheduler.step()

        self.logger.info('Stage 3 training completed')
        self.logger.info(f'Best Val AUC: {self.best_val_auc:.4f}')
        self.logger.info(f'Best Val Acc: {self.best_val_acc:.4f}')


def main():
    parser = argparse.ArgumentParser(description='Stage 3: Fine-tuning with Real Deepfakes')

    # Data
    parser.add_argument('--deepfake_dir', type=str,
                        default='/home/work/003.딥페이크/1.Training',
                        help='Path to deepfake dataset')
    parser.add_argument('--metadata_path', type=str,
                        default='/home/work/ai-hub-lipreading/aihub_landmarks_preprocess/metadata.pkl',
                        help='Path to metadata.pkl with edge_index')
    parser.add_argument('--cache_dir', type=str,
                        default='/home/work/deepfake_cache',
                        help='Directory to cache extracted landmarks')
    parser.add_argument('--max_seq_len', type=int, default=90)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=0,
                        help='DataLoader workers (0 for main thread)')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Max samples per class (for testing)')

    # Model
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoints/stage2_latest.pt',
                        help='Path to Stage 2 checkpoint to fine-tune')
    parser.add_argument('--hidden_channels', type=int, default=128)
    parser.add_argument('--num_blocks', type=int, default=8)

    # Training
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate (lower for fine-tuning)')
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--margin', type=float, default=1.0,
                        help='Hinge loss margin')

    # Saving
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs')
    parser.add_argument('--save_every', type=int, default=5)
    parser.add_argument('--val_every', type=int, default=1)

    # Device
    parser.add_argument('--device', type=str, default='cuda')

    args = parser.parse_args()

    # Setup
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = os.path.join(args.log_dir, f'stage3_{timestamp}')

    logger = setup_logging(log_dir)
    writer = SummaryWriter(log_dir)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')

    # Load metadata for edge_index
    logger.info('Loading metadata...')
    with open(args.metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    edge_index = np.array(metadata['edge_index'])
    logger.info(f'Edge index shape: {edge_index.shape}')

    # Create dataset
    logger.info('Creating dataset...')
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

    dataset = DeepfakeDataset(
        real_dirs=real_dirs,
        fake_dirs=fake_dirs,
        edge_index=edge_index,
        max_seq_len=args.max_seq_len,
        cache_dir=args.cache_dir,
        max_samples=args.max_samples,
    )

    # Split into train/val (80/20)
    total_size = len(dataset)
    val_size = int(0.2 * total_size)
    train_size = total_size - val_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    logger.info(f'Train samples: {len(train_dataset)}')
    logger.info(f'Val samples: {len(val_dataset)}')

    # Create model
    from src.constants import NUM_NODES
    model = LivenessEBM(
        in_channels=5,
        hidden_channels=args.hidden_channels,
        num_nodes=NUM_NODES,
        num_edges=len(edge_index),
        num_blocks=args.num_blocks,
        temporal_kernel=5,
        dropout=0.1,
    ).to(device)

    # Load checkpoint if exists
    if args.checkpoint and os.path.exists(args.checkpoint):
        logger.info(f'Loading checkpoint from {args.checkpoint}')
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        logger.info('Checkpoint loaded')
    else:
        logger.info('Starting from scratch (no checkpoint)')

    logger.info(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')

    # Optimizer (lower LR for fine-tuning)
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
    trainer = Stage3Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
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
