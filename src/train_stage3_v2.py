#!/usr/bin/env python3
"""
Stage 3 Training V2 - Real vs Fake Classification (Original 방식)
================================================================

Original의 학습 방식을 따름:
- MultiHeadLivenessEBM (V2 모델)
- Video-level split (공정한 평가)
- Class balancing (Real/Fake 균형)
- Deepfake type balancing (5개 타입 균형)

Usage:
    python src/train_stage3_v2.py \
        --data_dir /home/work/dfdc-preprocessed/landmarks_cache \
        --stage2_ckpt checkpoints/v2_curriculum/best.pt \
        --save_dir checkpoints/stage3_v2
"""

import os
import sys
import argparse
import random
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.v2.model import MultiHeadLivenessEBM


# ============================================================================
# Stage 3 Dataset with Balancing
# ============================================================================

class Stage3DatasetV2(Dataset):
    """
    Stage 3 Dataset with Video-level Split and Class Balancing.

    Original 방식:
    - Video-level split: 같은 비디오의 클립이 train/val에 섞이지 않음
    - Class balance: Real/Fake 균형
    - Type balance: 딥페이크 타입별 균형 샘플링
    """

    DEEPFAKE_TYPES = ['audio_driven', 'dffs2', 'dfl3', 'fo4', 'fsgan5']

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        max_seq_len: int = 90,
        balance_classes: bool = True,
        seed: int = 42,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_seq_len = max_seq_len
        self.balance_classes = balance_classes

        # Load all npz files
        self.all_files = self._load_files()

        # Video-level split
        self.data = self._video_level_split(seed)

        # Build index for balanced sampling
        self._build_index()

        # Build edge index
        self.edge_index = self._build_edge_index()

        print(f"Stage3DatasetV2 [{split}]: {len(self)} samples")
        print(f"  Real: {len(self.real_indices)}, Fake: {len(self.fake_indices)}")
        for dtype, indices in self.type_indices.items():
            if len(indices) > 0:
                print(f"    {dtype}: {len(indices)}")

    def _load_files(self) -> List[Dict]:
        """Load all npz files with metadata."""
        files = []

        # Real files (support nested structure like real/real1/*.npz)
        real_dir = self.data_dir / 'real'
        if real_dir.exists():
            for f in real_dir.glob('**/*.npz'):
                video_id = f.stem.split('_clip_')[0] if '_clip_' in f.stem else f.stem
                files.append({
                    'path': f,
                    'label': 'real',
                    'video_id': video_id,
                    'deepfake_type': 'real',
                })

        # Fake files (by type)
        for dtype in self.DEEPFAKE_TYPES:
            fake_dir = self.data_dir / 'fake' / dtype
            if fake_dir.exists():
                for f in fake_dir.glob('*.npz'):
                    video_id = f.stem.split('_clip_')[0] if '_clip_' in f.stem else f.stem
                    files.append({
                        'path': f,
                        'label': 'fake',
                        'video_id': f"{dtype}_{video_id}",  # Prefix to avoid collision
                        'deepfake_type': dtype,
                    })

        # Also check flat structure (fake/*.npz)
        flat_fake_dir = self.data_dir / 'fake'
        if flat_fake_dir.exists():
            for f in flat_fake_dir.glob('*.npz'):
                if f.parent.name == 'fake':  # Direct child, not in subdir
                    # Try to infer type from filename
                    dtype = 'unknown'
                    for t in self.DEEPFAKE_TYPES:
                        if t in f.stem.lower():
                            dtype = t
                            break
                    video_id = f.stem.split('_clip_')[0] if '_clip_' in f.stem else f.stem
                    files.append({
                        'path': f,
                        'label': 'fake',
                        'video_id': video_id,
                        'deepfake_type': dtype,
                    })

        return files

    def _video_level_split(self, seed: int) -> List[Dict]:
        """Video-level train/val/test split (80/10/10)."""
        # Group by video
        video_to_clips = defaultdict(list)
        for clip in self.all_files:
            video_to_clips[clip['video_id']].append(clip)

        # Sort and shuffle for reproducibility
        all_videos = sorted(video_to_clips.keys())
        random.seed(seed)
        random.shuffle(all_videos)

        # Split
        n = len(all_videos)
        n_train = int(0.8 * n)
        n_val = int(0.1 * n)

        if self.split == 'train':
            selected_videos = all_videos[:n_train]
        elif self.split == 'val':
            selected_videos = all_videos[n_train:n_train + n_val]
        else:  # test
            selected_videos = all_videos[n_train + n_val:]

        # Collect clips
        data = []
        for vid in selected_videos:
            data.extend(video_to_clips[vid])

        return data

    def _build_index(self):
        """Build index for balanced sampling."""
        self.real_indices = []
        self.fake_indices = []
        self.type_indices = {t: [] for t in self.DEEPFAKE_TYPES}
        self.type_indices['unknown'] = []

        for i, clip in enumerate(self.data):
            if clip['label'] == 'real':
                self.real_indices.append(i)
            else:
                self.fake_indices.append(i)
                dtype = clip.get('deepfake_type', 'unknown')
                if dtype in self.type_indices:
                    self.type_indices[dtype].append(i)
                else:
                    self.type_indices['unknown'].append(i)

    def _build_edge_index(self) -> np.ndarray:
        """Build adjacency for 57-node lip-chin graph."""
        edges = []

        # Outer lip (0-11)
        for i in range(11):
            edges.append([i, i + 1])
        edges.append([11, 0])

        # Inner lip (12-19)
        for i in range(12, 19):
            edges.append([i, i + 1])
        edges.append([19, 12])

        # Chin (48-56)
        for i in range(48, 56):
            edges.append([i, i + 1])

        # Connections between regions
        edges.extend([
            [0, 48], [11, 56],  # Lip to chin
            [0, 12], [6, 15],   # Outer to inner lip
        ])

        edge_index = np.array(edges, dtype=np.int64).T
        # Make undirected
        edge_index = np.concatenate([edge_index, edge_index[[1, 0]]], axis=1)

        return edge_index

    def __len__(self):
        if self.balance_classes and len(self.real_indices) > 0 and len(self.fake_indices) > 0:
            return 2 * min(len(self.real_indices), len(self.fake_indices))
        return len(self.data)

    def __getitem__(self, idx):
        if self.balance_classes and len(self.real_indices) > 0 and len(self.fake_indices) > 0:
            half = len(self) // 2
            if idx < half:
                # Real sample
                real_idx = self.real_indices[idx % len(self.real_indices)]
                clip = self.data[real_idx]
            else:
                # Fake sample with type balancing
                fake_idx = idx - half
                # Get available types
                available_types = [t for t in self.DEEPFAKE_TYPES
                                 if len(self.type_indices[t]) > 0]
                if len(available_types) > 0:
                    dtype_idx = fake_idx % len(available_types)
                    dtype = available_types[dtype_idx]
                    type_list = self.type_indices[dtype]
                    clip_idx = type_list[(fake_idx // len(available_types)) % len(type_list)]
                else:
                    clip_idx = self.fake_indices[fake_idx % len(self.fake_indices)]
                clip = self.data[clip_idx]
        else:
            clip = self.data[idx]

        # Load data
        data = np.load(clip['path'])
        landmarks = data['landmarks']  # (T, N, C) or (T, N, 2)

        # Handle different formats
        if landmarks.ndim == 2:
            # (T*N, C) -> reshape
            landmarks = landmarks.reshape(-1, 57, landmarks.shape[-1])

        T, N, C = landmarks.shape

        # Truncate
        if T > self.max_seq_len:
            landmarks = landmarks[:self.max_seq_len]
            T = self.max_seq_len

        # Compute features (x, y, vx, vy, theta)
        features = self._compute_features(landmarks)

        # Pad
        if T < self.max_seq_len:
            pad_len = self.max_seq_len - T
            landmarks = np.pad(landmarks, ((0, pad_len), (0, 0), (0, 0)), mode='constant')
            features = np.pad(features, ((0, pad_len), (0, 0), (0, 0)), mode='constant')

        # Mask
        mask = np.zeros(self.max_seq_len, dtype=np.float32)
        mask[:T] = 1.0

        # Label: real=0, fake=1
        label = 0 if clip['label'] == 'real' else 1

        return {
            'landmarks': torch.from_numpy(landmarks).float(),
            'features': torch.from_numpy(features).float(),
            'edge_index': torch.from_numpy(self.edge_index).long(),
            'mask': torch.from_numpy(mask),
            'label': torch.tensor(label, dtype=torch.long),
            'deepfake_type': clip.get('deepfake_type', 'unknown'),
        }

    def _compute_features(self, landmarks: np.ndarray) -> np.ndarray:
        """Compute features: [x, y, vx, vy, theta]."""
        T, N, C = landmarks.shape

        # XY coordinates (use first 2 channels)
        xy = landmarks[:, :, :2]

        # Velocity
        velocity = np.zeros_like(xy)
        velocity[1:] = xy[1:] - xy[:-1]

        # Theta (placeholder)
        theta = np.zeros((T, N, 1), dtype=np.float32)

        features = np.concatenate([xy, velocity, theta], axis=-1)
        return features.astype(np.float32)


# ============================================================================
# Stage 3 Trainer
# ============================================================================

class Stage3TrainerV2:
    """
    Stage 3 Trainer V2 - Original 방식.

    - MultiHeadLivenessEBM 사용
    - Contrastive EBM loss (Real=low, Fake=high)
    - Energy regularization
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader = None,
        save_dir: str = 'checkpoints/stage3_v2',
        lr: float = 1e-4,
        margin: float = 1.0,
        device: str = 'cuda',
    ):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.lr = lr
        self.margin = margin

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=0.01,
        )

        # Scheduler
        total_steps = len(train_loader) * 20  # 20 epochs
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=1e-6,
        )

        # State
        self.epoch = 0
        self.best_auc = 0.0
        self.history = {'train_loss': [], 'val_loss': [], 'val_auc': [], 'val_acc': []}

    def train(self, epochs: int = 20, resume: str = None):
        """Train loop."""
        if resume:
            self.load_checkpoint(resume)

        print(f"\n{'='*60}")
        print("Stage 3 V2 Training: Real vs Fake Classification")
        print(f"  Device: {self.device}")
        print(f"  Train samples: {len(self.train_loader.dataset)}")
        print(f"  Val samples: {len(self.val_loader.dataset)}")
        print(f"  LR: {self.lr}")
        print(f"  Margin: {self.margin}")
        print(f"{'='*60}\n")

        for epoch in range(self.epoch, epochs):
            self.epoch = epoch

            # Train
            train_metrics = self.train_epoch()
            self.history['train_loss'].append(train_metrics['loss'])

            # Validate
            val_metrics = self.validate()
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_auc'].append(val_metrics['auc'])
            self.history['val_acc'].append(val_metrics['acc'])

            # Print
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f} | "
                  f"Acc: {val_metrics['acc']:.4f} | AUC: {val_metrics['auc']:.4f}")
            print(f"  Real E: {val_metrics['real_energy']:.3f} | "
                  f"Fake E: {val_metrics['fake_energy']:.3f}")

            # Save checkpoint
            is_best = val_metrics['auc'] > self.best_auc
            if is_best:
                self.best_auc = val_metrics['auc']
                print(f"  ★ New best AUC: {self.best_auc:.4f}")

            self.save_checkpoint(is_best)

        # Final test
        if self.test_loader:
            test_metrics = self.test()
            print(f"\n{'='*60}")
            print("Final Test Results:")
            print(f"  Acc: {test_metrics['acc']:.4f}")
            print(f"  AUC: {test_metrics['auc']:.4f}")
            print(f"{'='*60}")

    def train_epoch(self) -> Dict[str, float]:
        """Train one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {self.epoch+1}')
        for batch in pbar:
            features = batch['features'].to(self.device)
            mask = batch['mask'].to(self.device)
            labels = batch['label'].to(self.device)

            self.optimizer.zero_grad()

            # Energy prediction
            energy = self.model(features, mask)

            # Split by label
            real_mask = labels == 0
            fake_mask = labels == 1

            if real_mask.sum() > 0 and fake_mask.sum() > 0:
                real_energy = energy[real_mask]
                fake_energy = energy[fake_mask]

                # Contrastive loss: push real down, fake up
                loss = F.relu(self.margin + real_energy.mean() - fake_energy.mean())

                # Regularization
                reg = 0.01 * (real_energy.pow(2).mean() + fake_energy.pow(2).mean())
                total_batch_loss = loss + reg
            else:
                total_batch_loss = 0.01 * energy.pow(2).mean()

            total_batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += total_batch_loss.item()
            num_batches += 1

            pbar.set_postfix({'loss': f'{total_batch_loss.item():.4f}'})

        return {'loss': total_loss / num_batches}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validation."""
        return self._evaluate(self.val_loader)

    @torch.no_grad()
    def test(self) -> Dict[str, float]:
        """Test."""
        return self._evaluate(self.test_loader)

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """Evaluate on a dataset."""
        self.model.eval()

        all_energies = []
        all_labels = []
        real_energies = []
        fake_energies = []
        total_loss = 0
        num_batches = 0

        for batch in loader:
            features = batch['features'].to(self.device)
            mask = batch['mask'].to(self.device)
            labels = batch['label'].to(self.device)

            energy = self.model(features, mask)

            # Collect
            all_energies.extend(energy.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            real_mask = labels == 0
            fake_mask = labels == 1
            if real_mask.sum() > 0:
                real_energies.extend(energy[real_mask].cpu().numpy())
            if fake_mask.sum() > 0:
                fake_energies.extend(energy[fake_mask].cpu().numpy())

            # Loss
            if real_mask.sum() > 0 and fake_mask.sum() > 0:
                loss = F.relu(self.margin + energy[real_mask].mean() - energy[fake_mask].mean())
                total_loss += loss.item()
            num_batches += 1

        # Metrics
        all_energies = np.array(all_energies)
        all_labels = np.array(all_labels)

        # Prediction: high energy = fake
        predictions = (all_energies > 0).astype(int)
        acc = accuracy_score(all_labels, predictions)

        # AUC: energy as score for fake
        try:
            auc = roc_auc_score(all_labels, all_energies)
        except:
            auc = 0.5

        return {
            'loss': total_loss / max(num_batches, 1),
            'acc': acc,
            'auc': auc,
            'real_energy': np.mean(real_energies) if real_energies else 0,
            'fake_energy': np.mean(fake_energies) if fake_energies else 0,
        }

    def save_checkpoint(self, is_best: bool = False):
        """Save checkpoint."""
        state = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_auc': self.best_auc,
            'history': self.history,
        }

        # Latest
        torch.save(state, self.save_dir / 'latest.pt')

        # Best
        if is_best:
            torch.save(state, self.save_dir / 'best.pt')

        # Periodic
        if (self.epoch + 1) % 5 == 0:
            torch.save(state, self.save_dir / f'epoch_{self.epoch+1:03d}.pt')

    def load_checkpoint(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch'] + 1
        self.best_auc = checkpoint.get('best_auc', 0.0)
        self.history = checkpoint.get('history', self.history)
        print(f"Resumed from epoch {self.epoch}, best AUC: {self.best_auc:.4f}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Stage 3 V2 Training')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to landmarks cache directory')
    parser.add_argument('--stage2_ckpt', type=str, required=True,
                        help='Stage 2 checkpoint to load')
    parser.add_argument('--save_dir', type=str, default='checkpoints/stage3_v2')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--margin', type=float, default=1.0)
    parser.add_argument('--hidden_channels', type=int, default=128)
    parser.add_argument('--num_blocks', type=int, default=8)
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    print("="*60)
    print("Stage 3 V2 Training - Real vs Fake Classification")
    print("="*60)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Datasets
    print("\n[1/4] Loading datasets...")
    train_dataset = Stage3DatasetV2(args.data_dir, split='train', balance_classes=True)
    val_dataset = Stage3DatasetV2(args.data_dir, split='val', balance_classes=False)
    test_dataset = Stage3DatasetV2(args.data_dir, split='test', balance_classes=False)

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
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Model
    print("\n[2/4] Creating model...")
    model = MultiHeadLivenessEBM(
        in_channels=5,  # x, y, vx, vy, theta
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
    )

    # Load Stage 2 checkpoint
    print(f"\n[3/4] Loading Stage 2 checkpoint: {args.stage2_ckpt}")
    checkpoint = torch.load(args.stage2_ckpt, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    print("  Loaded Stage 2 weights")

    # Trainer
    print("\n[4/4] Creating trainer...")
    trainer = Stage3TrainerV2(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        save_dir=args.save_dir,
        lr=args.lr,
        margin=args.margin,
        device=str(device),
    )

    # Train
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    trainer.train(epochs=args.epochs, resume=args.resume)


if __name__ == '__main__':
    main()
