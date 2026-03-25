#!/usr/bin/env python3
"""
Stage 2 V2 Training with Curriculum Learning (Original-based)
==============================================================

Original implementation 기반 + hidden_channels=128, num_blocks=8

Features:
1. DeepfakeAwareSampler: 5가지 딥페이크 유형 기반 perturbation
2. CurriculumTrainer: 점진적 난이도 학습 (easy -> medium -> hard)
3. MultiHeadLivenessEBM: 4개 전문화 헤드

Usage:
    python src/train_stage2_v2_curriculum.py --warmup_ckpt checkpoints/warmup_best.pt
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.v2.model import MultiHeadLivenessEBM
from src.v2.sampler_fast import FastDeepfakeSamplerV2
from src.v2.trainer_curriculum import CurriculumTrainer, CurriculumConfig
from src.dataset import get_dataloader


def main():
    parser = argparse.ArgumentParser(description='Stage 2 V2 with Curriculum Learning')

    # Data
    parser.add_argument('--data_dir', type=str,
                        default='/home/work/ai-hub-lipreading/aihub_landmarks_preprocess')
    parser.add_argument('--max_seq_len', type=int, default=90)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=16)

    # Model - 현재 설정 유지
    parser.add_argument('--hidden_channels', type=int, default=128)
    parser.add_argument('--num_blocks', type=int, default=8)
    parser.add_argument('--temporal_kernel', type=int, default=5)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--head_hidden', type=int, default=64)

    # Checkpoint
    parser.add_argument('--warmup_ckpt', type=str, default='checkpoints/warmup_best.pt')
    parser.add_argument('--resume', type=str, default=None)

    # Sampler - DeepfakeAwareSampler 설정
    parser.add_argument('--langevin_steps', type=int, default=10,
                        help='Langevin refinement steps (0=disable)')
    parser.add_argument('--step_size', type=float, default=0.01)
    parser.add_argument('--noise_scale', type=float, default=0.005)

    # Output
    parser.add_argument('--save_dir', type=str, default='checkpoints/v2_curriculum')
    parser.add_argument('--device', type=str, default='cuda')

    args = parser.parse_args()

    print("=" * 60)
    print("Stage 2 V2 Training with Curriculum Learning")
    print("=" * 60)
    print(f"\nModel Config:")
    print(f"  hidden_channels: {args.hidden_channels}")
    print(f"  num_blocks: {args.num_blocks}")
    print(f"  head_hidden: {args.head_hidden}")

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Data loaders
    print("\n[1/4] Loading data...")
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

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")

    # Get edge_index from first batch
    sample_batch = next(iter(train_loader))
    edge_index = sample_batch['edge_index'][0]

    # Model
    print("\n[2/4] Creating model...")
    model = MultiHeadLivenessEBM(
        in_channels=5,
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
        temporal_kernel=args.temporal_kernel,
        dropout=args.dropout,
        head_hidden=args.head_hidden,
    )

    # Set graph structure
    model.set_graph(edge_index)

    # Load warmup checkpoint
    if args.warmup_ckpt and os.path.exists(args.warmup_ckpt):
        print(f"\nLoading warmup checkpoint: {args.warmup_ckpt}")
        loaded = model.load_warmup_checkpoint(args.warmup_ckpt)
        print(f"Loaded {loaded} parameters from warmup")
    else:
        print("Warning: No warmup checkpoint provided")

    # Print model info
    param_counts = model.get_trainable_params()
    print(f"\nModel parameters:")
    for name, count in param_counts.items():
        print(f"  {name}: {count:,}")

    # Sampler - FastDeepfakeSamplerV2 (Vectorized, 10-50x faster)
    print("\n[3/4] Creating FastDeepfakeSamplerV2...")
    sampler = FastDeepfakeSamplerV2(
        model=model,
        perturbation_mode='random',
    )

    print(f"  Perturbation types: {list(sampler.PERTURBATION_CONFIGS.keys())}")

    # Trainer - CurriculumTrainer
    print("\n[4/4] Creating CurriculumTrainer...")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    trainer = CurriculumTrainer(
        model=model,
        sampler=sampler,
        train_loader=train_loader,
        val_loader=val_loader,
        device=str(device),
        save_dir=str(save_dir),
    )

    # Print curriculum stages
    print("\nCurriculum Stages:")
    for stage_id, config in CurriculumConfig.STAGES.items():
        print(f"  Stage {stage_id}: {config['name']}")
        print(f"    Types: {config['types']}")
        print(f"    Epochs: {config['epochs']}")
        print(f"    LR: {config['lr']}")

    # Train
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

    trainer.train(
        total_epochs=None,  # Use curriculum config (10+15+20=45)
        resume_checkpoint=args.resume,
    )

    print("\nTraining complete!")
    print(f"Checkpoints saved to: {save_dir}")


if __name__ == '__main__':
    main()
