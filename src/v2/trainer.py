"""
Curriculum Learning Trainer
============================

점진적 난이도 증가 학습 전략.

Stage 1: 쉬운 negative (audio_driven, fsgan5 스타일)
Stage 2: 중간 negative (dfl3, fo4 스타일)
Stage 3: 어려운 negative (dffs2 스타일 + mixed)

각 stage에서 이전 stage의 유형도 일부 포함하여 catastrophic forgetting 방지.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import time
from tqdm import tqdm

from .sampler_deepfake import DeepfakeAwareSampler
from .model import MultiHeadLivenessEBM


class CurriculumConfig:
    """Curriculum 학습 설정"""

    # Stage별 난이도 설정
    STAGES = {
        1: {
            'name': 'easy',
            'types': ['audio_driven', 'fsgan5'],
            'type_probs': [0.5, 0.5],
            'epochs': 10,
            'lr': 1e-4,
            'description': '쉬운 유형 (높은 고주파, 높은 jitter)',
        },
        2: {
            'name': 'medium',
            'types': ['audio_driven', 'fsgan5', 'dfl3', 'fo4'],
            'type_probs': [0.2, 0.2, 0.3, 0.3],
            'epochs': 15,
            'lr': 5e-5,
            'description': '중간 유형 (입 움직임 억제)',
        },
        3: {
            'name': 'hard',
            'types': ['audio_driven', 'fsgan5', 'dfl3', 'fo4', 'dffs2', 'mixed'],
            'type_probs': [0.1, 0.1, 0.15, 0.15, 0.25, 0.25],
            'epochs': 20,
            'lr': 2e-5,
            'description': '어려운 유형 (dffs2 + 혼합)',
        },
    }

    # 전체 설정
    WARMUP_EPOCHS = 5  # Head만 학습 (backbone 고정)
    HEAD_WEIGHT_SCHEDULE = {
        # epoch: weights
        0: {'general': 1.0, 'temporal': 0.5, 'spatial': 0.5, 'frequency': 0.5},
        10: {'general': 1.0, 'temporal': 1.0, 'spatial': 1.0, 'frequency': 1.0},
        20: {'general': 0.8, 'temporal': 1.2, 'spatial': 1.2, 'frequency': 1.2},
    }


class CurriculumTrainer:
    """
    Curriculum Learning Trainer.

    점진적으로 어려운 negative를 학습.
    """

    def __init__(
        self,
        model: MultiHeadLivenessEBM,
        sampler: DeepfakeAwareSampler,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader] = None,
        device: str = 'cuda',
        save_dir: str = './checkpoints',
        config: Optional[CurriculumConfig] = None,
    ):
        self.model = model
        self.sampler = sampler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or CurriculumConfig()

        # 학습 상태
        self.current_stage = 1
        self.global_epoch = 0
        self.best_val_loss = float('inf')

        # 로깅
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'stage': [],
            'head_energies': [],
        }

    def get_model(self) -> MultiHeadLivenessEBM:
        """DataParallel wrapper 고려하여 실제 모델 반환"""
        if hasattr(self.model, 'module'):
            return self.model.module
        return self.model

    def get_current_types(self) -> Tuple[List[str], List[float]]:
        """현재 stage의 학습 유형 반환"""
        stage_config = self.config.STAGES[self.current_stage]
        return stage_config['types'], stage_config['type_probs']

    def get_head_weights(self) -> Dict[str, float]:
        """현재 epoch에 맞는 head weights 반환"""
        schedule = self.config.HEAD_WEIGHT_SCHEDULE
        epochs = sorted(schedule.keys())

        # 현재 epoch 이하의 가장 큰 epoch 찾기
        current_weights = schedule[epochs[0]]
        for e in epochs:
            if e <= self.global_epoch:
                current_weights = schedule[e]

        return current_weights

    def sample_negative_type(self) -> str:
        """현재 stage의 확률에 따라 negative 유형 샘플링"""
        types, probs = self.get_current_types()
        return np.random.choice(types, p=probs)

    def train_epoch(self, optimizer: torch.optim.Optimizer) -> Dict[str, float]:
        """한 epoch 학습"""
        self.model.train()

        total_loss = 0
        total_pos_energy = 0
        total_neg_energy = 0
        head_energies = {k: 0 for k in ['general', 'temporal', 'spatial', 'frequency']}
        num_batches = 0

        # Head weights 업데이트
        head_weights = self.get_head_weights()
        self.get_model().head_weights = head_weights

        pbar = tqdm(self.train_loader, desc=f'Stage {self.current_stage} Epoch {self.global_epoch}')

        for batch in pbar:
            # 데이터 로드
            landmarks = batch['landmarks'].to(self.device)  # (B, T, N, 2)
            features = batch['features'].to(self.device)    # (B, T, N, C)
            mask = batch.get('mask', torch.ones(landmarks.shape[:2])).to(self.device)

            B = landmarks.shape[0]

            # Negative 유형 선택 및 생성
            neg_type = self.sample_negative_type()
            self.sampler.set_target_type(neg_type)
            self.sampler.perturbation_mode = 'type_specific'

            neg_landmarks, neg_features = self.sampler.sample(
                landmarks, features, mask
            )

            # Forward pass
            pos_energies = self.model(features, mask, return_heads=True)
            neg_energies = self.model(neg_features, mask, return_heads=True)

            pos_energy = pos_energies['total']
            neg_energy = neg_energies['total']

            # Contrastive Loss
            # Real은 낮은 에너지, Fake는 높은 에너지
            margin = 1.0
            loss = F.relu(margin + pos_energy - neg_energy).mean()

            # Regularization (에너지 크기 제한)
            reg_loss = 0.01 * (pos_energy.pow(2).mean() + neg_energy.pow(2).mean())
            total_batch_loss = loss + reg_loss

            # Backward
            optimizer.zero_grad()
            total_batch_loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            optimizer.step()

            # 통계 업데이트
            total_loss += total_batch_loss.item()
            total_pos_energy += pos_energy.mean().item()
            total_neg_energy += neg_energy.mean().item()

            for key in head_energies:
                head_energies[key] += pos_energies[key].mean().item()

            num_batches += 1

            # Progress bar 업데이트
            pbar.set_postfix({
                'loss': f'{total_batch_loss.item():.4f}',
                'pos_E': f'{pos_energy.mean().item():.2f}',
                'neg_E': f'{neg_energy.mean().item():.2f}',
                'type': neg_type,
            })

        # 평균 계산
        metrics = {
            'loss': total_loss / num_batches,
            'pos_energy': total_pos_energy / num_batches,
            'neg_energy': total_neg_energy / num_batches,
            'margin': (total_neg_energy - total_pos_energy) / num_batches,
        }

        for key in head_energies:
            metrics[f'head_{key}'] = head_energies[key] / num_batches

        return metrics

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validation"""
        if self.val_loader is None:
            return {}

        self.model.eval()

        total_loss = 0
        total_pos_energy = 0
        total_neg_energy = 0
        num_batches = 0

        for batch in self.val_loader:
            landmarks = batch['landmarks'].to(self.device)
            features = batch['features'].to(self.device)
            mask = batch.get('mask', torch.ones(landmarks.shape[:2])).to(self.device)

            # Mixed type negative for validation
            self.sampler.set_target_type('mixed')
            neg_landmarks, neg_features = self.sampler.sample(landmarks, features, mask)

            pos_energy = self.model(features, mask)
            neg_energy = self.model(neg_features, mask)

            margin = 1.0
            loss = F.relu(margin + pos_energy - neg_energy).mean()

            total_loss += loss.item()
            total_pos_energy += pos_energy.mean().item()
            total_neg_energy += neg_energy.mean().item()
            num_batches += 1

        return {
            'val_loss': total_loss / num_batches,
            'val_pos_energy': total_pos_energy / num_batches,
            'val_neg_energy': total_neg_energy / num_batches,
        }

    def should_advance_stage(self, stage_epoch: int) -> bool:
        """다음 stage로 진행할지 결정"""
        stage_config = self.config.STAGES[self.current_stage]
        return stage_epoch >= stage_config['epochs']

    def advance_stage(self):
        """다음 stage로 진행"""
        if self.current_stage < len(self.config.STAGES):
            self.current_stage += 1
            print(f"\n{'='*60}")
            print(f"Advancing to Stage {self.current_stage}")
            print(f"Description: {self.config.STAGES[self.current_stage]['description']}")
            print(f"Types: {self.config.STAGES[self.current_stage]['types']}")
            print(f"{'='*60}\n")
            return True
        return False

    def train(
        self,
        total_epochs: Optional[int] = None,
        resume_checkpoint: Optional[str] = None,
    ):
        """
        전체 학습 실행.

        Args:
            total_epochs: 총 epoch 수 (None이면 curriculum 설정 따름)
            resume_checkpoint: 재개할 checkpoint 경로
        """
        # Resume if needed
        if resume_checkpoint:
            self.load_checkpoint(resume_checkpoint)

        # Total epochs 계산
        if total_epochs is None:
            total_epochs = sum(s['epochs'] for s in self.config.STAGES.values())

        print(f"\n{'='*60}")
        print("Curriculum Learning Start")
        print(f"Total epochs: {total_epochs}")
        print(f"Device: {self.device}")
        print(f"Save dir: {self.save_dir}")
        print(f"{'='*60}\n")

        # Move model to device
        self.model.to(self.device)

        # Stage epoch counter
        stage_epoch = 0

        # Initial warmup phase (heads만 학습)
        if self.global_epoch < self.config.WARMUP_EPOCHS:
            print(f"Warmup phase: Training only heads for {self.config.WARMUP_EPOCHS} epochs")
            self.get_model().freeze_backbone(True)

        for epoch in range(self.global_epoch, total_epochs):
            self.global_epoch = epoch

            # Warmup 종료 체크
            if epoch == self.config.WARMUP_EPOCHS:
                print("\nWarmup complete. Unfreezing backbone.")
                self.get_model().freeze_backbone(False)

            # Stage 진행 체크
            if self.should_advance_stage(stage_epoch):
                if not self.advance_stage():
                    print("Training complete! All stages finished.")
                    break
                stage_epoch = 0

            # Learning rate 설정
            lr = self.config.STAGES[self.current_stage]['lr']
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=lr,
                weight_decay=1e-5,
            )

            # Train epoch
            train_metrics = self.train_epoch(optimizer)

            # Validate
            val_metrics = self.validate()

            # Logging
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['stage'].append(self.current_stage)
            if val_metrics:
                self.history['val_loss'].append(val_metrics['val_loss'])

            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{total_epochs} (Stage {self.current_stage}, Stage Epoch {stage_epoch+1})")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Pos Energy: {train_metrics['pos_energy']:.4f}")
            print(f"  Neg Energy: {train_metrics['neg_energy']:.4f}")
            print(f"  Margin: {train_metrics['margin']:.4f}")

            if val_metrics:
                print(f"  Val Loss: {val_metrics['val_loss']:.4f}")

            # Head별 에너지
            print("  Head Energies:")
            for key in ['general', 'temporal', 'spatial', 'frequency']:
                print(f"    {key}: {train_metrics[f'head_{key}']:.4f}")

            # Checkpoint 저장
            is_best = val_metrics.get('val_loss', float('inf')) < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics.get('val_loss', self.best_val_loss)

            self.save_checkpoint(epoch, is_best)

            stage_epoch += 1

        print("\nTraining complete!")
        self.save_checkpoint(self.global_epoch, is_best=False, filename='final.pt')

    def save_checkpoint(self, epoch: int, is_best: bool = False, filename: Optional[str] = None):
        """Checkpoint 저장"""
        checkpoint = {
            'epoch': epoch,
            'global_epoch': self.global_epoch,
            'current_stage': self.current_stage,
            'model_state_dict': self.get_model().state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history,
            'head_weights': self.get_model().head_weights,
        }

        # Regular checkpoint
        if filename:
            path = self.save_dir / filename
        else:
            path = self.save_dir / f'checkpoint_epoch{epoch:03d}_stage{self.current_stage}.pt'

        torch.save(checkpoint, path)

        # Best checkpoint
        if is_best:
            best_path = self.save_dir / 'best.pt'
            torch.save(checkpoint, best_path)
            print(f"  Saved best checkpoint: {best_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Checkpoint 로드"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.get_model().load_state_dict(checkpoint['model_state_dict'], strict=False)
        self.global_epoch = checkpoint.get('global_epoch', checkpoint.get('epoch', 0))
        self.current_stage = checkpoint.get('current_stage', 1)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.history = checkpoint.get('history', self.history)
        if 'head_weights' in checkpoint:
            self.get_model().head_weights = checkpoint['head_weights']

        print(f"Loaded checkpoint from {checkpoint_path}")
        print(f"  Epoch: {self.global_epoch}, Stage: {self.current_stage}")


class SimpleTrainer:
    """
    간단한 Trainer (Curriculum 없이 단일 stage).

    기존 trainer와 유사한 인터페이스.
    """

    def __init__(
        self,
        model: MultiHeadLivenessEBM,
        sampler: DeepfakeAwareSampler,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader] = None,
        lr: float = 1e-4,
        device: str = 'cuda',
        save_dir: str = './checkpoints',
    ):
        self.model = model.to(device)
        self.sampler = sampler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        self.best_val_loss = float('inf')

    def get_model(self) -> MultiHeadLivenessEBM:
        """DataParallel wrapper 고려하여 실제 모델 반환"""
        if hasattr(self.model, 'module'):
            return self.model.module
        return self.model

    def train_epoch(self) -> Dict[str, float]:
        """한 epoch 학습"""
        self.model.train()

        total_loss = 0
        num_batches = 0

        for batch in tqdm(self.train_loader, desc='Training'):
            landmarks = batch['landmarks'].to(self.device)
            features = batch['features'].to(self.device)
            mask = batch.get('mask', torch.ones(landmarks.shape[:2])).to(self.device)

            # Random type negative
            self.sampler.perturbation_mode = 'random'
            neg_landmarks, neg_features = self.sampler.sample(landmarks, features, mask)

            pos_energy = self.model(features, mask)
            neg_energy = self.model(neg_features, mask)

            margin = 1.0
            loss = F.relu(margin + pos_energy - neg_energy).mean()
            reg = 0.01 * (pos_energy.pow(2).mean() + neg_energy.pow(2).mean())
            total_batch_loss = loss + reg

            self.optimizer.zero_grad()
            total_batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += total_batch_loss.item()
            num_batches += 1

        return {'loss': total_loss / num_batches}

    def train(self, epochs: int):
        """학습 실행"""
        for epoch in range(epochs):
            metrics = self.train_epoch()
            print(f"Epoch {epoch+1}/{epochs} - Loss: {metrics['loss']:.4f}")

            torch.save(
                self.get_model().state_dict(),
                self.save_dir / f'checkpoint_{epoch:03d}.pt'
            )
