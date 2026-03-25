"""
V2: Improved Liveness Detection with Deepfake-Aware Training
============================================================

Stage 3 분석 결과를 반영한 개선된 학습 시스템.

주요 특성 (Fake vs Real):
- Autocorrelation: 74% (시간 연속성 부족)
- Mouth Opening STD: 81% (제한된 표현)
- Jitter: 126% (불안정한 떨림)
- High Freq Ratio: 152% (GAN 아티팩트)
- Edge Dist Var: 116% (구조 불안정)

Directory Structure:
    src/v2/
    ├── __init__.py
    ├── sampler.py          # Deepfake-Aware Langevin Sampler
    │                       # - 5가지 perturbation 전략
    │                       # - 딥페이크 유형별 특화 생성
    ├── model.py            # Multi-Head Discriminator
    │                       # - STGCNEncoder (warmup 호환)
    │                       # - TemporalHead (시간적 패턴)
    │                       # - SpatialHead (공간적 패턴)
    │                       # - FrequencyHead (주파수 도메인)
    └── trainer.py          # Curriculum Learning Trainer
                            # - 점진적 난이도 증가
                            # - Stage별 딥페이크 유형 관리

Usage:
    from src.v2 import (
        DeepfakeAwareSampler,
        MultiHeadLivenessEBM,
        CurriculumTrainer,
        SimpleTrainer,
    )

    # 모델 생성 및 warmup 로드
    model = MultiHeadLivenessEBM()
    model.load_warmup_checkpoint('checkpoints/warmup.pt')

    # Deepfake-aware sampler
    sampler = DeepfakeAwareSampler(model, perturbation_mode='random')

    # Curriculum 학습
    trainer = CurriculumTrainer(model, sampler, train_loader)
    trainer.train()
"""

from .sampler_deepfake import DeepfakeAwareSampler
from .model import MultiHeadLivenessEBM, TemporalHead, SpatialHead, FrequencyHead
from .trainer_curriculum import CurriculumTrainer, CurriculumConfig
from .trainer import SimpleTrainer

__all__ = [
    'DeepfakeAwareSampler',
    'MultiHeadLivenessEBM',
    'TemporalHead',
    'SpatialHead',
    'FrequencyHead',
    'CurriculumTrainer',
    'SimpleTrainer',
    'CurriculumConfig',
]
