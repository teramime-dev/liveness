"""
Fast Deepfake-Aware Sampler (Vectorized)
=========================================

배치 전체를 한번에 처리하는 최적화된 버전.
기존 sampler 대비 10-50배 빠름.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple
import random


class FastDeepfakeSampler:
    """
    Vectorized Deepfake Sampler - 배치 단위 처리로 속도 향상.

    주요 최적화:
    1. 배치 전체를 한번에 처리 (for loop 제거)
    2. FFT 대신 간단한 노이즈 기반 고주파 시뮬레이션
    3. Vectorized perturbation 함수들
    """

    # 딥페이크 유형별 perturbation 강도 (단순화)
    PERTURBATION_CONFIGS = {
        'audio_driven': {'noise': 0.02, 'jitter': 0.015, 'smooth': 0.0},
        'fsgan5': {'noise': 0.025, 'jitter': 0.01, 'smooth': 0.0},
        'dfl3': {'noise': 0.01, 'jitter': 0.005, 'smooth': 0.2},
        'fo4': {'noise': 0.008, 'jitter': 0.005, 'smooth': 0.3},
        'dffs2': {'noise': 0.005, 'jitter': 0.003, 'smooth': 0.4},
        'mixed': {'noise': 0.015, 'jitter': 0.01, 'smooth': 0.1},
    }

    def __init__(
        self,
        model: nn.Module = None,  # 호환성 유지 (사용 안함)
        perturbation_mode: str = 'random',
        base_noise: float = 0.015,
        jitter_scale: float = 0.01,
        smooth_factor: float = 0.1,
    ):
        self.model = model
        self.perturbation_mode = perturbation_mode
        self.base_noise = base_noise
        self.jitter_scale = jitter_scale
        self.smooth_factor = smooth_factor
        self.target_type = 'mixed'

    def set_target_type(self, target_type: str):
        """특정 딥페이크 유형으로 타겟 변경"""
        if target_type in self.PERTURBATION_CONFIGS:
            self.target_type = target_type
        else:
            self.target_type = 'mixed'

    def sample(
        self,
        init_landmarks: torch.Tensor,
        init_features: torch.Tensor,
        mask: torch.Tensor,
        return_trajectory: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Negative 샘플 생성 (Vectorized).

        Args:
            init_landmarks: (B, T, N, 2)
            init_features: (B, T, N, C)
            mask: (B, T)

        Returns:
            neg_landmarks, neg_features
        """
        B, T, N, _ = init_landmarks.shape
        device = init_landmarks.device
        dtype = init_landmarks.dtype

        # Config 선택
        if self.perturbation_mode == 'random':
            # 배치 전체에 같은 config 적용 (단순화)
            config_name = random.choice(list(self.PERTURBATION_CONFIGS.keys()))
        else:
            config_name = self.target_type

        config = self.PERTURBATION_CONFIGS[config_name]

        # Perturbation 적용 (vectorized)
        perturbed = init_landmarks.clone()

        # 1. Independent noise (autocorrelation 감소 효과)
        if config['noise'] > 0:
            noise_scale = init_landmarks.std() * config['noise']
            noise = torch.randn_like(perturbed) * noise_scale
            perturbed = perturbed + noise

        # 2. Jitter (프레임간 독립 변동)
        if config['jitter'] > 0:
            # 프레임별 랜덤 offset
            jitter = torch.randn(B, T, 1, 2, device=device, dtype=dtype) * config['jitter']
            perturbed = perturbed + jitter

        # 3. Temporal smoothing
        if config['smooth'] > 0:
            # Simple moving average (kernel size 3)
            kernel = torch.tensor([0.25, 0.5, 0.25], device=device, dtype=dtype)
            # (B, T, N, 2) -> (B*N*2, 1, T) for conv1d
            perturbed_flat = perturbed.permute(0, 2, 3, 1).reshape(-1, 1, T)
            smoothed = F.conv1d(
                F.pad(perturbed_flat, (1, 1), mode='reflect'),
                kernel.view(1, 1, 3)
            )
            smoothed = smoothed.reshape(B, N, 2, T).permute(0, 3, 1, 2)
            perturbed = (1 - config['smooth']) * perturbed + config['smooth'] * smoothed

        # Features 재계산 (vectorized)
        neg_features = self._compute_features_fast(perturbed, init_features)

        if return_trajectory:
            return perturbed, neg_features, [perturbed]
        return perturbed, neg_features

    def _compute_features_fast(
        self,
        landmarks: torch.Tensor,
        ref_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Features 재계산 (Vectorized).

        Features: [x, y, vx, vy, theta_mean]
        """
        B, T, N, _ = landmarks.shape

        # XY 좌표
        xy = landmarks  # (B, T, N, 2)

        # 속도 계산 (vectorized)
        velocity = torch.zeros_like(xy)
        velocity[:, 1:] = xy[:, 1:] - xy[:, :-1]

        # theta_mean은 reference에서 유지
        theta_mean = ref_features[:, :, :, 4:].detach()

        features = torch.cat([
            xy,           # (B, T, N, 2)
            velocity,     # (B, T, N, 2)
            theta_mean,   # (B, T, N, 1)
        ], dim=-1)

        return features


class FastDeepfakeSamplerV2(FastDeepfakeSampler):
    """
    더 다양한 perturbation을 지원하는 확장 버전.

    추가 기능:
    - 입 움직임 범위 조절
    - 고주파 노이즈 (FFT 없이 시뮬레이션)
    """

    # 입술 인덱스 (57개 랜드마크 중)
    LIP_INDICES = list(range(40))

    def sample(
        self,
        init_landmarks: torch.Tensor,
        init_features: torch.Tensor,
        mask: torch.Tensor,
        return_trajectory: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Negative 샘플 생성 with extended perturbations."""
        B, T, N, C = init_landmarks.shape
        device = init_landmarks.device
        dtype = init_landmarks.dtype

        # Config 선택
        if self.perturbation_mode == 'random':
            config_name = random.choice(list(self.PERTURBATION_CONFIGS.keys()))
        else:
            config_name = self.target_type
        config = self.PERTURBATION_CONFIGS[config_name]

        perturbed = init_landmarks.clone()

        # 1. Base noise
        if config['noise'] > 0:
            noise_scale = init_landmarks.std() * config['noise']
            perturbed = perturbed + torch.randn_like(perturbed) * noise_scale

        # 2. Temporal jitter
        if config['jitter'] > 0:
            jitter = torch.randn(B, T, 1, C, device=device, dtype=dtype) * config['jitter']
            perturbed = perturbed + jitter

        # 3. High-frequency noise simulation (FFT 없이)
        # 교대 부호 패턴으로 고주파 효과 시뮬레이션
        if config['noise'] > 0.01:
            hf_pattern = torch.ones(T, device=device, dtype=dtype)
            hf_pattern[1::2] = -1  # 홀수 프레임은 -1
            hf_noise = torch.randn(B, N, C, device=device, dtype=dtype) * config['noise'] * 0.5
            hf_contribution = hf_pattern.view(1, T, 1, 1) * hf_noise.view(B, 1, N, C)
            perturbed = perturbed + hf_contribution

        # 4. Mouth range reduction (dfl3, fo4)
        if config_name in ['dfl3', 'fo4']:
            # 입술 랜드마크의 움직임 범위 축소
            lip_landmarks = perturbed[:, :, :40, :]  # 입술 40개
            lip_mean = lip_landmarks.mean(dim=1, keepdim=True)
            lip_centered = lip_landmarks - lip_mean
            # 범위를 70%로 축소
            perturbed[:, :, :40, :] = lip_mean + lip_centered * 0.7

        # 5. Temporal smoothing
        if config['smooth'] > 0:
            kernel = torch.tensor([0.25, 0.5, 0.25], device=device, dtype=dtype)
            perturbed_flat = perturbed.permute(0, 2, 3, 1).reshape(-1, 1, T)
            smoothed = F.conv1d(
                F.pad(perturbed_flat, (1, 1), mode='reflect'),
                kernel.view(1, 1, 3)
            )
            smoothed = smoothed.reshape(B, N, C, T).permute(0, 3, 1, 2)
            perturbed = (1 - config['smooth']) * perturbed + config['smooth'] * smoothed

        # Features 재계산
        neg_features = self._compute_features_fast(perturbed, init_features)

        if return_trajectory:
            return perturbed, neg_features, [perturbed]
        return perturbed, neg_features
