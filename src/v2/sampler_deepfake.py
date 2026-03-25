"""
Deepfake-Aware Langevin Sampler
===============================

Real 데이터를 Fake처럼 변형하여 Negative 샘플 생성.
분석에서 발견된 Fake 특성을 반영한 5가지 perturbation 전략:

1. Autocorrelation 감소: 시간적 연속성 깨뜨리기
2. Mouth Opening 범위 축소: 입 움직임 다양성 감소
3. Jitter 증가: 불안정한 떨림 추가
4. 고주파 노이즈 추가: GAN 아티팩트 시뮬레이션
5. 과도한 Smoothing: 일부 딥페이크의 과평균화 특성
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict, Tuple, List
import random


# 랜드마크 인덱스 (57개 중)
LIP_40_INDICES = list(range(40))  # 입술: 0-39
CHIN_17_INDICES = list(range(40, 57))  # 턱: 40-56

# 주요 랜드마크 (입 열림 측정용)
IDX_UPPER_LIP = 1   # 상순 중앙 (MediaPipe 13)
IDX_LOWER_LIP = 2   # 하순 중앙 (MediaPipe 14)
IDX_LEFT_CORNER = 7   # 왼쪽 입꼬리 (MediaPipe 61)
IDX_RIGHT_CORNER = 25  # 오른쪽 입꼬리 (MediaPipe 291)


class DeepfakeAwareSampler:
    """
    Deepfake 특성을 반영한 Langevin Sampler.

    Real 데이터에 Fake 특성을 주입하여 Negative 샘플 생성.
    """

    # 딥페이크 유형별 perturbation 전략
    TYPE_STRATEGIES = {
        'audio_driven': {
            'autocorr': 0.5,      # 강한 연속성 깨뜨리기
            'jitter': 0.7,        # 강한 떨림
            'highfreq': 0.4,      # 고주파 노이즈
        },
        'fsgan5': {
            'highfreq': 0.5,      # 가장 강한 고주파
            'jitter': 0.4,        # 중간 떨림
            'autocorr': 0.3,      # 연속성 감소
        },
        'dfl3': {
            'mouth': 0.3,         # 입 움직임 억제
            'autocorr': 0.3,      # 연속성 감소
            'smooth': 0.2,        # 약한 smoothing
        },
        'fo4': {
            'mouth': 0.4,         # 강한 입 움직임 억제
            'smooth': 0.3,        # smoothing
        },
        'dffs2': {
            'smooth': 0.3,        # 주로 smoothing만
            'highfreq': -0.2,     # 고주파 감소 (음수 = 제거)
        },
        'mixed': {
            'autocorr': 0.3,
            'mouth': 0.2,
            'jitter': 0.3,
            'highfreq': 0.2,
        },
    }

    def __init__(
        self,
        model: nn.Module,
        prior: Optional[nn.Module] = None,
        step_size: float = 0.01,
        noise_scale: float = 0.005,
        num_steps: int = 20,
        prior_weight: float = 1.0,
        clip_grad: float = 0.1,
        perturbation_mode: str = 'random',  # 'random', 'type_specific', 'mixed'
        target_type: Optional[str] = None,  # 특정 유형 타겟팅
    ):
        """
        Args:
            model: EBM 모델
            prior: Local prior (기존 호환성 유지)
            step_size: Langevin step size
            noise_scale: 노이즈 스케일
            num_steps: Langevin 스텝 수
            prior_weight: Prior 가중치
            clip_grad: Gradient clipping
            perturbation_mode: perturbation 모드
            target_type: 특정 딥페이크 유형 타겟팅
        """
        self.model = model
        self.prior = prior
        self.step_size = step_size
        self.noise_scale = noise_scale
        self.num_steps = num_steps
        self.prior_weight = prior_weight
        self.clip_grad = clip_grad
        self.perturbation_mode = perturbation_mode
        self.target_type = target_type

        # 사용 가능한 perturbation 함수들
        self.perturbation_funcs = {
            'autocorr': self._reduce_autocorrelation,
            'mouth': self._reduce_mouth_range,
            'jitter': self._add_jitter,
            'highfreq': self._add_highfreq_noise,
            'smooth': self._apply_smoothing,
        }

    def sample(
        self,
        init_landmarks: torch.Tensor,
        init_features: torch.Tensor,
        mask: torch.Tensor,
        return_trajectory: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Negative 샘플 생성.

        Args:
            init_landmarks: 초기 랜드마크 (B, T, N, 2)
            init_features: 초기 feature (B, T, N, C)
            mask: Valid frame mask (B, T)
            return_trajectory: trajectory 반환 여부

        Returns:
            neg_landmarks: Negative 랜드마크 (B, T, N, 2)
            neg_features: Negative features (B, T, N, C)
        """
        B, T, N, _ = init_landmarks.shape

        # 1. Deepfake-aware perturbation 적용
        perturbed_landmarks = self._apply_deepfake_perturbation(init_landmarks)

        # 2. Langevin dynamics로 추가 refinement (선택적)
        if self.num_steps > 0 and self.model is not None:
            perturbed_landmarks = self._langevin_refinement(
                perturbed_landmarks, init_features, mask
            )

        # 3. Features 재계산
        neg_features = self._landmarks_to_features(perturbed_landmarks, init_features)

        if return_trajectory:
            return perturbed_landmarks, neg_features, [perturbed_landmarks]
        return perturbed_landmarks, neg_features

    def _apply_deepfake_perturbation(self, landmarks: torch.Tensor) -> torch.Tensor:
        """
        Deepfake 특성 기반 perturbation 적용.

        Args:
            landmarks: (B, T, N, 2)

        Returns:
            perturbed: (B, T, N, 2)
        """
        B, T, N, C = landmarks.shape
        perturbed = landmarks.clone()

        for b in range(B):
            # perturbation 전략 선택
            if self.perturbation_mode == 'type_specific' and self.target_type:
                strategy = self.TYPE_STRATEGIES.get(self.target_type, self.TYPE_STRATEGIES['mixed'])
            elif self.perturbation_mode == 'random':
                # 랜덤하게 유형 선택
                type_name = random.choice(list(self.TYPE_STRATEGIES.keys()))
                strategy = self.TYPE_STRATEGIES[type_name]
            else:  # 'mixed'
                strategy = self.TYPE_STRATEGIES['mixed']

            # 각 perturbation 적용
            sample = perturbed[b]  # (T, N, 2)
            for ptype, strength in strategy.items():
                if ptype in self.perturbation_funcs and abs(strength) > 0:
                    sample = self.perturbation_funcs[ptype](sample, abs(strength))

            perturbed[b] = sample

        return perturbed

    def _reduce_autocorrelation(self, lm: torch.Tensor, strength: float = 0.3) -> torch.Tensor:
        """
        Autocorrelation 감소: 프레임별 독립 노이즈로 시간적 연속성 깨뜨리기.

        Fake = 74% of Real (분석 결과)

        Args:
            lm: (T, N, 2)
            strength: perturbation 강도
        """
        T, N, C = lm.shape
        device = lm.device

        # 프레임별 독립적인 노이즈 (시간 상관관계 없음)
        # 노이즈 크기는 랜드마크 변동의 표준편차에 비례
        noise_scale = lm.std() * strength
        noise = torch.randn(T, N, C, device=device) * noise_scale

        return lm + noise

    def _reduce_mouth_range(self, lm: torch.Tensor, strength: float = 0.3) -> torch.Tensor:
        """
        Mouth Opening 범위 축소: 입 벌림을 평균값으로 당기기.

        Fake = 81% of Real (분석 결과)
        fo4 = 62%, dfl3 = 74%

        Args:
            lm: (T, N, 2)
            strength: perturbation 강도
        """
        T, N, C = lm.shape

        # 입술 랜드마크의 시간 평균
        lip_mean = lm[:, LIP_40_INDICES, :].mean(dim=0, keepdim=True)  # (1, 40, 2)

        # 평균 방향으로 당기기 (입술만)
        lm_new = lm.clone()
        lm_new[:, LIP_40_INDICES, :] = (
            (1 - strength) * lm[:, LIP_40_INDICES, :] +
            strength * lip_mean.expand(T, -1, -1)
        )

        return lm_new

    def _add_jitter(self, lm: torch.Tensor, strength: float = 0.5) -> torch.Tensor:
        """
        Jitter 증가: 가속도(2차 미분)에 노이즈 추가.

        Fake = 126% of Real (분석 결과)
        audio_driven = 180%

        Args:
            lm: (T, N, 2)
            strength: perturbation 강도
        """
        T, N, C = lm.shape
        device = lm.device

        if T < 3:
            return lm

        # 속도 계산 (1차 미분)
        velocity = lm[1:] - lm[:-1]  # (T-1, N, 2)

        # 가속도 계산 (2차 미분)
        accel = velocity[1:] - velocity[:-1]  # (T-2, N, 2)

        # 가속도에 노이즈 추가
        accel_std = accel.std() + 1e-6
        accel_noise = torch.randn_like(accel) * strength * accel_std
        accel_new = accel + accel_noise

        # 역적분으로 랜드마크 복원
        velocity_new = torch.zeros_like(velocity)
        velocity_new[0] = velocity[0]
        for t in range(1, T-1):
            velocity_new[t] = velocity_new[t-1] + accel_new[t-1]

        lm_new = torch.zeros_like(lm)
        lm_new[0] = lm[0]
        for t in range(1, T):
            lm_new[t] = lm_new[t-1] + velocity_new[t-1]

        return lm_new

    def _add_highfreq_noise(self, lm: torch.Tensor, strength: float = 0.2) -> torch.Tensor:
        """
        고주파 노이즈 추가: GAN 아티팩트 시뮬레이션.

        Fake = 152% of Real (분석 결과)
        audio_driven = 221%, fsgan5 = 225%

        Args:
            lm: (T, N, 2)
            strength: perturbation 강도 (음수면 고주파 제거)
        """
        T, N, C = lm.shape
        device = lm.device
        orig_dtype = lm.dtype

        # FFT는 float32 필요 (FP16/BF16 미지원)
        lm_f32 = lm.float()
        lm_new = lm_f32.clone()
        freq_threshold = 0.3  # 상위 30%를 고주파로 간주

        for n in range(N):
            for c in range(C):
                signal = lm_f32[:, n, c]

                # FFT
                fft = torch.fft.fft(signal)
                freqs = torch.fft.fftfreq(T, device=device)

                # 고주파 마스크
                high_freq_mask = torch.abs(freqs) > freq_threshold

                if strength > 0:
                    # 고주파 노이즈 추가
                    noise = torch.randn_like(fft) * strength * fft.abs().mean()
                    fft[high_freq_mask] = fft[high_freq_mask] + noise[high_freq_mask]
                else:
                    # 고주파 감소 (dffs2 스타일)
                    fft[high_freq_mask] = fft[high_freq_mask] * (1 + strength)

                # IFFT
                lm_new[:, n, c] = torch.fft.ifft(fft).real

        return lm_new.to(orig_dtype)

    def _apply_smoothing(self, lm: torch.Tensor, strength: float = 0.3) -> torch.Tensor:
        """
        과도한 Temporal Smoothing: 자연스러운 미세 떨림 제거.

        일부 딥페이크(dffs2)의 특성

        Args:
            lm: (T, N, 2)
            strength: smoothing 강도 (0~1)
        """
        T, N, C = lm.shape
        device = lm.device

        # kernel size 결정 (strength에 비례)
        kernel_size = max(3, int(5 + strength * 10))
        if kernel_size % 2 == 0:
            kernel_size += 1

        # Moving average kernel
        kernel = torch.ones(kernel_size, device=device) / kernel_size

        lm_smooth = lm.clone()

        for n in range(N):
            for c in range(C):
                signal = lm[:, n, c]

                # Padding
                pad_size = kernel_size // 2
                padded = F.pad(
                    signal.unsqueeze(0).unsqueeze(0),
                    (pad_size, pad_size),
                    mode='reflect'
                )

                # Convolution
                smoothed = F.conv1d(
                    padded,
                    kernel.view(1, 1, -1)
                ).squeeze()

                # 원본과 smoothed의 가중 평균
                lm_smooth[:, n, c] = (1 - strength) * signal + strength * smoothed

        return lm_smooth

    def _langevin_refinement(
        self,
        landmarks: torch.Tensor,
        ref_features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Langevin dynamics로 추가 refinement.

        기존 방식과 호환성 유지.
        """
        landmarks = landmarks.clone().detach()
        landmarks.requires_grad_(True)

        for step in range(self.num_steps):
            features = self._landmarks_to_features(landmarks, ref_features)

            # 모델 에너지
            model_energy = self.model(features, mask)

            # Prior 에너지 (있으면)
            if self.prior is not None:
                prior_energy = self.prior(landmarks)
                total_energy = model_energy + self.prior_weight * prior_energy
            else:
                total_energy = model_energy

            # Gradient 계산
            grad = torch.autograd.grad(
                total_energy.sum(),
                landmarks,
                create_graph=False,
            )[0]

            # Gradient clipping
            grad = torch.clamp(grad, -self.clip_grad, self.clip_grad)

            # Langevin update
            noise = torch.randn_like(landmarks) * np.sqrt(2 * self.step_size) * self.noise_scale

            with torch.no_grad():
                landmarks = landmarks - self.step_size * grad + noise

            landmarks.requires_grad_(True)

        return landmarks.detach()

    def _landmarks_to_features(
        self,
        landmarks: torch.Tensor,
        ref_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        랜드마크에서 features 재계산.

        Features: [x, y, vx, vy, theta_mean]
        """
        B, T, N, C = ref_features.shape

        x_coords = landmarks[:, :, :, 0]
        y_coords = landmarks[:, :, :, 1]

        # 속도 계산
        vx_diff = x_coords[:, 1:, :] - x_coords[:, :-1, :]
        vy_diff = y_coords[:, 1:, :] - y_coords[:, :-1, :]

        zero_pad = torch.zeros_like(x_coords[:, 0:1, :])
        vx = torch.cat([zero_pad, vx_diff], dim=1)
        vy = torch.cat([zero_pad, vy_diff], dim=1)

        # theta_mean은 reference에서 유지
        theta_mean = ref_features[:, :, :, 4:].detach()

        features = torch.cat([
            landmarks[:, :, :, 0:1],
            landmarks[:, :, :, 1:2],
            vx.unsqueeze(-1),
            vy.unsqueeze(-1),
            theta_mean,
        ], dim=-1)

        return features

    def set_target_type(self, target_type: str):
        """특정 딥페이크 유형으로 타겟 변경"""
        if target_type in self.TYPE_STRATEGIES:
            self.target_type = target_type
        else:
            raise ValueError(f"Unknown type: {target_type}. Available: {list(self.TYPE_STRATEGIES.keys())}")
