"""
Multi-Head Liveness EBM
========================

Warmup checkpoint 호환성을 유지하면서 특화된 헤드 추가.

구조:
- STGCNEncoder (기존 backbone) - warmup 가중치 로드 가능
- MultiHead Energy:
  - TemporalHead: 시간적 패턴 (autocorrelation, jitter)
  - SpatialHead: 공간적 패턴 (edge variance, 구조 안정성)
  - FrequencyHead: 주파수 도메인 (고주파 노이즈)
  - GeneralHead: 일반적 특성 (기존 EnergyHead와 동일)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict, Tuple

# 기존 모델에서 가져오기
from ..model import STGCNEncoder, EnergyHead, build_adjacency


class TemporalHead(nn.Module):
    """
    시간적 패턴 분석 헤드.

    Fake 특성:
    - Autocorrelation: 74% of Real (시간 연속성 부족)
    - Jitter: 126% of Real (떨림 증가)
    """

    def __init__(self, in_channels: int, hidden_dim: int = 64):
        super().__init__()

        # 시간적 변화 패턴을 위한 1D conv
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # 시간적 특성 추출
        self.velocity_proj = nn.Linear(in_channels, hidden_dim)
        self.accel_proj = nn.Linear(in_channels, hidden_dim)

        # Energy MLP
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            h: Encoder output (B, T, N, D)
            mask: Valid frame mask (B, T)

        Returns:
            Energy (B,)
        """
        B, T, N, D = h.shape

        # Node pooling first
        h_node = h.mean(dim=2)  # (B, T, D)

        # 1. Temporal convolution features
        h_t = h_node.permute(0, 2, 1)  # (B, D, T)
        h_conv = self.temporal_conv(h_t)  # (B, hidden, T)
        h_conv = h_conv.mean(dim=2)  # (B, hidden)

        # 2. Velocity features (1차 미분)
        velocity = h_node[:, 1:] - h_node[:, :-1]  # (B, T-1, D)
        v_feat = self.velocity_proj(velocity.mean(dim=1))  # (B, hidden)

        # 3. Acceleration features (2차 미분 = jitter)
        if T > 2:
            accel = velocity[:, 1:] - velocity[:, :-1]  # (B, T-2, D)
            a_feat = self.accel_proj(accel.mean(dim=1))  # (B, hidden)
        else:
            a_feat = torch.zeros_like(v_feat)

        # Concatenate and compute energy
        features = torch.cat([h_conv, v_feat, a_feat], dim=-1)  # (B, hidden*3)
        energy = self.mlp(features).squeeze(-1)  # (B,)

        return energy


class SpatialHead(nn.Module):
    """
    공간적 패턴 분석 헤드.

    Fake 특성:
    - Edge Distance Variance: 116% of Real (구조 불안정)
    - Mouth Opening STD: 81% of Real (제한된 표현)
    """

    def __init__(self, in_channels: int, hidden_dim: int = 64, num_nodes: int = 57):
        super().__init__()
        self.num_nodes = num_nodes

        # Node-wise features
        self.node_conv = nn.Conv1d(in_channels, hidden_dim, kernel_size=1)

        # Node interaction features
        self.pair_mlp = nn.Sequential(
            nn.Linear(in_channels * 2, hidden_dim),
            nn.ReLU(),
        )

        # Global spatial features
        self.global_proj = nn.Linear(in_channels, hidden_dim)

        # Energy MLP
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # 주요 노드 인덱스 (입술)
        self.lip_indices = list(range(40))

    def forward(self, h: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            h: Encoder output (B, T, N, D)
            mask: Valid frame mask (B, T)

        Returns:
            Energy (B,)
        """
        B, T, N, D = h.shape

        # Time pooling first
        h_t = h.mean(dim=1)  # (B, N, D)

        # 1. Node-wise features
        h_node = h_t.permute(0, 2, 1)  # (B, D, N)
        h_node_feat = self.node_conv(h_node)  # (B, hidden, N)
        h_node_feat = h_node_feat.mean(dim=2)  # (B, hidden)

        # 2. Lip node variance (구조 안정성)
        lip_feat = h_t[:, self.lip_indices, :]  # (B, 40, D)
        lip_var = lip_feat.var(dim=1)  # (B, D) - 노드 간 분산
        lip_var_feat = self.global_proj(lip_var)  # (B, hidden)

        # 3. Node pair interaction (상하순 거리 등)
        upper_mean = h_t[:, 1, :]  # Upper lip center (index 1)
        lower_mean = h_t[:, 2, :]  # Lower lip center (index 2)
        pair_feat = torch.cat([upper_mean, lower_mean], dim=-1)  # (B, D*2)
        pair_feat = self.pair_mlp(pair_feat)  # (B, hidden)

        # Concatenate and compute energy
        features = torch.cat([h_node_feat, lip_var_feat, pair_feat], dim=-1)
        energy = self.mlp(features).squeeze(-1)

        return energy


class FrequencyHead(nn.Module):
    """
    주파수 도메인 분석 헤드.

    Fake 특성:
    - High Frequency Ratio: 152% of Real (GAN 아티팩트)
    - audio_driven = 221%, fsgan5 = 225%
    """

    def __init__(self, in_channels: int, hidden_dim: int = 64, num_freq_bins: int = 32):
        super().__init__()
        self.num_freq_bins = num_freq_bins

        # Frequency feature projection
        self.freq_proj = nn.Sequential(
            nn.Linear(num_freq_bins, hidden_dim),
            nn.ReLU(),
        )

        # High/low frequency ratio feature
        self.ratio_proj = nn.Linear(2, hidden_dim)

        # Energy MLP
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            h: Encoder output (B, T, N, D)
            mask: Valid frame mask (B, T)

        Returns:
            Energy (B,)
        """
        B, T, N, D = h.shape

        # Node pooling
        h_t = h.mean(dim=2)  # (B, T, D)

        # Feature channel pooling
        h_signal = h_t.mean(dim=-1)  # (B, T) - 시간에 따른 평균 feature

        # FFT (float32로 변환 - BF16 미지원)
        h_signal_f32 = h_signal.float()
        fft = torch.fft.rfft(h_signal_f32, dim=1)  # (B, T//2+1) complex
        power = torch.abs(fft) ** 2  # (B, T//2+1) power spectrum
        power = power.to(h.dtype)  # 원래 dtype으로 복원

        # Bin to fixed size
        if power.shape[1] > self.num_freq_bins:
            # Downsample
            indices = torch.linspace(0, power.shape[1]-1, self.num_freq_bins).long()
            freq_feat = power[:, indices]
        else:
            # Pad
            freq_feat = F.pad(power, (0, self.num_freq_bins - power.shape[1]))

        # Normalize
        freq_feat = freq_feat / (freq_feat.sum(dim=1, keepdim=True) + 1e-8)

        # 1. Frequency feature
        freq_proj = self.freq_proj(freq_feat)  # (B, hidden)

        # 2. High/Low frequency ratio
        half = self.num_freq_bins // 2
        low_energy = freq_feat[:, :half].sum(dim=1, keepdim=True)
        high_energy = freq_feat[:, half:].sum(dim=1, keepdim=True)
        ratio_feat = torch.cat([low_energy, high_energy], dim=-1)  # (B, 2)
        ratio_proj = self.ratio_proj(ratio_feat)  # (B, hidden)

        # Concatenate and compute energy
        features = torch.cat([freq_proj, ratio_proj], dim=-1)
        energy = self.mlp(features).squeeze(-1)

        return energy


class MultiHeadLivenessEBM(nn.Module):
    """
    Multi-Head EBM for Liveness Detection.

    Warmup checkpoint 호환:
    - encoder, energy_head: 기존 가중치 로드 가능
    - temporal_head, spatial_head, freq_head: 새로 학습
    """

    def __init__(
        self,
        in_channels: int = 5,
        hidden_channels: int = 64,
        num_blocks: int = 6,
        num_nodes: int = 57,
        num_edges: int = 68,
        temporal_kernel: int = 5,
        dropout: float = 0.1,
        energy_hidden: int = 128,
        head_hidden: int = 64,
        head_weights: Optional[Dict[str, float]] = None,
    ):
        super().__init__()

        # Backbone encoder (warmup 호환)
        self.encoder = STGCNEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            num_nodes=num_nodes,
            num_edges=num_edges,
            temporal_kernel=temporal_kernel,
            dropout=dropout,
        )

        # 기존 energy head (warmup 호환)
        self.energy_head = EnergyHead(
            in_channels=hidden_channels,
            hidden_dim=energy_hidden,
        )

        # 새로운 specialized heads
        self.temporal_head = TemporalHead(hidden_channels, head_hidden)
        self.spatial_head = SpatialHead(hidden_channels, head_hidden, num_nodes)
        self.freq_head = FrequencyHead(hidden_channels, head_hidden)

        # Head weights (ensemble)
        self.head_weights = head_weights or {
            'general': 1.0,
            'temporal': 1.0,
            'spatial': 1.0,
            'frequency': 1.0,
        }

        self.num_nodes = num_nodes
        self.num_edges = num_edges

        # Graph buffers
        self.register_buffer('adjacency', torch.zeros(num_nodes, num_nodes))
        self.register_buffer('edge_index', torch.zeros(num_edges, 2).long())

    def set_graph(self, edge_index: torch.Tensor):
        """Set graph structure from edge index"""
        # Build adjacency matrix
        adj = torch.zeros(self.num_nodes, self.num_nodes, device=edge_index.device)
        for i, j in edge_index:
            adj[i, j] = 1
            adj[j, i] = 1
        adj = adj + torch.eye(self.num_nodes, device=edge_index.device)

        # Use copy_ to update registered buffers in-place (DataParallel compatible)
        self.edge_index.copy_(edge_index)
        self.adjacency.copy_(adj)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_heads: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: Input features (B, T, N, C)
            mask: Valid frame mask (B, T)
            return_heads: 각 헤드별 에너지 반환

        Returns:
            Energy (B,) or dict of energies if return_heads=True
        """
        # Encode
        h = self.encoder(x, self.adjacency, self.edge_index)  # (B, T, N, D)

        # Compute energies from each head
        e_general = self.energy_head(h, mask)
        e_temporal = self.temporal_head(h, mask)
        e_spatial = self.spatial_head(h, mask)
        e_freq = self.freq_head(h, mask)

        # Weighted ensemble
        total_energy = (
            self.head_weights['general'] * e_general +
            self.head_weights['temporal'] * e_temporal +
            self.head_weights['spatial'] * e_spatial +
            self.head_weights['frequency'] * e_freq
        )

        if return_heads:
            return {
                'total': total_energy,
                'general': e_general,
                'temporal': e_temporal,
                'spatial': e_spatial,
                'frequency': e_freq,
            }

        return total_energy

    def get_edge_importance(self) -> torch.Tensor:
        """Get edge importance weights from encoder"""
        return self.encoder.get_edge_importance()

    def load_warmup_checkpoint(self, checkpoint_path: str, strict: bool = False):
        """
        Warmup checkpoint에서 호환되는 가중치 로드.

        Args:
            checkpoint_path: warmup checkpoint 경로
            strict: strict 모드 (False 권장)
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        # 호환되는 키만 로드
        model_dict = self.state_dict()
        compatible_dict = {}

        for k, v in state_dict.items():
            # encoder와 energy_head만 로드
            if k.startswith('encoder.') or k.startswith('energy_head.'):
                if k in model_dict and model_dict[k].shape == v.shape:
                    compatible_dict[k] = v

        # 로드 통계
        total_params = len(model_dict)
        loaded_params = len(compatible_dict)

        model_dict.update(compatible_dict)
        self.load_state_dict(model_dict)

        print(f"Loaded {loaded_params}/{total_params} parameters from warmup checkpoint")
        print(f"New heads (temporal, spatial, freq) initialized randomly")

        return loaded_params

    def freeze_backbone(self, freeze: bool = True):
        """
        Backbone (encoder) 고정/해제.

        학습 초기에 backbone 고정하고 heads만 학습 가능.
        """
        for param in self.encoder.parameters():
            param.requires_grad = not freeze

        print(f"Backbone {'frozen' if freeze else 'unfrozen'}")

    def get_trainable_params(self) -> Dict[str, int]:
        """학습 가능한 파라미터 수 반환"""
        encoder_params = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        general_params = sum(p.numel() for p in self.energy_head.parameters() if p.requires_grad)
        temporal_params = sum(p.numel() for p in self.temporal_head.parameters() if p.requires_grad)
        spatial_params = sum(p.numel() for p in self.spatial_head.parameters() if p.requires_grad)
        freq_params = sum(p.numel() for p in self.freq_head.parameters() if p.requires_grad)

        return {
            'encoder': encoder_params,
            'general_head': general_params,
            'temporal_head': temporal_params,
            'spatial_head': spatial_params,
            'frequency_head': freq_params,
            'total': encoder_params + general_params + temporal_params + spatial_params + freq_params,
        }
