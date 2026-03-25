#!/usr/bin/env python3
"""
Export Stage 3 model to ONNX format with DFT-based FrequencyHead
(FFT is not supported in ONNX, so we use DFT matrix multiplication instead)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from src.v2.model import MultiHeadLivenessEBM, STGCNEncoder, EnergyHead, TemporalHead, SpatialHead


class FrequencyHeadDFT(nn.Module):
    """
    FrequencyHead with DFT matrix instead of FFT (ONNX compatible).

    Uses explicit DFT matrix multiplication instead of torch.fft.rfft.
    """

    def __init__(self, in_channels: int, hidden_dim: int = 64, num_freq_bins: int = 32, max_seq_len: int = 90):
        super().__init__()
        self.num_freq_bins = num_freq_bins
        self.max_seq_len = max_seq_len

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

        # Pre-compute DFT matrix for max_seq_len
        # rfft returns T//2+1 frequency bins
        n_freq = max_seq_len // 2 + 1
        dft_real, dft_imag = self._create_dft_matrix(max_seq_len, n_freq)
        self.register_buffer('dft_real', dft_real)
        self.register_buffer('dft_imag', dft_imag)

    def _create_dft_matrix(self, N: int, K: int):
        """
        Create DFT matrix for real FFT.

        DFT[k, n] = cos(2*pi*k*n/N) - i*sin(2*pi*k*n/N)

        For real input, we only need first K = N//2+1 frequency components.
        """
        n = torch.arange(N).float()
        k = torch.arange(K).float()

        # Create meshgrid
        kn = torch.outer(k, n)  # (K, N)
        angle = -2 * np.pi * kn / N

        dft_real = torch.cos(angle)  # (K, N)
        dft_imag = torch.sin(angle)  # (K, N)

        return dft_real, dft_imag

    def _dft_power(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute power spectrum using DFT matrix multiplication.

        Args:
            x: (B, T) real signal

        Returns:
            power: (B, K) power spectrum where K = T//2+1
        """
        B, T = x.shape

        # Use pre-computed DFT matrix (assuming T == max_seq_len)
        # x: (B, T), dft: (K, T)
        # real_part = x @ dft_real.T  -> (B, K)
        # imag_part = x @ dft_imag.T  -> (B, K)

        real_part = torch.matmul(x, self.dft_real.t())  # (B, K)
        imag_part = torch.matmul(x, self.dft_imag.t())  # (B, K)

        # Power = real^2 + imag^2
        power = real_part ** 2 + imag_part ** 2

        return power

    def forward(self, h: torch.Tensor, mask=None) -> torch.Tensor:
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
        h_signal = h_t.mean(dim=-1)  # (B, T) - time-averaged features

        # DFT (ONNX compatible)
        power = self._dft_power(h_signal)  # (B, T//2+1)

        # Bin to fixed size
        if power.shape[1] > self.num_freq_bins:
            # Downsample using linear interpolation indices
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


class MultiHeadLivenessEBM_ONNX(nn.Module):
    """
    ONNX-compatible version of MultiHeadLivenessEBM.
    Uses DFT-based FrequencyHead instead of FFT.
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
        max_seq_len: int = 90,
    ):
        super().__init__()

        # Backbone encoder
        self.encoder = STGCNEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            num_nodes=num_nodes,
            num_edges=num_edges,
            temporal_kernel=temporal_kernel,
            dropout=dropout,
        )

        # Energy head
        self.energy_head = EnergyHead(
            in_channels=hidden_channels,
            hidden_dim=energy_hidden,
        )

        # Specialized heads
        self.temporal_head = TemporalHead(hidden_channels, head_hidden)
        self.spatial_head = SpatialHead(hidden_channels, head_hidden, num_nodes)
        self.freq_head = FrequencyHeadDFT(hidden_channels, head_hidden, max_seq_len=max_seq_len)

        self.num_nodes = num_nodes
        self.num_edges = num_edges

        # Graph buffers
        self.register_buffer('adjacency', torch.zeros(num_nodes, num_nodes))
        self.register_buffer('edge_index', torch.zeros(num_edges, 2).long())

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features (B, T, N, C)
            mask: Valid frame mask (B, T)

        Returns:
            Energy (B,)
        """
        # Encode
        h = self.encoder(x, self.adjacency, self.edge_index)  # (B, T, N, D)

        # Compute energies from each head
        e_general = self.energy_head(h, mask)
        e_temporal = self.temporal_head(h, mask)
        e_spatial = self.spatial_head(h, mask)
        e_freq = self.freq_head(h, mask)

        # Equal weights ensemble
        total_energy = e_general + e_temporal + e_spatial + e_freq

        return total_energy


def transfer_weights(src_model, dst_model):
    """Transfer weights from original model to ONNX model."""
    src_dict = src_model.state_dict()
    dst_dict = dst_model.state_dict()

    transferred = 0
    for key in dst_dict:
        # Skip DFT matrices (they are pre-computed)
        if 'dft_real' in key or 'dft_imag' in key:
            continue

        if key in src_dict and src_dict[key].shape == dst_dict[key].shape:
            dst_dict[key] = src_dict[key]
            transferred += 1

    dst_model.load_state_dict(dst_dict)
    print(f"Transferred {transferred}/{len(dst_dict)} parameters")
    return transferred


def export_to_onnx(checkpoint_path: str, output_path: str, device: str = 'cpu'):
    """Export PyTorch model to ONNX."""

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Create original model
    original_model = MultiHeadLivenessEBM(
        in_channels=5,
        hidden_channels=128,
        num_blocks=8,
    )

    # Load weights
    if 'model_state_dict' in checkpoint:
        original_model.load_state_dict(checkpoint['model_state_dict'])
    else:
        original_model.load_state_dict(checkpoint)

    original_model.eval()

    # Create ONNX-compatible model
    print("Creating ONNX-compatible model with DFT-based FrequencyHead...")
    onnx_model = MultiHeadLivenessEBM_ONNX(
        in_channels=5,
        hidden_channels=128,
        num_blocks=8,
        max_seq_len=90,
    )

    # Transfer weights
    transfer_weights(original_model, onnx_model)
    onnx_model.eval()
    onnx_model.to(device)

    # Verify outputs match before export
    print("\nVerifying DFT vs FFT outputs...")
    dummy_features = torch.randn(1, 90, 57, 5, device=device)
    dummy_mask = torch.ones(1, 90, device=device)

    with torch.no_grad():
        original_output = original_model(dummy_features, dummy_mask)
        onnx_output = onnx_model(dummy_features, dummy_mask)

    diff = (original_output - onnx_output).abs().max().item()
    print(f"Max difference between FFT and DFT models: {diff:.6f}")

    if diff > 0.1:
        print("Warning: Outputs differ significantly. This may affect accuracy.")
    else:
        print("Outputs match closely!")

    # Export to ONNX
    print(f"\nExporting to ONNX: {output_path}")

    torch.onnx.export(
        onnx_model,
        (dummy_features, dummy_mask),
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['features', 'mask'],
        output_names=['energy'],
        dynamic_axes={
            'features': {0: 'batch_size'},
            'mask': {0: 'batch_size'},
            'energy': {0: 'batch_size'}
        }
    )

    print(f"ONNX model saved: {output_path}")

    # Verify ONNX model
    import onnx
    onnx_model_loaded = onnx.load(output_path)
    onnx.checker.check_model(onnx_model_loaded)
    print("ONNX model verified successfully!")

    # Test with ONNX Runtime
    try:
        import onnxruntime as ort
        print("\nTesting with ONNX Runtime...")

        session = ort.InferenceSession(output_path)

        test_features = np.random.randn(1, 90, 57, 5).astype(np.float32)
        test_mask = np.ones((1, 90), dtype=np.float32)

        ort_output = session.run(None, {
            'features': test_features,
            'mask': test_mask
        })[0]

        print(f"ONNX Runtime output: {ort_output}")
        print("ONNX Runtime test passed!")

    except ImportError:
        print("ONNX Runtime not installed. Skipping runtime test.")

    # Print model info
    print(f"\nModel inputs:")
    for inp in onnx_model_loaded.graph.input:
        print(f"  {inp.name}: {[d.dim_value for d in inp.type.tensor_type.shape.dim]}")
    print(f"Model outputs:")
    for out in onnx_model_loaded.graph.output:
        print(f"  {out.name}")

    # Model size
    import os
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\nModel size: {size_mb:.2f} MB")


def main():
    parser = argparse.ArgumentParser(description='Export model to ONNX with DFT')
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoints/stage3_v2_final/best.pt',
                        help='Path to checkpoint')
    parser.add_argument('--output', type=str,
                        default='model_stage3.onnx',
                        help='Output ONNX path')
    args = parser.parse_args()

    export_to_onnx(args.checkpoint, args.output)


if __name__ == '__main__':
    main()
