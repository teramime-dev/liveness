#!/usr/bin/env python3
"""
Export Stage 3 model to ONNX format
"""

import torch
import torch.nn as nn
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from src.v2.model import MultiHeadLivenessEBM


class ModelWrapper(nn.Module):
    """Wrapper to exclude FrequencyHead (FFT not supported in ONNX)"""
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.general_head = model.general_head
        self.temporal_head = model.temporal_head
        self.spatial_head = model.spatial_head
        # Exclude freq_head due to FFT

    def forward(self, x, mask):
        # x: (B, T, N, C)
        encoded = self.encoder(x, mask)

        e_general = self.general_head(encoded, mask)
        e_temporal = self.temporal_head(x, mask)
        e_spatial = self.spatial_head(x, mask)

        # Combine without freq (use 3 heads instead of 4)
        energy = e_general + e_temporal + e_spatial
        return energy


def export_to_onnx(checkpoint_path: str, output_path: str, device: str = 'cpu'):
    """Export PyTorch model to ONNX."""

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Create model
    base_model = MultiHeadLivenessEBM(
        in_channels=5,
        hidden_channels=128,
        num_blocks=8,
    )

    # Load weights
    if 'model_state_dict' in checkpoint:
        base_model.load_state_dict(checkpoint['model_state_dict'])
    else:
        base_model.load_state_dict(checkpoint)

    # Wrap model (exclude FrequencyHead)
    model = ModelWrapper(base_model)
    model.eval()
    model.to(device)

    # Create dummy input
    # features: (batch, time, nodes, channels) = (1, 90, 57, 5)
    # mask: (batch, time) = (1, 90)
    dummy_features = torch.randn(1, 90, 57, 5, device=device)
    dummy_mask = torch.ones(1, 90, device=device)

    print(f"Exporting to ONNX: {output_path}")

    # Export
    torch.onnx.export(
        model,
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

    # Verify
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model verified successfully!")

    # Print model info
    print(f"\nModel inputs:")
    for inp in onnx_model.graph.input:
        print(f"  {inp.name}: {[d.dim_value for d in inp.type.tensor_type.shape.dim]}")
    print(f"Model outputs:")
    for out in onnx_model.graph.output:
        print(f"  {out.name}")


def main():
    parser = argparse.ArgumentParser(description='Export model to ONNX')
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
