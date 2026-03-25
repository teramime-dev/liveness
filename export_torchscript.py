#!/usr/bin/env python3
"""
Export Stage 3 model to TorchScript format
"""

import torch
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from src.v2.model import MultiHeadLivenessEBM


def export_to_torchscript(checkpoint_path: str, output_path: str, device: str = 'cpu'):
    """Export PyTorch model to TorchScript."""

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Create model
    model = MultiHeadLivenessEBM(
        in_channels=5,
        hidden_channels=128,
        num_blocks=8,
    )

    # Load weights
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    model.to(device)

    # Create dummy input
    dummy_features = torch.randn(1, 90, 57, 5, device=device)
    dummy_mask = torch.ones(1, 90, device=device)

    print("Tracing model...")

    # Use torch.jit.trace
    with torch.no_grad():
        traced_model = torch.jit.trace(model, (dummy_features, dummy_mask))

    # Save
    traced_model.save(output_path)
    print(f"TorchScript model saved: {output_path}")

    # Verify
    print("\nVerifying...")
    loaded = torch.jit.load(output_path)
    test_input = torch.randn(1, 90, 57, 5, device=device)
    test_mask = torch.ones(1, 90, device=device)

    with torch.no_grad():
        original_output = model(test_input, test_mask)
        loaded_output = loaded(test_input, test_mask)

    diff = (original_output - loaded_output).abs().max().item()
    print(f"Max difference: {diff}")
    print("Verification passed!" if diff < 1e-5 else "Warning: outputs differ!")

    # Model size
    import os
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Model size: {size_mb:.2f} MB")


def main():
    parser = argparse.ArgumentParser(description='Export model to TorchScript')
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoints/stage3_v2_final/best.pt',
                        help='Path to checkpoint')
    parser.add_argument('--output', type=str,
                        default='model_stage3.pt',
                        help='Output TorchScript path')
    args = parser.parse_args()

    export_to_torchscript(args.checkpoint, args.output)


if __name__ == '__main__':
    main()
