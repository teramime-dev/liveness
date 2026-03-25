#!/usr/bin/env python3
"""
Fine-tuning Stage 3 Model with Additional Data
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import sys
import glob

sys.path.insert(0, str(Path(__file__).parent))

from src.v2.model import MultiHeadLivenessEBM
from src.constants import NUM_NODES, NUM_EDGES


class FinetuneDataset(Dataset):
    """Dataset for fine-tuning with mixed real/fake data."""

    def __init__(self, new_fake_dir: str, existing_data_dir: str, num_existing_samples: int = 100):
        self.samples = []

        # 1. Load new FAKE data
        new_fake_files = list(Path(new_fake_dir).glob('*.npz'))
        for f in new_fake_files:
            self.samples.append((str(f), 1))  # 1 = FAKE
        print(f"New FAKE samples: {len(new_fake_files)}")

        # 2. Load some existing REAL data (to prevent forgetting)
        real_dir = Path(existing_data_dir) / 'real'
        real_files = list(real_dir.glob('**/*.npz'))[:num_existing_samples]
        for f in real_files:
            self.samples.append((str(f), 0))  # 0 = REAL
        print(f"Existing REAL samples: {len(real_files)}")

        # 3. Load some existing FAKE data
        fake_dir = Path(existing_data_dir) / 'fake'
        fake_files = list(fake_dir.glob('**/*.npz'))[:num_existing_samples]
        for f in fake_files:
            self.samples.append((str(f), 1))  # 1 = FAKE
        print(f"Existing FAKE samples: {len(fake_files)}")

        print(f"Total samples: {len(self.samples)}")

        # Load edge_index from first file
        if self.samples:
            data = np.load(self.samples[0][0])
            self.edge_index = data['edge_index']
        else:
            raise ValueError("No samples found!")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        data = np.load(path)
        landmarks = data['landmarks']  # (90, 57, 3)

        # Compute features: x, y, vx, vy, theta
        xy = landmarks[:, :, :2]  # (90, 57, 2)

        velocity = np.zeros_like(xy)
        velocity[1:] = xy[1:] - xy[:-1]

        theta = np.zeros((90, 57, 1), dtype=np.float32)

        features = np.concatenate([xy, velocity, theta], axis=-1)  # (90, 57, 5)

        return {
            'features': torch.from_numpy(features).float(),
            'label': torch.tensor(label).float(),
            'mask': torch.ones(90).float(),
        }


def finetune(
    checkpoint_path: str,
    new_fake_dir: str,
    existing_data_dir: str,
    output_dir: str,
    epochs: int = 50,
    lr: float = 1e-5,
    batch_size: int = 8,
    device: str = 'cuda',
):
    """Fine-tune the model with new data."""

    print("=" * 60)
    print("Fine-tuning Stage 3 Model")
    print("=" * 60)

    # Create dataset
    dataset = FinetuneDataset(new_fake_dir, existing_data_dir, num_existing_samples=50)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    # Load model
    print(f"\nLoading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model = MultiHeadLivenessEBM(
        in_channels=5,
        hidden_channels=128,
        num_blocks=8,
    ).to(device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    # Set graph
    edge_index = torch.from_numpy(dataset.edge_index).to(device)
    model.set_graph(edge_index)

    # Optimizer with small learning rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training
    print(f"\nTraining for {epochs} epochs...")
    print(f"Learning rate: {lr}")
    print(f"Batch size: {batch_size}")
    print("-" * 60)

    model.train()
    best_loss = float('inf')
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for batch in dataloader:
            features = batch['features'].to(device)
            labels = batch['label'].to(device)
            mask = batch['mask'].to(device)

            optimizer.zero_grad()

            # Forward
            energy = model(features, mask)

            # Contrastive loss: REAL should have low energy, FAKE should have high energy
            # For REAL (label=0): want energy < 0, so loss = max(0, energy + margin)
            # For FAKE (label=1): want energy > 0, so loss = max(0, -energy + margin)
            margin = 1.0
            real_mask = (labels == 0).float()
            fake_mask = (labels == 1).float()

            real_loss = real_mask * torch.relu(energy + margin)
            fake_loss = fake_mask * torch.relu(-energy + margin)
            loss = (real_loss + fake_loss).mean()

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # Accuracy
            pred = (energy > 0).float()
            correct += (pred == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        avg_loss = total_loss / len(dataloader)
        acc = correct / total * 100

        print(f"Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.4f} | Acc: {acc:.1f}%")

        # Save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'loss': avg_loss,
            }, output_path / 'best_finetuned.pt')

    # Save final
    torch.save({
        'model_state_dict': model.state_dict(),
        'epoch': epochs,
        'loss': avg_loss,
    }, output_path / 'final_finetuned.pt')

    print("-" * 60)
    print(f"Training complete!")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Saved: {output_path / 'best_finetuned.pt'}")
    print(f"Saved: {output_path / 'final_finetuned.pt'}")
    print("=" * 60)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='checkpoints/stage3_v2/best.pt')
    parser.add_argument('--new-fake-dir', type=str, default='finetune_data/fake')
    parser.add_argument('--existing-data-dir', type=str,
                        default='/home/work/.object_storage/kdm/liveness_detection/stage3_data/landmarks')
    parser.add_argument('--output-dir', type=str, default='checkpoints/stage3_finetuned')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        args.device = 'cpu'

    finetune(
        checkpoint_path=args.checkpoint,
        new_fake_dir=args.new_fake_dir,
        existing_data_dir=args.existing_data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        device=args.device,
    )
