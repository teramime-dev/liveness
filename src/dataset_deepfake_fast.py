"""
Fast Dataset for deepfake detection training (Stage 3).
Pre-loads all cached landmarks into memory for maximum speed.
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional, List, Dict
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))
from src.constants import (
    NUM_NODES, LIP_40_INDICES,
    CHIN_CENTER_INDICES, IDX_61, IDX_291
)


class FastDeepfakeDataset(Dataset):
    """Fast dataset that pre-loads everything into memory."""

    def __init__(
        self,
        real_dirs: List[str],
        fake_dirs: List[str],
        edge_index: np.ndarray,
        cache_dir: str,
        max_seq_len: int = 90,
        max_samples: Optional[int] = None,
        precompute_features: bool = True,
    ):
        self.edge_index = edge_index
        self.max_seq_len = max_seq_len
        self.cache_dir = Path(cache_dir)

        # Build neighbor map for theta computation (vectorized)
        self.neighbor_map = self._build_neighbor_map()

        # Collect video paths and labels
        video_paths = []
        labels = []

        # Real videos (label=0)
        real_count = 0
        for real_dir in real_dirs:
            if os.path.exists(real_dir):
                videos = self._find_videos(real_dir)
                for v in videos:
                    video_paths.append(v)
                    labels.append(0)
                    real_count += 1
                    if max_samples and real_count >= max_samples:
                        break
            if max_samples and real_count >= max_samples:
                break

        # Fake videos (label=1)
        fake_count = 0
        for fake_dir in fake_dirs:
            if os.path.exists(fake_dir):
                videos = self._find_videos(fake_dir)
                for v in videos:
                    video_paths.append(v)
                    labels.append(1)
                    fake_count += 1
                    if max_samples and fake_count >= max_samples:
                        break
            if max_samples and fake_count >= max_samples:
                break

        print(f"Dataset: {real_count} real, {fake_count} fake, total {len(video_paths)}")

        # Pre-load all cached data into memory
        print("Loading cached landmarks into memory...")
        self.features_list = []
        self.labels = []
        self.valid_indices = []

        for idx, (video_path, label) in enumerate(tqdm(zip(video_paths, labels), total=len(video_paths), desc="Loading cache")):
            cache_path = self._get_cache_path(video_path)

            if cache_path.exists():
                try:
                    landmarks = np.load(cache_path)

                    if precompute_features:
                        # Normalize and compute features
                        landmarks = self._normalize_landmarks(landmarks)
                        features = self._landmarks_to_features_fast(landmarks)
                    else:
                        features = landmarks

                    self.features_list.append(features)
                    self.labels.append(label)
                    self.valid_indices.append(idx)
                except Exception as e:
                    pass  # Skip corrupted files

        # Convert to numpy arrays for faster indexing
        self.features_array = np.stack(self.features_list, axis=0).astype(np.float32)
        self.labels_array = np.array(self.labels, dtype=np.int64)

        # Free the list
        del self.features_list

        # Pre-compute edge_index tensor
        self.edge_index_tensor = torch.from_numpy(edge_index).long()

        print(f"Loaded {len(self.labels_array)} samples into memory")
        print(f"  Real: {(self.labels_array == 0).sum()}")
        print(f"  Fake: {(self.labels_array == 1).sum()}")
        print(f"  Memory: {self.features_array.nbytes / 1024 / 1024:.1f} MB")

    def _find_videos(self, directory: str) -> List[str]:
        """Find all mp4 files in directory recursively."""
        videos = []
        for root, dirs, files in os.walk(directory):
            for f in files:
                if f.endswith('.mp4'):
                    videos.append(os.path.join(root, f))
        return sorted(videos)

    def _get_cache_path(self, video_path: str) -> Path:
        """Get cache file path for a video."""
        import hashlib
        video_hash = hashlib.md5(video_path.encode()).hexdigest()[:10]
        return self.cache_dir / f"{video_hash}.npy"

    def _build_neighbor_map(self) -> Dict[int, List[int]]:
        """Build neighbor map from edge index."""
        neighbor_map = {i: [] for i in range(NUM_NODES)}
        for i, j in self.edge_index:
            neighbor_map[i].append(j)
            neighbor_map[j].append(i)
        return neighbor_map

    def _normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """Normalize landmarks (vectorized)."""
        T, N, _ = landmarks.shape
        normalized = landmarks.copy()

        # Compute anchors for all frames at once
        lip_centers = landmarks[:, LIP_40_INDICES].mean(axis=1)  # (T, 2)
        chin_centers = landmarks[:, CHIN_CENTER_INDICES].mean(axis=1)  # (T, 2)
        anchors = 0.7 * lip_centers + 0.3 * chin_centers  # (T, 2)

        # Subtract anchors
        normalized = landmarks - anchors[:, np.newaxis, :]  # (T, N, 2)

        # Compute lip widths for all frames
        lip_widths = np.linalg.norm(
            landmarks[:, IDX_61] - landmarks[:, IDX_291], axis=1
        )  # (T,)

        # Normalize by lip width (avoid division by zero)
        lip_widths = np.maximum(lip_widths, 1e-6)
        normalized = normalized / lip_widths[:, np.newaxis, np.newaxis]

        return normalized.astype(np.float32)

    def _landmarks_to_features_fast(self, landmarks: np.ndarray) -> np.ndarray:
        """Convert landmarks to features [x, y, vx, vy, theta_mean] - vectorized."""
        T, N, _ = landmarks.shape

        x = landmarks[:, :, 0]  # (T, N)
        y = landmarks[:, :, 1]  # (T, N)

        # Velocity (vectorized)
        vx = np.zeros_like(x)
        vy = np.zeros_like(y)
        vx[1:] = x[1:] - x[:-1]
        vy[1:] = y[1:] - y[:-1]

        # Theta mean (vectorized using edge_index)
        theta_mean = np.zeros((T, N), dtype=np.float32)

        # For each node, compute mean angle to neighbors
        for i in range(N):
            neighbors = self.neighbor_map.get(i, [])
            if len(neighbors) > 0:
                # Get all neighbor coordinates at once
                neighbor_coords = landmarks[:, neighbors, :]  # (T, num_neighbors, 2)
                node_coord = landmarks[:, i:i+1, :]  # (T, 1, 2)

                # Compute differences
                diffs = neighbor_coords - node_coord  # (T, num_neighbors, 2)

                # Compute angles
                angles = np.arctan2(diffs[:, :, 1], diffs[:, :, 0])  # (T, num_neighbors)

                # Mean angle
                theta_mean[:, i] = angles.mean(axis=1)

        # Stack features
        features = np.stack([x, y, vx, vy, theta_mean], axis=-1)  # (T, N, 5)
        return features.astype(np.float32)

    def __len__(self):
        return len(self.labels_array)

    def __getitem__(self, idx):
        # Direct memory access - very fast!
        features = self.features_array[idx]  # (T, N, 5)
        label = self.labels_array[idx]

        return {
            'features': torch.from_numpy(features.copy()),
            'mask': torch.ones(self.max_seq_len, dtype=torch.bool),
            'label': torch.tensor(label, dtype=torch.long),
            'edge_index': self.edge_index_tensor,
        }


def get_fast_deepfake_dataloader(
    data_dir: str,
    edge_index: np.ndarray,
    cache_dir: str,
    batch_size: int = 64,
    max_seq_len: int = 90,
    num_workers: int = 8,
    max_samples: Optional[int] = None,
    shuffle: bool = True,
    pin_memory: bool = True,
) -> DataLoader:
    """Create fast dataloader for deepfake dataset."""

    real_dirs = [
        os.path.join(data_dir, '원천데이터', 'train_원본', '원본1'),
        os.path.join(data_dir, '원천데이터', 'train_원본', '원본10'),
    ]

    fake_dirs = [
        os.path.join(data_dir, '원천데이터', 'train_변조', 'fsgan5'),
        os.path.join(data_dir, '원천데이터', 'train_변조', 'fo4'),
        os.path.join(data_dir, '원천데이터', 'train_변조', 'dfl3'),
        os.path.join(data_dir, '원천데이터', 'train_변조', 'dffs2'),
    ]

    dataset = FastDeepfakeDataset(
        real_dirs=real_dirs,
        fake_dirs=fake_dirs,
        edge_index=edge_index,
        cache_dir=cache_dir,
        max_seq_len=max_seq_len,
        max_samples=max_samples,
        precompute_features=True,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=True if num_workers > 0 else False,
    )
