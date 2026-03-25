"""
Dataset for liveness detection with landmark data
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pickle
from pathlib import Path
from typing import Optional, Tuple, List, Dict

from .constants import (
    LIP_40_INDICES, CHIN_CENTER_INDICES, NUM_NODES,
    IDX_61, IDX_291
)


class LandmarkDataset(Dataset):
    """Dataset for loading preprocessed landmark data"""

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        max_seq_len: int = 90,
        min_seq_len: int = 30,
        normalize: bool = True,
        compute_features: bool = True,
        edge_index: Optional[np.ndarray] = None,
    ):
        """
        Args:
            data_dir: Path to data directory containing landmarks/
            split: 'train', 'val', or 'test'
            max_seq_len: Maximum sequence length (pad/truncate to this)
            min_seq_len: Minimum sequence length to include
            normalize: Whether to apply normalization
            compute_features: Whether to compute velocity and theta features
            edge_index: Edge index array (68, 2) for theta computation
        """
        self.data_dir = Path(data_dir)
        self.landmarks_dir = self.data_dir / 'landmarks'
        self.split = split
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len
        self.normalize = normalize
        self.compute_features = compute_features
        self.edge_index = edge_index

        # Load metadata
        metadata_path = self.data_dir / 'metadata.pkl'
        if metadata_path.exists():
            with open(metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
        else:
            self.metadata = None

        # Get file list
        self.files = self._get_file_list()

        # Build neighbor map for theta computation
        if edge_index is not None:
            self.neighbor_map = self._build_neighbor_map(edge_index)
        else:
            self.neighbor_map = None

    def _get_file_list(self) -> List[str]:
        """Get list of npz files for this split"""
        all_files = sorted(self.landmarks_dir.glob('*.npz'))

        # Simple split: 80% train, 10% val, 10% test
        n_total = len(all_files)
        n_train = int(0.8 * n_total)
        n_val = int(0.1 * n_total)

        if self.split == 'train':
            files = all_files[:n_train]
        elif self.split == 'val':
            files = all_files[n_train:n_train + n_val]
        else:  # test
            files = all_files[n_train + n_val:]

        return [str(f) for f in files]

    def _build_neighbor_map(self, edge_index: np.ndarray) -> Dict[int, List[int]]:
        """Build neighbor map from edge index for theta computation"""
        neighbor_map = {i: [] for i in range(NUM_NODES)}
        for i, j in edge_index:
            neighbor_map[i].append(j)
            neighbor_map[j].append(i)
        return neighbor_map

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Load and process a single sample"""
        # Load npz file
        data = np.load(self.files[idx])
        landmarks = data['landmarks']  # (T, 57, 3)
        edge_index = data['edge_index']  # (68, 2)

        # Use only x, y coordinates
        landmarks = landmarks[:, :, :2]  # (T, 57, 2)

        T = landmarks.shape[0]

        # Skip if too short
        if T < self.min_seq_len:
            # Return a zero sample (will be filtered in collate)
            return self._get_empty_sample()

        # Normalize if requested
        if self.normalize:
            landmarks = self._normalize(landmarks)

        # Pad or truncate to max_seq_len
        if T > self.max_seq_len:
            landmarks = landmarks[:self.max_seq_len]
            T = self.max_seq_len

        # Compute features if requested
        if self.compute_features:
            if self.neighbor_map is None and self.edge_index is None:
                self.edge_index = edge_index
                self.neighbor_map = self._build_neighbor_map(edge_index)
            features = self._compute_features(landmarks)
        else:
            features = landmarks

        # Pad to max_seq_len
        if T < self.max_seq_len:
            pad_len = self.max_seq_len - T
            features = np.pad(features, ((0, pad_len), (0, 0), (0, 0)), mode='constant')

        # Create mask for valid frames
        mask = np.zeros(self.max_seq_len, dtype=np.float32)
        mask[:T] = 1.0

        return {
            'features': torch.from_numpy(features).float(),  # (T, N, C)
            'landmarks': torch.from_numpy(landmarks).float() if T == self.max_seq_len else torch.from_numpy(np.pad(landmarks, ((0, self.max_seq_len - T), (0, 0), (0, 0)), mode='constant')).float(),
            'mask': torch.from_numpy(mask).float(),
            'length': T,
            'edge_index': torch.from_numpy(edge_index).long(),
        }

    def _get_empty_sample(self) -> Dict[str, torch.Tensor]:
        """Return empty sample for invalid data"""
        C = 5 if self.compute_features else 2
        return {
            'features': torch.zeros(self.max_seq_len, NUM_NODES, C),
            'landmarks': torch.zeros(self.max_seq_len, NUM_NODES, 2),
            'mask': torch.zeros(self.max_seq_len),
            'length': 0,
            'edge_index': torch.zeros(68, 2).long(),
        }

    def _normalize(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize landmarks:
        1. Translation: subtract anchor (0.7*lip_center + 0.3*chin_center)
        2. Scale: divide by lip width (61-291 distance)
        """
        T, N, _ = landmarks.shape
        normalized = landmarks.copy()

        for t in range(T):
            # Compute anchor
            lip_center = landmarks[t, LIP_40_INDICES].mean(axis=0)
            chin_center = landmarks[t, CHIN_CENTER_INDICES].mean(axis=0)
            anchor = 0.7 * lip_center + 0.3 * chin_center

            # Translation
            normalized[t] = landmarks[t] - anchor

            # Scale by lip width
            lip_width = np.linalg.norm(landmarks[t, IDX_61] - landmarks[t, IDX_291])
            if lip_width > 1e-6:
                normalized[t] = normalized[t] / lip_width

        return normalized

    def _compute_features(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Compute features: [x, y, vx, vy, theta_mean]
        """
        T, N, _ = landmarks.shape

        # Coordinates
        x = landmarks[:, :, 0]  # (T, N)
        y = landmarks[:, :, 1]  # (T, N)

        # Velocity (with zero padding for first frame)
        vx = np.zeros_like(x)
        vy = np.zeros_like(y)
        vx[1:] = x[1:] - x[:-1]
        vy[1:] = y[1:] - y[:-1]

        # Theta mean (edge-based direction angle averaged per node)
        theta_mean = np.zeros((T, N), dtype=np.float32)

        if self.neighbor_map is not None:
            for t in range(T):
                for i in range(N):
                    neighbors = self.neighbor_map.get(i, [])
                    if len(neighbors) > 0:
                        thetas = []
                        for j in neighbors:
                            dx = landmarks[t, j, 0] - landmarks[t, i, 0]
                            dy = landmarks[t, j, 1] - landmarks[t, i, 1]
                            thetas.append(np.arctan2(dy, dx))
                        theta_mean[t, i] = np.mean(thetas)

        # Stack features: (T, N, 5)
        features = np.stack([x, y, vx, vy, theta_mean], axis=-1)

        return features.astype(np.float32)


def get_dataloader(
    data_dir: str,
    split: str = 'train',
    batch_size: int = 32,
    max_seq_len: int = 90,
    num_workers: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    """Create dataloader for landmark dataset"""
    dataset = LandmarkDataset(
        data_dir=data_dir,
        split=split,
        max_seq_len=max_seq_len,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if split == 'train' else False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=split == 'train',
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=4 if num_workers > 0 else None,
    )
