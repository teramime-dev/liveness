"""
Dataset for deepfake detection training (Stage 3).
Loads real and fake videos, extracts landmarks on-the-fly or from cache.
"""

import os
import sys
import pickle
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional, List, Tuple, Dict
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))
from src.constants import (
    ALL_LANDMARKS, NUM_NODES, LIP_40_INDICES,
    CHIN_CENTER_INDICES, IDX_61, IDX_291
)


class DeepfakeDataset(Dataset):
    """Dataset for real vs fake video classification."""

    def __init__(
        self,
        real_dirs: List[str],
        fake_dirs: List[str],
        edge_index: np.ndarray,
        max_seq_len: int = 90,
        cache_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
        landmarker_path: str = None,
    ):
        """
        Args:
            real_dirs: List of directories containing real videos
            fake_dirs: List of directories containing fake videos
            edge_index: Graph edge index (E, 2)
            max_seq_len: Maximum sequence length
            cache_dir: Directory to cache extracted landmarks
            max_samples: Maximum samples per class (for testing)
            landmarker_path: Path to MediaPipe face landmarker model
        """
        self.edge_index = edge_index
        self.max_seq_len = max_seq_len
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.landmarker_path = landmarker_path

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Build neighbor map for theta computation
        self.neighbor_map = self._build_neighbor_map()

        # Collect video paths
        self.samples = []  # List of (video_path, label)

        # Real videos (label=0)
        for real_dir in real_dirs:
            videos = self._find_videos(real_dir)
            for v in videos:
                self.samples.append((v, 0))
                if max_samples and len([s for s in self.samples if s[1] == 0]) >= max_samples:
                    break
            if max_samples and len([s for s in self.samples if s[1] == 0]) >= max_samples:
                break

        num_real = len(self.samples)

        # Fake videos (label=1)
        for fake_dir in fake_dirs:
            videos = self._find_videos(fake_dir)
            for v in videos:
                self.samples.append((v, 1))
                if max_samples and len([s for s in self.samples if s[1] == 1]) >= max_samples:
                    break
            if max_samples and len([s for s in self.samples if s[1] == 1]) >= max_samples:
                break

        num_fake = len(self.samples) - num_real

        print(f"Dataset: {num_real} real, {num_fake} fake, total {len(self.samples)}")

        # Initialize landmarker (lazy loading)
        self._landmarker = None

    def _find_videos(self, directory: str) -> List[str]:
        """Find all mp4 files in directory recursively."""
        videos = []
        for root, dirs, files in os.walk(directory):
            for f in files:
                if f.endswith('.mp4'):
                    videos.append(os.path.join(root, f))
        return sorted(videos)

    def _build_neighbor_map(self) -> Dict[int, List[int]]:
        """Build neighbor map from edge index."""
        neighbor_map = {i: [] for i in range(NUM_NODES)}
        for i, j in self.edge_index:
            neighbor_map[i].append(j)
            neighbor_map[j].append(i)
        return neighbor_map

    def _get_landmarker(self):
        """Lazy load face landmarker."""
        if self._landmarker is None:
            if self.landmarker_path is None:
                self.landmarker_path = str(
                    Path(__file__).parent.parent / "models" / "face_landmarker.task"
                )
            base_options = python.BaseOptions(model_asset_path=self.landmarker_path)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        return self._landmarker

    def _get_cache_path(self, video_path: str) -> Optional[Path]:
        """Get cache file path for a video."""
        if self.cache_dir is None:
            return None
        # Use hash of video path as cache key
        video_hash = str(hash(video_path) % (10**10))
        return self.cache_dir / f"{video_hash}.npy"

    def _extract_landmarks(self, video_path: str) -> Optional[np.ndarray]:
        """Extract landmarks from video."""
        # Check cache first
        cache_path = self._get_cache_path(video_path)
        if cache_path and cache_path.exists():
            return np.load(cache_path)

        landmarker = self._get_landmarker()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Sample frames uniformly
        if total_frames > self.max_seq_len:
            frame_indices = np.linspace(0, total_frames - 1, self.max_seq_len, dtype=int)
        else:
            frame_indices = np.arange(total_frames)

        all_landmarks = []
        frame_idx = 0
        sample_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if sample_idx < len(frame_indices) and frame_idx == frame_indices[sample_idx]:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                try:
                    results = landmarker.detect(mp_image)
                    if results.face_landmarks and len(results.face_landmarks) > 0:
                        lm = [[results.face_landmarks[0][idx].x, results.face_landmarks[0][idx].y]
                              for idx in ALL_LANDMARKS]
                        all_landmarks.append(lm)
                    elif all_landmarks:
                        all_landmarks.append(all_landmarks[-1])
                except:
                    if all_landmarks:
                        all_landmarks.append(all_landmarks[-1])

                sample_idx += 1

            frame_idx += 1
            if sample_idx >= len(frame_indices):
                break

        cap.release()

        if len(all_landmarks) < 10:
            return None

        landmarks = np.array(all_landmarks, dtype=np.float32)

        # Pad to max_seq_len
        if len(landmarks) < self.max_seq_len:
            pad_len = self.max_seq_len - len(landmarks)
            padding = np.tile(landmarks[-1:], (pad_len, 1, 1))
            landmarks = np.concatenate([landmarks, padding], axis=0)

        # Save to cache
        if cache_path:
            np.save(cache_path, landmarks)

        return landmarks

    def _normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """Normalize landmarks."""
        T, N, _ = landmarks.shape
        normalized = landmarks.copy()

        for t in range(T):
            lip_center = landmarks[t, LIP_40_INDICES].mean(axis=0)
            chin_center = landmarks[t, CHIN_CENTER_INDICES].mean(axis=0)
            anchor = 0.7 * lip_center + 0.3 * chin_center

            normalized[t] = landmarks[t] - anchor

            lip_width = np.linalg.norm(landmarks[t, IDX_61] - landmarks[t, IDX_291])
            if lip_width > 1e-6:
                normalized[t] = normalized[t] / lip_width

        return normalized

    def _landmarks_to_features(self, landmarks: np.ndarray) -> np.ndarray:
        """Convert landmarks to features [x, y, vx, vy, theta_mean]."""
        T, N, _ = landmarks.shape

        x = landmarks[:, :, 0]
        y = landmarks[:, :, 1]

        vx = np.zeros_like(x)
        vy = np.zeros_like(y)
        vx[1:] = x[1:] - x[:-1]
        vy[1:] = y[1:] - y[:-1]

        theta_mean = np.zeros((T, N), dtype=np.float32)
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

        features = np.stack([x, y, vx, vy, theta_mean], axis=-1)
        return features.astype(np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]

        # Extract landmarks
        landmarks = self._extract_landmarks(video_path)

        if landmarks is None:
            # Return zero tensor if extraction fails
            features = np.zeros((self.max_seq_len, NUM_NODES, 5), dtype=np.float32)
            mask = np.zeros(self.max_seq_len, dtype=bool)
        else:
            # Normalize and convert to features
            landmarks = self._normalize_landmarks(landmarks)
            features = self._landmarks_to_features(landmarks)
            mask = np.ones(self.max_seq_len, dtype=bool)

        return {
            'features': torch.from_numpy(features),
            'mask': torch.from_numpy(mask),
            'label': torch.tensor(label, dtype=torch.long),
            'edge_index': torch.from_numpy(self.edge_index),
        }


def get_deepfake_dataloader(
    data_dir: str,
    edge_index: np.ndarray,
    batch_size: int = 32,
    max_seq_len: int = 90,
    num_workers: int = 0,
    cache_dir: Optional[str] = None,
    max_samples: Optional[int] = None,
    shuffle: bool = True,
) -> DataLoader:
    """Create dataloader for deepfake dataset."""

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

    dataset = DeepfakeDataset(
        real_dirs=real_dirs,
        fake_dirs=fake_dirs,
        edge_index=edge_index,
        max_seq_len=max_seq_len,
        cache_dir=cache_dir,
        max_samples=max_samples,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
