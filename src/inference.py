"""
Inference script for liveness detection using ST-GCN + EBM model.
Extracts landmarks from video and computes energy score.
"""

import argparse
import torch
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path
import sys
import pickle

sys.path.append(str(Path(__file__).parent.parent))

from src.model import LivenessEBM
from src.constants import ALL_LANDMARKS, NUM_NODES

# Path to face landmarker model
FACE_LANDMARKER_MODEL = Path(__file__).parent.parent / "models" / "face_landmarker.task"


class LandmarkExtractor:
    """Extract lip and chin landmarks from video using MediaPipe Tasks API."""

    def __init__(self):
        # Use new MediaPipe Tasks API
        base_options = python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_MODEL))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)

    def extract_from_video(self, video_path: str, target_frames: int = 64) -> tuple:
        """
        Extract landmarks from video.

        Returns:
            landmarks: (T, N, 2) array of normalized coordinates
            valid: bool indicating if extraction was successful
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}")
            return None, False

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        print(f"  Video: {total_frames} frames, {fps:.1f} FPS")

        all_landmarks = []
        frame_idx = 0
        frame_timestamp_ms = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Create MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Process with MediaPipe Tasks API (VIDEO mode requires timestamp)
            frame_timestamp_ms = int(frame_idx * 1000 / fps) if fps > 0 else frame_idx * 33
            results = self.face_landmarker.detect_for_video(mp_image, frame_timestamp_ms)

            if results.face_landmarks and len(results.face_landmarks) > 0:
                face_landmarks = results.face_landmarks[0]

                # Extract lip and chin landmarks
                frame_lm = []
                for idx in ALL_LANDMARKS:
                    lm = face_landmarks[idx]
                    frame_lm.append([lm.x, lm.y])

                all_landmarks.append(frame_lm)
            else:
                # Use previous frame's landmarks if face not detected
                if all_landmarks:
                    all_landmarks.append(all_landmarks[-1])

            frame_idx += 1

        cap.release()
        self.face_landmarker.close()

        if len(all_landmarks) < 10:
            print(f"  Warning: Only {len(all_landmarks)} frames with landmarks detected")
            return None, False

        landmarks = np.array(all_landmarks, dtype=np.float32)  # (T, N, 2)

        # Sample or pad to target_frames
        landmarks = self._adjust_temporal_length(landmarks, target_frames)

        print(f"  Extracted landmarks: {landmarks.shape}")
        return landmarks, True

    def _adjust_temporal_length(self, landmarks: np.ndarray, target_frames: int) -> np.ndarray:
        """Adjust temporal length to target_frames by sampling or padding."""
        T, N, C = landmarks.shape

        if T == target_frames:
            return landmarks
        elif T > target_frames:
            # Uniform sampling
            indices = np.linspace(0, T - 1, target_frames, dtype=int)
            return landmarks[indices]
        else:
            # Pad by repeating last frame
            pad_length = target_frames - T
            padding = np.tile(landmarks[-1:], (pad_length, 1, 1))
            return np.concatenate([landmarks, padding], axis=0)


def build_neighbor_map(edge_index: np.ndarray) -> dict:
    """Build neighbor map from edge index for theta computation"""
    neighbor_map = {i: [] for i in range(NUM_NODES)}
    for i, j in edge_index:
        neighbor_map[i].append(j)
        neighbor_map[j].append(i)
    return neighbor_map


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    Normalize landmarks:
    1. Translation: subtract anchor (0.7*lip_center + 0.3*chin_center)
    2. Scale: divide by lip width (61-291 distance)
    """
    from src.constants import LIP_40_INDICES, CHIN_CENTER_INDICES, IDX_61, IDX_291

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


def landmarks_to_features(landmarks: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    """
    Convert landmarks to features: [x, y, vx, vy, theta_mean]

    Args:
        landmarks: (T, N, 2) array
        edge_index: (E, 2) array of edges

    Returns:
        features: (T, N, 5) array [x, y, vx, vy, theta_mean]
    """
    T, N, _ = landmarks.shape

    # Coordinates
    x = landmarks[:, :, 0]  # (T, N)
    y = landmarks[:, :, 1]  # (T, N)

    # Compute velocities
    vx = np.zeros_like(x)
    vy = np.zeros_like(y)
    vx[1:] = x[1:] - x[:-1]
    vy[1:] = y[1:] - y[:-1]

    # Theta mean (edge-based direction angle averaged per node)
    neighbor_map = build_neighbor_map(edge_index)
    theta_mean = np.zeros((T, N), dtype=np.float32)

    for t in range(T):
        for i in range(N):
            neighbors = neighbor_map.get(i, [])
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


def load_metadata(data_dir: str = '/home/neuron/liveness_detection/data') -> dict:
    """Load metadata from metadata.pkl"""
    metadata_path = Path(data_dir) / 'metadata.pkl'
    if metadata_path.exists():
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        return metadata
    else:
        raise FileNotFoundError(f"metadata.pkl not found at {metadata_path}")


def run_inference(
    video_path: str,
    checkpoint_path: str,
    device: str = 'cuda',
    num_frames: int = 90,
    data_dir: str = '/home/neuron/liveness_detection/data'
) -> dict:
    """
    Run inference on a single video.

    Returns:
        dict with energy score and prediction
    """
    # Load metadata
    metadata = load_metadata(data_dir)
    edge_index = np.array(metadata['edge_index'])
    num_edges = len(edge_index)

    # Load model
    print(f"\nLoading model from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Get model config from checkpoint
    if 'config' in checkpoint:
        config = checkpoint['config']
        hidden_channels = config.get('hidden_channels', 128)
        num_blocks = config.get('num_blocks', 6)
        in_channels = config.get('in_channels', 5)
        temporal_kernel = config.get('temporal_kernel', 5)
        dropout = config.get('dropout', 0.1)
    else:
        hidden_channels = 128
        num_blocks = 6
        in_channels = 5
        temporal_kernel = 5
        dropout = 0.1

    model = LivenessEBM(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_nodes=NUM_NODES,
        num_edges=num_edges,
        num_blocks=num_blocks,
        temporal_kernel=temporal_kernel,
        dropout=dropout
    ).to(device)

    # Load weights
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    print(f"Model loaded: {hidden_channels} hidden channels, {num_blocks} blocks")

    # Extract landmarks
    print(f"\nProcessing video: {video_path}")
    extractor = LandmarkExtractor()
    landmarks, valid = extractor.extract_from_video(video_path, num_frames)

    if not valid:
        return {
            'video': video_path,
            'energy': None,
            'prediction': 'FAILED',
            'error': 'Could not extract landmarks'
        }

    # Normalize landmarks
    landmarks = normalize_landmarks(landmarks)

    # Convert to features (T, N, 5)
    features = landmarks_to_features(landmarks, edge_index)

    # Prepare tensors - model expects (B, T, N, C)
    # features is already (T, N, C), just add batch dim
    features_tensor = torch.from_numpy(features).unsqueeze(0).to(device)  # (1, T, N, 5)
    mask = torch.ones(1, num_frames, dtype=torch.bool, device=device)

    # Run inference
    with torch.no_grad():
        energy = model(features_tensor, mask)
        energy_value = energy.item()

    # Determine prediction based on energy threshold
    # Lower energy = more likely to be real
    # This threshold should be calibrated based on validation data
    threshold = 0.0  # Default threshold, should be tuned
    prediction = 'REAL' if energy_value < threshold else 'FAKE'

    return {
        'video': Path(video_path).name,
        'energy': energy_value,
        'prediction': prediction,
        'threshold': threshold
    }


def main():
    parser = argparse.ArgumentParser(description='Liveness Detection Inference')
    parser.add_argument('--video', type=str, nargs='+', required=True,
                        help='Path to video file(s)')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    parser.add_argument('--num_frames', type=int, default=90,
                        help='Number of frames to sample (default: 90, same as training)')
    parser.add_argument('--data_dir', type=str, default='/home/neuron/liveness_detection/data',
                        help='Path to data directory containing metadata.pkl')

    args = parser.parse_args()

    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'

    print("=" * 60)
    print("Liveness Detection Inference")
    print("=" * 60)

    results = []
    for video_path in args.video:
        result = run_inference(
            video_path=video_path,
            checkpoint_path=args.checkpoint,
            device=args.device,
            num_frames=args.num_frames,
            data_dir=args.data_dir
        )
        results.append(result)

    # Print results
    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)
    print(f"{'Video':<30} {'Energy':>15} {'Prediction':>12}")
    print("-" * 60)

    for r in results:
        if r['energy'] is not None:
            print(f"{r['video']:<30} {r['energy']:>15.4f} {r['prediction']:>12}")
        else:
            print(f"{r['video']:<30} {'N/A':>15} {r['prediction']:>12}")

    print("-" * 60)
    print("\nNote: Lower energy = more likely REAL")
    print("      Higher energy = more likely FAKE")
    print("      Threshold should be calibrated on validation data")


if __name__ == '__main__':
    main()
