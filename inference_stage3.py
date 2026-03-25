#!/usr/bin/env python3
"""
Stage 3 Inference - Real vs Fake Detection
"""

import argparse
import torch
import numpy as np
import cv2
import mediapipe as mp
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from src.v2.model import MultiHeadLivenessEBM
from src.constants import ALL_LANDMARKS, NUM_NODES

FACE_LANDMARKER_MODEL = Path(__file__).parent / "models" / "face_landmarker.task"


def extract_landmarks(video_path: str, max_frames: int = 90):
    """Extract landmarks from video using MediaPipe."""
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    base_options = python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_MODEL))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Video: {total_frames} frames, {fps:.1f} FPS, {frame_width}x{frame_height}")

    all_landmarks = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(frame_idx * 1000 / fps)

        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        if results.face_landmarks and len(results.face_landmarks) > 0:
            face_lm = results.face_landmarks[0]
            # Convert normalized (0-1) to pixel coordinates (training data format)
            lm = [[face_lm[idx].x * frame_width, face_lm[idx].y * frame_height] for idx in ALL_LANDMARKS]
            all_landmarks.append(lm)
        elif all_landmarks:
            all_landmarks.append(all_landmarks[-1])

        frame_idx += 1

    cap.release()
    landmarker.close()

    if len(all_landmarks) < 10:
        print(f"  Warning: Only {len(all_landmarks)} frames detected")
        return None

    landmarks = np.array(all_landmarks, dtype=np.float32)

    # Adjust to max_frames
    T = len(landmarks)
    if T > max_frames:
        indices = np.linspace(0, T - 1, max_frames, dtype=int)
        landmarks = landmarks[indices]
    elif T < max_frames:
        pad = np.tile(landmarks[-1:], (max_frames - T, 1, 1))
        landmarks = np.concatenate([landmarks, pad], axis=0)

    print(f"  Landmarks shape: {landmarks.shape}")
    return landmarks


def compute_features(landmarks: np.ndarray) -> np.ndarray:
    """Compute features: [x, y, vx, vy, theta]."""
    T, N, _ = landmarks.shape

    xy = landmarks[:, :, :2]

    # Velocity
    velocity = np.zeros_like(xy)
    velocity[1:] = xy[1:] - xy[:-1]

    # Theta (placeholder)
    theta = np.zeros((T, N, 1), dtype=np.float32)

    features = np.concatenate([xy, velocity, theta], axis=-1)
    return features.astype(np.float32)


def run_inference(video_path: str, checkpoint_path: str, device: str = 'cuda'):
    """Run inference on a video."""

    # Load model
    print(f"\nLoading model: {checkpoint_path}")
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
    model.eval()

    # Extract landmarks
    print(f"\nProcessing: {video_path}")
    landmarks = extract_landmarks(video_path, max_frames=90)

    if landmarks is None:
        return {'video': video_path, 'energy': None, 'prediction': 'FAILED'}

    # Compute features
    features = compute_features(landmarks)

    # Prepare tensors
    features_tensor = torch.from_numpy(features).unsqueeze(0).to(device)  # (1, T, N, 5)
    mask = torch.ones(1, 90, dtype=torch.float32, device=device)

    # Run inference
    with torch.no_grad():
        energy = model(features_tensor, mask)
        energy_value = energy.item()

    # Prediction: low energy = real, high energy = fake
    prediction = 'REAL' if energy_value < 0 else 'FAKE'
    confidence = abs(energy_value)

    return {
        'video': Path(video_path).name,
        'energy': energy_value,
        'prediction': prediction,
        'confidence': confidence,
    }


def main():
    parser = argparse.ArgumentParser(description='Stage 3 Inference')
    parser.add_argument('--video', type=str, required=True, help='Video path')
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoints/stage3_v2/best.pt',
                        help='Checkpoint path')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        args.device = 'cpu'

    print("=" * 60)
    print("Stage 3 Inference - Real vs Fake Detection")
    print("=" * 60)

    result = run_inference(args.video, args.checkpoint, args.device)

    print("\n" + "=" * 60)
    print("Result")
    print("=" * 60)
    if result['energy'] is not None:
        print(f"  Video:      {result['video']}")
        print(f"  Energy:     {result['energy']:.4f}")
        print(f"  Prediction: {result['prediction']}")
        print(f"  Confidence: {result['confidence']:.4f}")
    else:
        print(f"  Video: {result['video']}")
        print(f"  Status: FAILED")

    print("=" * 60)
    print("\nNote: Energy < 0 = REAL, Energy >= 0 = FAKE")


if __name__ == '__main__':
    main()
