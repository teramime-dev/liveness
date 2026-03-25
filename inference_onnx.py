#!/usr/bin/env python3
"""
ONNX Inference - Real vs Fake Detection
"""

import numpy as np
import cv2
import mediapipe as mp
from pathlib import Path
import onnxruntime as ort

from src.constants import ALL_LANDMARKS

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
            # Convert to pixel coordinates (training data format)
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

    T = len(landmarks)
    if T > max_frames:
        indices = np.linspace(0, T - 1, max_frames, dtype=int)
        landmarks = landmarks[indices]
    elif T < max_frames:
        pad = np.tile(landmarks[-1:], (max_frames - T, 1, 1))
        landmarks = np.concatenate([landmarks, pad], axis=0)

    return landmarks


def compute_features(landmarks: np.ndarray) -> np.ndarray:
    """Compute features: [x, y, vx, vy, theta]."""
    T, N, _ = landmarks.shape

    xy = landmarks[:, :, :2]

    velocity = np.zeros_like(xy)
    velocity[1:] = xy[1:] - xy[:-1]

    theta = np.zeros((T, N, 1), dtype=np.float32)

    features = np.concatenate([xy, velocity, theta], axis=-1)
    return features.astype(np.float32)


def run_onnx_inference(video_path: str, onnx_path: str):
    """Run inference using ONNX model."""

    print(f"\nLoading ONNX model: {onnx_path}")
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    # Get input/output names
    input_names = [inp.name for inp in session.get_inputs()]
    output_names = [out.name for out in session.get_outputs()]
    print(f"  Inputs: {input_names}")
    print(f"  Outputs: {output_names}")

    print(f"\nProcessing: {video_path}")
    landmarks = extract_landmarks(video_path, max_frames=90)

    if landmarks is None:
        return {'video': video_path, 'energy': None, 'prediction': 'FAILED'}

    features = compute_features(landmarks)
    features = features[np.newaxis, ...]  # (1, 90, 57, 5)
    mask = np.ones((1, 90), dtype=np.float32)

    # Run inference
    outputs = session.run(output_names, {
        'features': features,
        'mask': mask,
    })

    energy_value = outputs[0][0]
    prediction = 'REAL' if energy_value < 0 else 'FAKE'

    return {
        'video': Path(video_path).name,
        'energy': float(energy_value),
        'prediction': prediction,
    }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, required=True)
    parser.add_argument('--onnx', type=str, default='model_stage3.onnx')
    args = parser.parse_args()

    result = run_onnx_inference(args.video, args.onnx)

    print("\n" + "=" * 60)
    print("Result (ONNX)")
    print("=" * 60)
    if result['energy'] is not None:
        print(f"  Video:      {result['video']}")
        print(f"  Energy:     {result['energy']:.4f}")
        print(f"  Prediction: {result['prediction']}")
    print("=" * 60)
