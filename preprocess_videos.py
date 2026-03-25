#!/usr/bin/env python3
"""
Video Preprocessing for Fine-tuning
- Extract landmarks from videos
- Save as .npz format compatible with training
"""

import numpy as np
import cv2
import mediapipe as mp
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from src.constants import ALL_LANDMARKS

FACE_LANDMARKER_MODEL = Path(__file__).parent / "models" / "face_landmarker.task"

# Edge index (고정값 - 기존 데이터에서 추출)
EDGE_INDEX = np.array([
    [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8], [8, 9], [9, 10],
    [10, 11], [11, 12], [12, 13], [13, 14], [14, 15], [15, 16], [16, 17], [17, 18], [18, 19], [19, 0],
    [20, 21], [21, 22], [22, 23], [23, 24], [24, 25], [25, 26], [26, 27], [27, 28], [28, 29], [29, 30],
    [30, 31], [31, 32], [32, 33], [33, 34], [34, 35], [35, 36], [36, 37], [37, 38], [38, 39], [39, 20],
    [0, 20], [5, 25], [10, 30], [15, 35],
    [40, 41], [41, 42], [42, 43], [43, 44],
    [45, 46], [46, 47], [47, 48], [48, 49], [49, 50],
    [51, 52], [52, 53], [53, 54], [54, 55], [55, 56],
    [40, 45], [44, 51],
    [0, 40], [10, 44], [20, 40], [30, 44],
    [45, 46], [51, 52],
], dtype=np.int32)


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
            lm = [[face_lm[idx].x * frame_width, face_lm[idx].y * frame_height, face_lm[idx].z * frame_width] for idx in ALL_LANDMARKS]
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


def preprocess_videos(video_paths: list, output_dir: str, label: str = "fake"):
    """Preprocess multiple videos and save as .npz files."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # edge_index 로드 (기존 데이터에서)
    import glob
    existing = glob.glob('/home/work/.object_storage/kdm/liveness_detection/stage3_data/landmarks/fake/**/*.npz', recursive=True)
    if existing:
        edge_index = np.load(existing[0])['edge_index']
    else:
        edge_index = EDGE_INDEX

    print(f"\nProcessing {len(video_paths)} videos...")
    print(f"Output: {output_dir}")
    print(f"Label: {label}")
    print("=" * 60)

    success = 0
    for video_path in video_paths:
        video_path = Path(video_path)
        print(f"\nProcessing: {video_path.name}")

        landmarks = extract_landmarks(str(video_path))

        if landmarks is not None:
            # Save as .npz
            output_file = output_path / f"{video_path.stem}.npz"
            np.savez(
                output_file,
                landmarks=landmarks,
                edge_index=edge_index,
            )
            print(f"  Saved: {output_file}")
            success += 1
        else:
            print(f"  Failed: {video_path.name}")

    print("=" * 60)
    print(f"Successfully processed: {success}/{len(video_paths)}")
    return success


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--videos', nargs='+', required=True, help='Video paths')
    parser.add_argument('--output', type=str, required=True, help='Output directory')
    parser.add_argument('--label', type=str, default='fake', choices=['real', 'fake'])
    args = parser.parse_args()

    preprocess_videos(args.videos, args.output, args.label)
