#!/usr/bin/env python3
"""
Preprocess deepfake videos in parallel using multiprocessing.
"""

import os
import sys
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from multiprocessing import Pool, cpu_count
import argparse

sys.path.insert(0, str(Path(__file__).parent))
from src.constants import ALL_LANDMARKS, NUM_NODES

# Global landmarker for each worker
_landmarker = None
_max_seq_len = 90


def init_worker(model_path, max_seq_len):
    """Initialize landmarker for each worker process."""
    global _landmarker, _max_seq_len
    _max_seq_len = max_seq_len

    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
    )
    _landmarker = vision.FaceLandmarker.create_from_options(options)


def process_video(args):
    """Process a single video (worker function)."""
    video_path, cache_path = args
    global _landmarker, _max_seq_len

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return (video_path, False, "Cannot open video")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames < 10:
            cap.release()
            return (video_path, False, "Too few frames")

        # Sample frames uniformly
        if total_frames > _max_seq_len:
            frame_indices = np.linspace(0, total_frames - 1, _max_seq_len, dtype=int)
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
                    results = _landmarker.detect(mp_image)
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
            return (video_path, False, "Not enough landmarks")

        landmarks = np.array(all_landmarks, dtype=np.float32)

        # Pad to max_seq_len
        if len(landmarks) < _max_seq_len:
            pad_len = _max_seq_len - len(landmarks)
            padding = np.tile(landmarks[-1:], (pad_len, 1, 1))
            landmarks = np.concatenate([landmarks, padding], axis=0)

        np.save(cache_path, landmarks)
        return (video_path, True, "OK")

    except Exception as e:
        return (video_path, False, str(e))


def find_videos(directory: str):
    """Find all mp4 files recursively."""
    videos = []
    for root, dirs, files in os.walk(directory):
        for f in files:
            if f.endswith('.mp4'):
                videos.append(os.path.join(root, f))
    return sorted(videos)


def get_cache_path(video_path: str, cache_dir: Path) -> Path:
    """Get cache file path for a video."""
    import hashlib
    video_hash = hashlib.md5(video_path.encode()).hexdigest()[:10]
    return cache_dir / f"{video_hash}.npy"


def main():
    parser = argparse.ArgumentParser(description='Preprocess deepfake videos in parallel')
    parser.add_argument('--deepfake_dir', type=str,
                        default='/home/work/003.딥페이크/1.Training')
    parser.add_argument('--cache_dir', type=str,
                        default='/home/work/deepfake_cache')
    parser.add_argument('--max_seq_len', type=int, default=90)
    parser.add_argument('--num_workers', type=int, default=8,
                        help='Number of parallel workers')
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(__file__).parent / "models" / "face_landmarker.task"

    # Find all videos
    real_dirs = [
        os.path.join(args.deepfake_dir, '원천데이터', 'train_원본', '원본1'),
        os.path.join(args.deepfake_dir, '원천데이터', 'train_원본', '원본10'),
    ]
    fake_dirs = [
        os.path.join(args.deepfake_dir, '원천데이터', 'train_변조', 'fsgan5'),
        os.path.join(args.deepfake_dir, '원천데이터', 'train_변조', 'fo4'),
        os.path.join(args.deepfake_dir, '원천데이터', 'train_변조', 'dfl3'),
        os.path.join(args.deepfake_dir, '원천데이터', 'train_변조', 'dffs2'),
    ]

    all_videos = []
    print("Scanning for videos...")

    for d in real_dirs:
        if os.path.exists(d):
            videos = find_videos(d)
            print(f"  {d}: {len(videos)} videos")
            all_videos.extend(videos)

    for d in fake_dirs:
        if os.path.exists(d):
            videos = find_videos(d)
            print(f"  {d}: {len(videos)} videos")
            all_videos.extend(videos)

    print(f"\nTotal: {len(all_videos)} videos")

    # Check already cached
    to_process = []
    for video_path in all_videos:
        cache_path = get_cache_path(video_path, cache_dir)
        if not cache_path.exists():
            to_process.append((video_path, str(cache_path)))

    cached = len(all_videos) - len(to_process)
    print(f"Already cached: {cached}")
    print(f"To process: {len(to_process)}")

    if len(to_process) == 0:
        print("All videos already cached!")
        return

    # Process in parallel
    num_workers = min(args.num_workers, cpu_count())
    print(f"\nUsing {num_workers} workers...")

    success = 0
    failed = 0

    with Pool(
        processes=num_workers,
        initializer=init_worker,
        initargs=(model_path, args.max_seq_len)
    ) as pool:
        results = list(tqdm(
            pool.imap_unordered(process_video, to_process),
            total=len(to_process),
            desc="Extracting landmarks"
        ))

    for video_path, ok, msg in results:
        if ok:
            success += 1
        else:
            failed += 1

    print(f"\n=== Done ===")
    print(f"Success: {success}")
    print(f"Failed: {failed}")
    print(f"Cache dir: {cache_dir}")
    print(f"Total cached files: {len(list(cache_dir.glob('*.npy')))}")


if __name__ == '__main__':
    main()
