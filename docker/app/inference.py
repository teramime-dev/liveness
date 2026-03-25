"""
Liveness Detection Inference
============================

ONNX 모델을 사용한 추론 로직
"""

import numpy as np
import onnxruntime as ort
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path
from typing import Dict, Optional, List
import logging

logger = logging.getLogger(__name__)

# 랜드마크 인덱스 정의 (입술 40개 + 턱 17개 = 57개)
LIP_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIP_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
CHIN = [152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67]

ALL_LANDMARKS = LIP_OUTER + LIP_INNER + CHIN  # 57개
NUM_NODES = len(ALL_LANDMARKS)


class LivenessDetector:
    """라이브니스 감지기"""

    def __init__(
        self,
        onnx_model_path: str,
        mediapipe_model_path: str,
        max_frames: int = 90
    ):
        """
        Args:
            onnx_model_path: ONNX 모델 경로
            mediapipe_model_path: MediaPipe face_landmarker.task 경로
            max_frames: 처리할 최대 프레임 수
        """
        self.max_frames = max_frames
        self.mediapipe_model_path = mediapipe_model_path

        # ONNX Runtime 세션 생성
        logger.info(f"Loading ONNX model: {onnx_model_path}")
        self.session = ort.InferenceSession(
            onnx_model_path,
            providers=['CPUExecutionProvider']
        )

        # 입출력 이름 확인
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]
        logger.info(f"Model inputs: {self.input_names}")
        logger.info(f"Model outputs: {self.output_names}")

    def _create_landmarker(self):
        """MediaPipe FaceLandmarker 생성"""
        base_options = python.BaseOptions(model_asset_path=self.mediapipe_model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
        )
        return vision.FaceLandmarker.create_from_options(options)

    def extract_landmarks(self, video_path: str) -> Optional[np.ndarray]:
        """
        비디오에서 랜드마크 추출

        Args:
            video_path: 비디오 파일 경로

        Returns:
            landmarks: (T, 57, 2) 배열 또는 None
        """
        landmarker = self._create_landmarker()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return None

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Video: {total_frames} frames, {fps:.1f} FPS")

        all_landmarks = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(frame_idx * 1000 / fps)

            # 랜드마크 감지
            results = landmarker.detect_for_video(mp_image, timestamp_ms)

            if results.face_landmarks and len(results.face_landmarks) > 0:
                face_lm = results.face_landmarks[0]
                lm = [[face_lm[idx].x, face_lm[idx].y] for idx in ALL_LANDMARKS]
                all_landmarks.append(lm)
            elif all_landmarks:
                # 이전 프레임 랜드마크 사용
                all_landmarks.append(all_landmarks[-1])

            frame_idx += 1

        cap.release()
        landmarker.close()

        if len(all_landmarks) < 10:
            logger.warning(f"Only {len(all_landmarks)} frames with landmarks")
            return None

        landmarks = np.array(all_landmarks, dtype=np.float32)

        # 프레임 수 조정
        T = len(landmarks)
        if T > self.max_frames:
            indices = np.linspace(0, T - 1, self.max_frames, dtype=int)
            landmarks = landmarks[indices]
        elif T < self.max_frames:
            pad = np.tile(landmarks[-1:], (self.max_frames - T, 1, 1))
            landmarks = np.concatenate([landmarks, pad], axis=0)

        logger.info(f"Landmarks shape: {landmarks.shape}")
        return landmarks

    def compute_features(self, landmarks: np.ndarray) -> np.ndarray:
        """
        랜드마크에서 특성 계산

        Args:
            landmarks: (T, N, 2) 배열

        Returns:
            features: (T, N, 5) 배열 [x, y, vx, vy, theta]
        """
        T, N, _ = landmarks.shape

        # 좌표
        xy = landmarks[:, :, :2]

        # 속도 (프레임 간 차이)
        velocity = np.zeros_like(xy)
        velocity[1:] = xy[1:] - xy[:-1]

        # theta (placeholder - 0으로 설정)
        theta = np.zeros((T, N, 1), dtype=np.float32)

        # 특성 결합: [x, y, vx, vy, theta]
        features = np.concatenate([xy, velocity, theta], axis=-1)
        return features.astype(np.float32)

    def predict(self, video_path: str) -> Dict:
        """
        비디오 분석 및 예측

        Args:
            video_path: 비디오 파일 경로

        Returns:
            dict with prediction, energy, confidence
        """
        # 1. 랜드마크 추출
        landmarks = self.extract_landmarks(video_path)

        if landmarks is None:
            return {
                "error": "No face detected or insufficient frames",
                "code": "FACE_NOT_FOUND"
            }

        # 2. 특성 계산
        features = self.compute_features(landmarks)

        # 3. 텐서 준비
        features_tensor = features[np.newaxis, ...]  # (1, 90, 57, 5)
        mask_tensor = np.ones((1, self.max_frames), dtype=np.float32)

        # 4. ONNX 추론
        outputs = self.session.run(
            self.output_names,
            {
                self.input_names[0]: features_tensor,
                self.input_names[1]: mask_tensor
            }
        )

        energy = float(outputs[0][0])

        # 5. 판정
        prediction = "REAL" if energy < 0 else "FAKE"

        # 6. 신뢰도 계산 (sigmoid 기반)
        confidence = 1 / (1 + np.exp(-abs(energy)))

        return {
            "prediction": prediction,
            "energy": energy,
            "confidence": float(confidence)
        }
