# Liveness Detection Model - 배포 가이드

딥페이크/라이브니스 감지 ONNX 모델의 배포를 위한 기술 문서입니다.

---

## 1. 제공 파일

| 파일 | 크기 | 설명 |
|------|------|------|
| `model_stage3.onnx` | 3.84 MB | 라이브니스 판정 모델 |
| `face_landmarker.task` | ~4 MB | MediaPipe 얼굴 랜드마크 모델 |

> `face_landmarker.task`는 [Google MediaPipe](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)에서 다운로드 가능합니다.

---

## 2. 모델 개요

### 2.1 목적
- 입력된 비디오가 **실제 사람(REAL)**인지 **딥페이크(FAKE)**인지 판정

### 2.2 판정 기준
```
energy < 0  →  REAL (진짜)
energy > 0  →  FAKE (가짜)
|energy| 값이 클수록 확신도 높음
```

### 2.3 성능
- Test AUC: **0.9949**
- Validation AUC: **0.9958**

---

## 3. 전체 파이프라인

```
┌─────────────────────────────────────────────────────────────┐
│  1. 비디오 입력                                              │
│     - mp4, avi, mov 등                                      │
│     - 최소 10프레임 이상                                     │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  2. MediaPipe 랜드마크 추출                                  │
│     - face_landmarker.task 사용                             │
│     - 57개 랜드마크 (입술 40 + 턱 17)                        │
│     - 출력: (T, 57, 2) - 각 프레임의 x, y 좌표               │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  3. 프레임 수 조정 → 90프레임 고정                           │
│     - T > 90: 균등 간격으로 샘플링                           │
│     - T < 90: 마지막 프레임 반복 패딩                        │
│     - 출력: (90, 57, 2)                                     │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  4. Feature 계산                                            │
│     - x, y: 좌표 (그대로 사용)                               │
│     - vx, vy: 속도 (frame[t] - frame[t-1])                  │
│     - theta: 0으로 설정                                      │
│     - 출력: (90, 57, 5)                                     │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  5. ONNX 모델 추론                                          │
│     - 입력: features (1, 90, 57, 5), mask (1, 90)           │
│     - 출력: energy (스칼라)                                  │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  6. 결과 반환                                               │
│     - energy < 0 → REAL                                     │
│     - energy > 0 → FAKE                                     │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. ONNX 모델 상세

### 4.1 입력 (Inputs)

| 이름 | 형태 | 타입 | 설명 |
|------|------|------|------|
| `features` | `(batch, 90, 57, 5)` | float32 | 랜드마크 특성 |
| `mask` | `(batch, 90)` | float32 | 유효 프레임 마스크 (보통 전부 1.0) |

### 4.2 features 채널 구성 (5개)

| 인덱스 | 이름 | 설명 | 계산 방법 |
|--------|------|------|-----------|
| 0 | x | x 좌표 | MediaPipe 출력값 (0~1 정규화) |
| 1 | y | y 좌표 | MediaPipe 출력값 (0~1 정규화) |
| 2 | vx | x 속도 | `x[t] - x[t-1]` (첫 프레임은 0) |
| 3 | vy | y 속도 | `y[t] - y[t-1]` (첫 프레임은 0) |
| 4 | theta | 각도 | 0으로 설정 |

### 4.3 57개 랜드마크 인덱스

MediaPipe FaceMesh 기준 인덱스:

```python
# 입술 외곽 (20개)
LIP_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
             291, 409, 270, 269, 267, 0, 37, 39, 40, 185]

# 입술 내곽 (20개)
LIP_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
             308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

# 턱 (17개)
CHIN = [152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
        234, 127, 162, 21, 54, 103, 67]

# 전체 (57개) - 순서 중요!
ALL_LANDMARKS = LIP_OUTER + LIP_INNER + CHIN
```

### 4.4 출력 (Outputs)

| 이름 | 형태 | 타입 | 설명 |
|------|------|------|------|
| `energy` | `(batch,)` | float32 | 에너지 스코어 |

---

## 5. 구현 예시

### 5.1 Python (ONNX Runtime + MediaPipe)

```python
import numpy as np
import onnxruntime as ort
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 랜드마크 인덱스
LIP_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIP_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
CHIN = [152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67]
ALL_LANDMARKS = LIP_OUTER + LIP_INNER + CHIN

MAX_FRAMES = 90


def extract_landmarks(video_path: str, mediapipe_model_path: str) -> np.ndarray:
    """비디오에서 랜드마크 추출"""

    # MediaPipe 설정
    base_options = python.BaseOptions(model_asset_path=mediapipe_model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    # 비디오 읽기
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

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
            lm = [[face_lm[idx].x, face_lm[idx].y] for idx in ALL_LANDMARKS]
            all_landmarks.append(lm)
        elif all_landmarks:
            all_landmarks.append(all_landmarks[-1])  # 이전 프레임 사용

        frame_idx += 1

    cap.release()
    landmarker.close()

    if len(all_landmarks) < 10:
        raise ValueError("Not enough frames with face detected")

    landmarks = np.array(all_landmarks, dtype=np.float32)

    # 90프레임으로 조정
    T = len(landmarks)
    if T > MAX_FRAMES:
        indices = np.linspace(0, T - 1, MAX_FRAMES, dtype=int)
        landmarks = landmarks[indices]
    elif T < MAX_FRAMES:
        pad = np.tile(landmarks[-1:], (MAX_FRAMES - T, 1, 1))
        landmarks = np.concatenate([landmarks, pad], axis=0)

    return landmarks


def compute_features(landmarks: np.ndarray) -> np.ndarray:
    """랜드마크에서 features 계산"""
    T, N, _ = landmarks.shape

    # x, y 좌표
    xy = landmarks[:, :, :2]

    # 속도 계산
    velocity = np.zeros_like(xy)
    velocity[1:] = xy[1:] - xy[:-1]

    # theta (0으로 설정)
    theta = np.zeros((T, N, 1), dtype=np.float32)

    # [x, y, vx, vy, theta]
    features = np.concatenate([xy, velocity, theta], axis=-1)
    return features.astype(np.float32)


def predict(video_path: str, onnx_model_path: str, mediapipe_model_path: str) -> dict:
    """비디오 분석 및 예측"""

    # 1. 랜드마크 추출
    landmarks = extract_landmarks(video_path, mediapipe_model_path)

    # 2. Feature 계산
    features = compute_features(landmarks)

    # 3. ONNX 추론
    session = ort.InferenceSession(onnx_model_path)

    features_input = features[np.newaxis, ...]  # (1, 90, 57, 5)
    mask_input = np.ones((1, MAX_FRAMES), dtype=np.float32)

    outputs = session.run(None, {
        'features': features_input,
        'mask': mask_input
    })

    energy = float(outputs[0][0])

    # 4. 판정
    prediction = "REAL" if energy < 0 else "FAKE"
    confidence = 1 / (1 + np.exp(-abs(energy)))  # sigmoid

    return {
        "prediction": prediction,
        "energy": energy,
        "confidence": float(confidence)
    }


# 사용 예시
if __name__ == "__main__":
    result = predict(
        video_path="test_video.mp4",
        onnx_model_path="model_stage3.onnx",
        mediapipe_model_path="face_landmarker.task"
    )
    print(result)
    # {"prediction": "REAL", "energy": -2.34, "confidence": 0.91}
```

### 5.2 Docker 구성

#### Dockerfile
```dockerfile
FROM python:3.10-slim

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### requirements.txt
```
fastapi==0.109.0
uvicorn==0.27.0
python-multipart==0.0.6
onnxruntime==1.16.3
numpy==1.26.3
mediapipe==0.10.9
opencv-python-headless==4.9.0.80
```

#### docker-compose.yml
```yaml
version: '3.8'
services:
  liveness-api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
    environment:
      - MODEL_PATH=/app/models/model_stage3.onnx
      - MEDIAPIPE_MODEL=/app/models/face_landmarker.task
```

---

## 6. API 설계 권장

### 6.1 엔드포인트

#### POST /predict
```
Request:
  Content-Type: multipart/form-data
  Body: video (파일)

Response (성공):
{
  "prediction": "REAL",
  "energy": -2.3456,
  "confidence": 0.91,
  "processing_time_ms": 1234
}

Response (실패):
{
  "error": "No face detected",
  "code": "FACE_NOT_FOUND"
}
```

#### GET /health
```
Response:
{
  "status": "healthy",
  "model_loaded": true
}
```

### 6.2 에러 코드

| 코드 | 설명 |
|------|------|
| `FACE_NOT_FOUND` | 얼굴 감지 실패 |
| `INSUFFICIENT_FRAMES` | 프레임 수 부족 (최소 10프레임) |
| `INVALID_FORMAT` | 지원하지 않는 파일 형식 |
| `INTERNAL_ERROR` | 서버 내부 오류 |

---

## 7. 성능 참고

| 항목 | 값 |
|------|-----|
| 모델 크기 | 3.84 MB |
| 추론 시간 (CPU) | ~50ms |
| 전체 처리 시간 | 1~3초 (비디오 길이에 따라) |
| 권장 메모리 | 512MB 이상 |

---

## 8. 주의사항

1. **랜드마크 순서**: `ALL_LANDMARKS` 배열의 순서를 정확히 지켜야 함
2. **프레임 수**: 반드시 90프레임으로 맞춰야 함
3. **좌표 정규화**: MediaPipe 출력값 (0~1) 그대로 사용
4. **mask**: 유효 프레임은 1.0, 패딩된 프레임도 1.0 사용 가능
5. **얼굴 1개**: 다중 얼굴은 첫 번째만 사용

---

## 9. 문의

모델 관련 문의사항이 있으면 연락 바랍니다.
