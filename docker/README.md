# Liveness Detection API - Docker 배포 가이드

딥페이크/라이브니스 감지 모델을 Docker로 배포하는 가이드입니다.

## 개요

| 항목 | 값 |
|------|-----|
| 모델 | `model_stage3.onnx` (3.84 MB) |
| 입력 | 비디오 파일 (mp4, avi, mov 등) |
| 출력 | `REAL` 또는 `FAKE` + 신뢰도 |
| 프레임워크 | FastAPI + ONNX Runtime + MediaPipe |

## 파이프라인

```
비디오 업로드 → MediaPipe 랜드마크 추출 → Feature 계산 → ONNX 추론 → 결과 반환
```

## 파일 구조

```
docker/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── app/
│   ├── main.py              # FastAPI 앱
│   ├── inference.py         # 추론 로직
│   └── feature_extractor.py # 특성 추출
├── models/
│   ├── model_stage3.onnx    # ONNX 모델
│   └── face_landmarker.task # MediaPipe 모델
└── README.md
```

## 빠른 시작

```bash
# 1. 빌드
docker-compose build

# 2. 실행
docker-compose up -d

# 3. 테스트
curl -X POST "http://localhost:8000/predict" \
  -F "video=@test_video.mp4"
```

## API 명세

### POST /predict

비디오 파일을 분석하여 Real/Fake 판정

**Request**
```
Content-Type: multipart/form-data

video: 비디오 파일 (필수)
```

**Response**
```json
{
  "prediction": "REAL",
  "energy": -2.3456,
  "confidence": 0.89,
  "processing_time_ms": 1234
}
```

| 필드 | 타입 | 설명 |
|------|------|------|
| prediction | string | `REAL` 또는 `FAKE` |
| energy | float | 에너지 값 (음수=Real, 양수=Fake) |
| confidence | float | 신뢰도 (0~1, 선택적) |
| processing_time_ms | int | 처리 시간 (밀리초) |

**에러 응답**
```json
{
  "error": "No face detected",
  "code": "FACE_NOT_FOUND"
}
```

### GET /health

서버 상태 확인

**Response**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "version": "1.0.0"
}
```

## 모델 입출력 상세

### 입력 (ONNX 모델)

| 이름 | 형태 | 타입 | 설명 |
|------|------|------|------|
| features | (1, 90, 57, 5) | float32 | 랜드마크 특성 |
| mask | (1, 90) | float32 | 유효 프레임 마스크 |

**features 채널 (5개)**
- `x`: 랜드마크 x 좌표 (정규화)
- `y`: 랜드마크 y 좌표 (정규화)
- `vx`: x 방향 속도
- `vy`: y 방향 속도
- `theta`: 방향 각도

**57개 노드**
- 입술: 40개 랜드마크
- 턱: 17개 랜드마크

### 출력

| 이름 | 형태 | 타입 | 설명 |
|------|------|------|------|
| energy | (1,) | float32 | 에너지 스코어 |

**판정 기준**
- `energy < 0` → **REAL** (진짜)
- `energy > 0` → **FAKE** (가짜)
- `|energy|` 값이 클수록 확신도 높음

## 환경 변수

| 변수 | 기본값 | 설명 |
|------|--------|------|
| `MODEL_PATH` | `/app/models/model_stage3.onnx` | ONNX 모델 경로 |
| `MEDIAPIPE_MODEL` | `/app/models/face_landmarker.task` | MediaPipe 모델 경로 |
| `MAX_FRAMES` | `90` | 처리할 최대 프레임 수 |
| `PORT` | `8000` | 서버 포트 |
| `WORKERS` | `1` | Uvicorn 워커 수 |
| `LOG_LEVEL` | `info` | 로그 레벨 |

## 성능

| 항목 | 값 |
|------|-----|
| 모델 크기 | 3.84 MB |
| 추론 시간 (CPU) | ~50ms |
| 전체 처리 시간 | ~1-3초 (비디오 길이에 따라 다름) |
| 메모리 사용량 | ~500MB |

## 제한사항

- 입력 비디오: 최소 10프레임 이상
- 얼굴: 1개만 감지 (다중 얼굴 미지원)
- 지원 포맷: mp4, avi, mov, webm
- 최대 파일 크기: 50MB (설정 변경 가능)

## 트러블슈팅

### 얼굴이 감지되지 않음
```json
{"error": "No face detected", "code": "FACE_NOT_FOUND"}
```
- 비디오에 얼굴이 명확히 보이는지 확인
- 조명이 충분한지 확인
- 얼굴이 프레임 내에 있는지 확인

### 프레임 수 부족
```json
{"error": "Not enough frames", "code": "INSUFFICIENT_FRAMES"}
```
- 최소 10프레임 이상의 비디오 필요
- 비디오 길이: 최소 0.3초 이상 권장

### 메모리 부족
```
OOM (Out of Memory)
```
- Docker 메모리 제한 증가: `docker-compose.yml`에서 `mem_limit` 수정
- 동시 요청 수 제한

## NestJS 연동 예시

```typescript
// liveness.service.ts
import { HttpService } from '@nestjs/axios';
import { Injectable } from '@nestjs/common';
import * as FormData from 'form-data';

@Injectable()
export class LivenessService {
  constructor(private readonly httpService: HttpService) {}

  async checkLiveness(videoBuffer: Buffer, filename: string) {
    const formData = new FormData();
    formData.append('video', videoBuffer, { filename });

    const response = await this.httpService.axiosRef.post(
      'http://liveness-api:8000/predict',
      formData,
      { headers: formData.getHeaders() }
    );

    return response.data;
  }
}
```

```typescript
// liveness.controller.ts
@Post('check')
@UseInterceptors(FileInterceptor('video'))
async checkLiveness(@UploadedFile() video: Express.Multer.File) {
  const result = await this.livenessService.checkLiveness(
    video.buffer,
    video.originalname
  );

  return {
    isReal: result.prediction === 'REAL',
    confidence: result.confidence,
    energy: result.energy
  };
}
```

## 라이선스

내부 사용 전용
