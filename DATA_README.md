# Liveness Detection 4.0 — 데이터 및 학습 환경 문서

## 1. 프로젝트 개요

딥페이크 감지 기반 Liveness Detection 모델 개발. 원본 영상과 변조(딥페이크) 영상을 구분하여 생체 인증의 보안성을 강화한다.

---

## 2. 사용 데이터

### 2.1 AIHub 딥페이크 데이터 (003.딥페이크)

| 항목 | 내용 |
|---|---|
| **경로** | `/home/work/.object_storage/liveness_detection_backup_20260121/deepfake_train/003.딥페이크/` |
| **용량** | 362GB |
| **구성** | Training 데이터 (원천데이터 + 라벨링데이터) |
| **파일 수** | 27,366개 |
| **원천데이터** | 원본 영상 + 변조 영상 (mp4, 1080p) |
| **변조 유형** | audio_driven (음성 기반 립싱크 딥페이크) 등 |
| **라벨링** | 메타데이터 CSV (변조영상/원본영상 training 메타데이터) |
| **출처** | AIHub 공개 데이터셋 "003.딥페이크 변조 영상" |

### 2.2 전처리된 랜드마크 데이터

| 항목 | 내용 |
|---|---|
| **경로** | `deepfake_train/data/landmarks/` |
| **용량** | 335MB |
| **형식** | 전처리된 랜드마크 좌표 |
| **메타데이터** | `data/metadata.json` — 440,961 clips, 57 landmarks, 68 edges |
| **메타데이터 (pkl)** | `data/metadata.pkl` — 학습용 메타정보 |

### 2.3 딥페이크 캐시

| 항목 | 내용 |
|---|---|
| **경로** | `deepfake_train/deepfake_cache/` |
| **용량** | 1.1GB |
| **형식** | npy (전처리된 프레임별 특징) |
| **용도** | 학습 시 빠른 로딩을 위한 캐시 |

### 2.4 Fine-tune 데이터

| 항목 | 내용 |
|---|---|
| **경로** | `liveness_detection_4.0/finetune_data/` |
| **용량** | 280KB |
| **구성** | fake/ 디렉토리 (딥페이크 샘플) |

---

## 3. 모델 체크포인트

| 체크포인트 | 경로 | 설명 |
|---|---|---|
| warmup_best.pt | `checkpoints/warmup_best.pt` | 워밍업 학습 best |
| stage3_v2 | `checkpoints/stage3_v2/` | Stage 3 v2 |
| stage3_v2_final | `checkpoints/stage3_v2_final/` | Stage 3 v2 최종 |
| stage3_v2_large | `checkpoints/stage3_v2_large/` | Stage 3 v2 대규모 |
| stage3_finetuned | `checkpoints/stage3_finetuned/` | Stage 3 fine-tuned |
| v2_curriculum | `checkpoints/v2_curriculum/` | Curriculum 학습 |
| model_stage3.pt | `model_stage3.pt` | 최종 PyTorch 모델 |
| model_stage3.onnx | `model_stage3.onnx` | ONNX 변환 모델 |

총 체크포인트 용량: **1.7GB**

---

## 4. 코드 구조

```
liveness_detection_4.0/
├── src/
│   ├── augmentation.py          # 데이터 augmentation
│   ├── constants.py             # 상수 정의
│   ├── dataset.py               # 기본 데이터셋
│   ├── dataset_deepfake.py      # 딥페이크 데이터셋
│   ├── evaluate.py              # 평가
│   ├── losses.py                # 손실 함수
│   ├── model.py                 # 모델 아키텍처
│   ├── model_stage3.py          # Stage 3 모델
│   ├── train.py                 # 기본 학습
│   └── train_stage3.py          # Stage 3 학습
├── docker/                      # Docker 배포
│   └── app/
│       ├── main.py              # FastAPI 서버
│       └── inference.py         # 추론 로직
├── configs/                     # 학습 설정
├── docs/                        # 문서
├── export_onnx.py               # ONNX 변환
├── export_onnx_dft.py           # 딥페이크 ONNX 변환
├── export_torchscript.py        # TorchScript 변환
├── finetune_stage3.py           # Stage 3 fine-tune
├── inference_onnx.py            # ONNX 추론
├── inference_stage3.py          # Stage 3 추론
├── preprocess_deepfake_parallel.py  # 병렬 전처리
├── preprocess_videos.py         # 영상 전처리
├── CHANGELOG.md
├── MODEL_DEPLOYMENT_GUIDE.md
└── README.md
```

---

## 5. 학습 환경

- **GPU**: NVIDIA H200 SXM (141GB HBM3e)
- **Framework**: PyTorch 2.7+
- **전처리**: MediaPipe FaceLandmarker
- **배포**: ONNX Runtime, Docker/FastAPI

---

## 6. 데이터 접근 (GitHub에 미포함)

아래 데이터는 용량 문제로 GitHub에 포함되지 않습니다. 서버의 object_storage에서 접근 가능합니다.

| 데이터 | 경로 | 용량 |
|---|---|---|
| AIHub 딥페이크 원본 | `.object_storage/liveness_detection_backup_20260121/deepfake_train/003.딥페이크/` | 362GB |
| 전처리 랜드마크 | `.object_storage/liveness_detection_backup_20260121/deepfake_train/data/` | 492MB |
| 딥페이크 캐시 | `.object_storage/liveness_detection_backup_20260121/deepfake_train/deepfake_cache/` | 1.1GB |
| 체크포인트 | `liveness_detection_4.0/checkpoints/` | 1.7GB |
| ONNX 모델 | `liveness_detection_4.0/model_stage3.onnx` | - |
