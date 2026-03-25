# Liveness Detection 4.0 - EBM 기반 딥페이크 탐지

**landmark(57) → ST-GCN(+edge-importance) → EBM energy → score**

---

## 개요

- **입력**: 얼굴 비디오에서 입술+턱(하안면) motion (MediaPipe FaceMesh landmark)
- **목적**: real manifold(정상 운동학)의 energy landscape를 학습해 딥페이크/스푸핑 탐지
- **핵심 전략**:
    1. **Stage 1 (Warmup)**: real 주변 near-negative로 representation 안정화
    2. **Stage 2 (Contrastive)**: Prior-guided Langevin으로 real manifold 형성
    3. **Stage 3 (Deepfake)**: 실제 딥페이크 데이터로 EBM fine-tuning

---

## 환경 설정

```bash
# 가상환경 생성
python -m venv venv
source venv/bin/activate

# 패키지 설치
pip install torch torchvision torchaudio
pip install opencv-python mediapipe tensorboard tqdm pandas scikit-learn
```

---

## 프로젝트 구조

```
liveness_detection_4.0/
├── src/
│   ├── constants.py          # 57노드/68엣지 정의
│   ├── model.py              # V1 ST-GCN + EBM 모델
│   ├── dataset.py            # Stage 1,2 데이터셋
│   ├── dataset_deepfake.py   # Stage 3 데이터셋
│   ├── dataset_deepfake_fast.py  # Stage 3 빠른 버전 (메모리 로드)
│   ├── train_warmup.py       # Stage 1 학습
│   ├── train_stage2.py       # Stage 2 V1 학습
│   ├── train_stage2_v2.py    # Stage 2 V2 학습 (멀티헤드)
│   ├── train_stage3.py       # Stage 3 학습
│   ├── train_stage3_fast.py  # Stage 3 빠른 버전
│   ├── langevin.py           # Prior-guided Langevin 샘플러
│   ├── inference.py          # 추론
│   └── v2/
│       ├── model.py          # V2 멀티헤드 모델
│       └── trainer.py        # V2 트레이너
├── preprocess_deepfake_parallel.py  # 딥페이크 전처리 (병렬)
├── checkpoints/              # 체크포인트 저장
├── logs/                     # 학습 로그
└── models/
    └── face_landmarker.task  # MediaPipe 모델
```

---

## 랜드마크 정의 (57 nodes / 68 edges)

### 노드 (57개)
- **LIP_40** (40개): 입술 외곽/내곽
- **CHIN** (17개): 턱 중앙/좌/우

### 엣지 (68개)
| 그룹 | 개수 | 설명 |
|------|------|------|
| CHIN_EDGES | 16 | 턱 연결 |
| LIP_OUTER_EDGES | 20 | 입술 외곽 |
| LIP_INNER_EDGES | 20 | 입술 내곽 |
| LIP_CORNER_EDGES | 2 | 입꼬리 |
| CHIN_LIP_EDGES | 5 | 턱-입술 연결 (핵심) |
| LIP_OUTER_INNER_EDGES | 5 | 외곽-내곽 연결 |

---

## 입력 피처

각 프레임에서 57개 노드에 대해 5차원 피처 추출:

```python
features = [x, y, vx, vy, theta_mean]  # (T, 57, 5)
```

- `x, y`: 정규화된 좌표
- `vx, vy`: 속도 (프레임 간 차이)
- `theta_mean`: 이웃 노드들과의 평균 각도

---

## 학습 파이프라인

### Stage 1: Warmup

```bash
python src/train_warmup.py \
    --data_dir /path/to/aihub_landmarks \
    --batch_size 256 \
    --epochs 10
```

- **목표**: near-negative로 초기 representation 안정화
- **손실**: Hinge loss `max(0, margin + E(real) - E(near_neg))`
- **출력**: `checkpoints/warmup_best.pt`

### Stage 2: Contrastive (Prior-guided Langevin)

```bash
# V1 모델
python src/train_stage2.py \
    --data_dir /path/to/aihub_landmarks \
    --warmup_ckpt checkpoints/warmup_best.pt \
    --batch_size 256 \
    --epochs 100

# V2 모델 (멀티헤드)
python src/train_stage2_v2.py \
    --data_dir /path/to/aihub_landmarks \
    --warmup_ckpt checkpoints/warmup_best.pt \
    --batch_size 256 \
    --epochs 100
```

- **목표**: Langevin dynamics로 모델 샘플 생성, real manifold 형성
- **Prior**: 엣지 거리 기반 E_local로 샘플링 제약
- **손실**: `E(real) - E(langevin_negative)`
- **출력**: `checkpoints/v1/stage2_best.pt` 또는 `checkpoints/stage2_v2_best.pt`

### Stage 3: Deepfake Fine-tuning

```bash
# 1. 딥페이크 데이터 전처리 (랜드마크 추출)
python preprocess_deepfake_parallel.py \
    --deepfake_dir /path/to/deepfake_data \
    --cache_dir /path/to/cache \
    --num_workers 32

# 2. Stage 3 학습
python src/train_stage3_fast.py \
    --deepfake_dir /path/to/deepfake_data \
    --cache_dir /path/to/cache \
    --metadata_path /path/to/metadata.pkl \
    --checkpoint checkpoints/v1/stage2_latest.pt \
    --batch_size 256 \
    --num_workers 16 \
    --epochs 30
```

- **목표**: 실제 딥페이크 데이터로 real/fake 구분 학습
- **데이터**: Real 영상 → 낮은 에너지, Fake 영상 → 높은 에너지
- **손실**: Hinge loss `max(0, margin + E(real) - E(fake))`
- **출력**: `checkpoints/stage3_fast_best.pt`

---

## 모델 구조

### V1: LivenessEBM (825,889 params)
- ST-GCN Encoder (8 blocks)
- Mean + Max Pooling
- Energy Head (MLP → scalar)

### V2: MultiHeadLivenessEBM (964,196 params)
- ST-GCN Encoder (8 blocks)
- 4개 전문화된 헤드:
  - General Head
  - Temporal Head (시간 패턴)
  - Spatial Head (공간 패턴)
  - Frequency Head (주파수 패턴)

---

## 추론

```python
from src.inference import LivenessInference

# 모델 로드
model = LivenessInference(
    checkpoint_path='checkpoints/stage3_fast_best.pt',
    data_dir='/path/to/metadata'
)

# 비디오 추론
energy, is_real = model.predict_video('video.mp4', threshold=-5.0)
print(f"Energy: {energy:.2f}, Real: {is_real}")
```

- `E < threshold`: Real
- `E >= threshold`: Fake/Spoof

---

## 핵심 개념

### EBM (Energy-Based Model)
- Real 샘플: 낮은 에너지
- Fake/Spoof 샘플: 높은 에너지
- 학습: 에너지 차이 극대화

### Prior-guided Langevin Dynamics
```
x ← x - η∇(E_model(x) + λE_local(x)) + √(2η)ε
```
- `E_model`: 학습 중인 모델의 에너지
- `E_local`: 엣지 거리 기반 Prior (립-턱 구조 유지)
- 결과: "겉은 정상이지만 에너지가 높은" hard negative 생성

### CHIN_LIP_EDGES의 중요성
- 5개 엣지가 입술-턱 협응(coordinated motion)을 직접 관찰
- 딥페이크는 이 협응이 깨지는 경우가 많음
- ST-GCN의 edge-importance로 자동 학습

---

## 데이터셋

### AI Hub 입술 인식 데이터
- Stage 1, 2 학습에 사용
- Real 영상만 사용 (self-supervised)

### 딥페이크 데이터
- Stage 3 학습에 사용
- Real: 원본 영상
- Fake: FSGAN, FaceSwap, DeepFaceLab, DFFS 등

---

## 로그 및 모니터링

```bash
# TensorBoard
tensorboard --logdir runs --port 6006

# 학습 로그 확인
tail -f logs/stage3_fast.log
```

---

## 참고

- MediaPipe FaceMesh: 468 landmarks → 57 subset 사용
- ST-GCN: Spatial Temporal Graph Convolutional Network
- EBM: Energy-Based Model for anomaly detection

---

## Git 규칙

### 브랜치 구조

```
main (프로덕션) ← 관리자만 머지
 └── develop (개발) ← 모든 PR은 여기로
      ├── feat/기능명
      ├── fix/버그명
      └── chore/작업명
```

### 규칙

1. `main`, `develop`에 직접 push 금지
2. `develop`에서 feature 브랜치 생성
3. 작업 완료 → `develop`에 PR
4. 1명 이상 리뷰 후 머지
5. `develop` → `main`은 관리자만 머지

### 브랜치 네이밍

| 접두사 | 용도 | 예시 |
|--------|------|------|
| `feat/` | 새 기능 | `feat/login-api` |
| `fix/` | 버그 수정 | `fix/auth-timeout` |
| `chore/` | 기타 작업 | `chore/update-deps` |

### 커밋 메시지

```
feat: 새 기능 추가
fix: 버그 수정
refactor: 코드 리팩터링
docs: 문서 수정
test: 테스트 추가
chore: 기타 작업
```

### 작업 흐름

```bash
git checkout develop
git pull
git checkout -b feat/기능명
# 작업 + 커밋
git push -u origin feat/기능명
# GitHub에서 develop으로 PR 생성 → 리뷰 → 머지
```
