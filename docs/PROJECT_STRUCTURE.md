# Liveness Detection 4.0 - Project Structure

## Overview

ST-GCN 기반 Energy-Based Model(EBM)을 활용한 Liveness Detection 시스템입니다.
입술 랜드마크의 시공간적 패턴을 분석하여 실제 영상과 딥페이크 영상을 구분합니다.

## Training Pipeline

```
Stage 1 (Warmup)     →     Stage 2 (V2 EBM)     →     Stage 3 (Real vs Fake)
   ↓                           ↓                           ↓
기본 인코더 학습         Negative Sampling으로        실제 Fake 데이터로
(Contrastive Loss)      EBM 에너지 학습              Fine-tuning
```

---

## Directory Structure

```
liveness_detection/
├── checkpoints/                 # 학습된 모델 체크포인트
│   ├── warmup_best.pt          # Stage 1 완료 모델
│   └── v2/
│       ├── checkpoint_003.pt   # Stage 2 중간 체크포인트
│       └── best.pt             # Stage 2 최종 모델 (학습 완료 후)
│
├── configs/                     # 학습 설정 파일
│   ├── warmup.yaml             # Stage 1 설정
│   └── stage2.yaml             # Stage 2 설정
│
├── data/                        # 전처리된 학습 데이터
│   └── preprocessed/           # .npz 형식의 랜드마크 데이터
│
├── demo_data/                   # 데모/테스트용 샘플 데이터
│   ├── New_sample/             # 원본 샘플 영상
│   ├── New_sample.zip          # 샘플 데이터 압축본
│   ├── real_tmkim.MOV          # 테스트용 실제 영상
│   └── fake_tmkim.mp4          # 테스트용 딥페이크 영상
│
├── docs/                        # 문서
│   ├── PROJECT_STRUCTURE.md    # 이 문서
│   └── stage3_analysis_report.md
│
├── scripts/                     # 학습/분석 스크립트
│   ├── train_v2.py             # Stage 2 기본 학습
│   ├── train_v2_optimized.py   # Stage 2 최적화 학습 (현재 사용)
│   ├── train_stage3.py         # Stage 3 학습
│   ├── preprocess_stage3_data.py
│   ├── analyze_demo_valid.py
│   └── analyze_stage3_data.py
│
├── src/                         # 소스 코드
│   ├── model.py                # ST-GCN 인코더
│   ├── dataset.py              # 데이터셋 클래스
│   ├── augmentation.py         # 데이터 증강
│   ├── constants.py            # 상수 정의
│   ├── inference.py            # 추론
│   ├── train_warmup.py         # Stage 1 학습
│   ├── train_stage2.py         # Stage 2 학습 (기본)
│   ├── langevin.py             # Langevin Dynamics
│   └── v2/                     # V2 최적화 버전
│       ├── model.py            # MultiHeadLivenessEBM
│       ├── sampler.py          # DeepfakeAwareSampler
│       ├── sampler_fast.py     # FastDeepfakeSamplerV2 (Vectorized)
│       ├── trainer.py          # CurriculumTrainer
│       └── trainer_optimized.py
│
├── stage3_data/                 # Stage 3용 실제 딥페이크 데이터
│   ├── real/                   # 176,916 실제 클립
│   └── fake/                   # 141,160 딥페이크 클립
│       ├── audio_driven/
│       ├── dfl/
│       ├── fo/
│       ├── dffs/
│       └── fsgan/
│
├── logs/                        # 학습 로그
│   └── v2_training_optimized.log
│
└── visualizations/              # 시각화 결과
```

---

## Stage 2: V2 Optimized Training (현재 실행 중)

### 실행 명령
```bash
python scripts/train_v2_optimized.py \
    --data_dir /home/neuron/liveness_detection/data \
    --warmup checkpoints/warmup_best.pt \
    --save_dir checkpoints/v2 \
    --batch_size 256 \
    --workers 24 \
    --epochs 30 \
    --resume checkpoints/v2/checkpoint_003.pt
```

### 핵심 구성요소

#### 1. MultiHeadLivenessEBM (`src/v2/model.py`)
```python
class MultiHeadLivenessEBM(nn.Module):
    """
    3개의 헤드로 에너지를 계산:
    - TemporalHead: 시간축 패턴 분석
    - SpatialHead: 공간적 랜드마크 관계
    - FrequencyHead: 주파수 도메인 특성
    """
```

#### 2. FastDeepfakeSamplerV2 (`src/v2/sampler_fast.py`)
```python
class FastDeepfakeSamplerV2:
    """
    Vectorized Negative Sampling - 기존 대비 10-50x 빠름

    Perturbation 유형:
    - audio_driven: noise=0.02, jitter=0.015
    - fsgan5: noise=0.025, jitter=0.01
    - dfl3: noise=0.01, smooth=0.2, mouth range 축소
    - fo4: noise=0.008, smooth=0.3, mouth range 축소
    - dffs2: noise=0.005, smooth=0.4
    """
```

#### 3. 학습 손실 함수
```python
# Contrastive Energy Loss
loss = F.relu(margin + pos_energy.mean() - neg_energy.mean())

# 목표: Real(pos) = 낮은 에너지, Fake(neg) = 높은 에너지
# 현재 학습 상태: pos ~ -0.8, neg ~ +0.8 (잘 분리됨)
```

### 최적화 적용 사항
| 항목 | 이전 | 현재 |
|------|------|------|
| Sampler | DeepfakeAwareSampler (for-loop) | FastDeepfakeSamplerV2 (Vectorized) |
| Batch Size | 128 | 256 |
| Gradient Accumulation | 2 | 1 |
| 속도 | ~4s/batch | ~0.2s/batch |
| Epoch 시간 | ~3시간 | ~20분 |

### NaN 처리
- FP16 AMP 사용 시 간헐적 NaN 발생
- GradScaler가 자동으로 스킵 처리
- 학습에 영향 없음

---

## Stage 3: Real vs Fake Training (다음 단계)

### 개요
V2에서 학습한 EBM을 실제 딥페이크 데이터로 Fine-tuning합니다.

### 데이터
- **Real**: 176,916 클립 (원본 영상)
- **Fake**: 141,160 클립 (5가지 딥페이크 유형)
  - audio_driven, dfl, fo, dffs, fsgan

### 실행 명령
```bash
python scripts/train_stage3.py \
    --checkpoint checkpoints/v2/best.pt \
    --data_dir stage3_data \
    --batch_size 128 \
    --epochs 20
```

### 핵심 특징

#### 1. Video-level Split
```python
# 동일 비디오가 train/val/test에 섞이지 않도록 분리
train: 80%, val: 10%, test: 10%
```

#### 2. Balanced Sampling
```python
# Real과 Fake를 1:1로 샘플링
# Fake는 5가지 유형에서 Round-robin
```

#### 3. Contrastive Energy Loss
```python
# Real = 낮은 에너지, Fake = 높은 에너지
loss = F.relu(margin + real_energy.mean() - fake_energy.mean())
```

---

## 주요 파일 설명

### src/v2/model.py
- `MultiHeadLivenessEBM`: 3개 헤드(Temporal, Spatial, Frequency) EBM
- Stage 1 warmup 모델의 인코더 가중치 로드
- 새로운 헤드들은 랜덤 초기화

### src/v2/sampler_fast.py
- `FastDeepfakeSamplerV2`: Vectorized negative sampling
- 딥페이크 유형별 perturbation 설정
- FFT 없이 고주파 노이즈 시뮬레이션

### scripts/train_v2_optimized.py
- Stage 2 최적화 학습 스크립트
- AMP(FP16), GradScaler 사용
- 체크포인트 resume 지원

### scripts/train_stage3.py
- Stage 3 학습 스크립트
- 실제 딥페이크 데이터 사용
- Video-level split, balanced sampling

---

## 체크포인트 구조

### warmup_best.pt
```python
{
    'model_state_dict': {...},  # ST-GCN 인코더 가중치
    'epoch': 50,
    'best_auc': 0.xx
}
```

### checkpoint_003.pt (V2)
```python
{
    'model_state_dict': {...},  # MultiHeadLivenessEBM 가중치
    'optimizer_state_dict': {...},
    'scheduler_state_dict': {...},
    'scaler_state_dict': {...},  # AMP GradScaler
    'epoch': 3,
    'stage': 1,
    'best_auc': 0.xx
}
```

---

## 실행 순서

1. **Stage 1 (Warmup)** - 완료
   ```bash
   python src/train_warmup.py --config configs/warmup.yaml
   ```

2. **Stage 2 (V2 EBM)** - 현재 진행 중
   ```bash
   python scripts/train_v2_optimized.py --resume checkpoints/v2/checkpoint_003.pt
   ```

3. **Stage 3 (Real vs Fake)** - V2 완료 후
   ```bash
   python scripts/train_stage3.py --checkpoint checkpoints/v2/best.pt
   ```

4. **Inference**
   ```bash
   python src/inference.py --model checkpoints/stage3_best.pt --video input.mp4
   ```

---

## 하드웨어 요구사항

- GPU: NVIDIA H100 80GB (또는 동급)
- RAM: 64GB+
- Storage: 500GB+ (데이터셋 포함)

## Dependencies

```
torch>=2.0
torchvision
numpy
scipy
tqdm
pyyaml
tensorboard
```
