# Stage 3 Deepfake 데이터 분석 보고서

> 분석 일시: 2024-12-30
> 데이터셋: AIHub 딥페이크 데이터 (003.딥페이크/1.Training)

---

## 1. 데이터 개요

### 1.1 샘플 구성

| 카테고리 | 샘플 수 | 설명 |
|----------|---------|------|
| **Real** | 150 | 원본 영상 |
| audio_driven | 30 | 음성 기반 립싱크 딥페이크 |
| dffs2 | 30 | DeepFaceLab Face Swap |
| dfl3 | 30 | DeepFaceLab v3 |
| fo4 | 30 | First Order Motion |
| fsgan5 | 30 | FSGAN |
| **Fake 합계** | 150 | 5가지 딥페이크 유형 |

### 1.2 분석 지표

| 지표 | 설명 |
|------|------|
| `edge_dist_var` | 랜드마크 간 엣지 거리의 분산 (구조적 안정성) |
| `lip_velocity_mean` | 입술 움직임 속도 평균 |
| `mouth_opening_std` | 입 벌림 정도의 표준편차 (표현력) |
| `high_freq_ratio` | 고주파 에너지 비율 (노이즈/아티팩트) |
| `autocorr_lag1` | 시간적 자기상관 (움직임 연속성) |
| `jitter` | 프레임 간 가속도 변화 (떨림) |

---

## 2. 딥페이크 유형별 분석

### 2.1 Real 대비 비율 (%)

| 지표 | Real | audio_driven | dffs2 | dfl3 | fo4 | fsgan5 |
|------|:----:|:------------:|:-----:|:----:|:---:|:------:|
| edge_dist_var | 100% | 107% | 115% | 107% | 120% | **129%** |
| lip_velocity_mean | 100% | **128%** | 107% | 83% | 82% | 97% |
| mouth_opening_std | 100% | 80% | 97% | 74% | **62%** | 94% |
| high_freq_ratio | 100% | **221%** | 58% | 155% | 103% | **225%** |
| autocorr_lag1 | 100% | **50%** | 84% | 80% | 80% | 73% |
| jitter | 100% | **180%** | 119% | 99% | 99% | 134% |

### 2.2 딥페이크 유형별 특성

#### 🔴 audio_driven (음성 기반 립싱크)
- **가장 구별이 쉬운 유형**
- 고주파 에너지 221% (GAN 아티팩트)
- Jitter 180% (불안정한 움직임)
- Autocorrelation 50% (비연속적 움직임)
- 입술 속도 128% (과장된 움직임)

#### 🟠 fsgan5 (FSGAN)
- 고주파 에너지 225% (가장 높음)
- Edge variance 129% (불안정한 구조)
- Jitter 134%

#### 🟣 dfl3 (DeepFaceLab v3)
- Mouth opening 74% (표현력 감소)
- Autocorrelation 80%
- 상대적으로 안정적인 구조

#### 🟡 fo4 (First Order Motion)
- Mouth opening **62%** (가장 낮음 - 입 움직임 억제)
- Edge variance 120%
- Jitter는 Real과 유사 (99%)

#### 🔵 dffs2 (DeepFaceLab Face Swap)
- **Real과 가장 유사** (구별 어려움)
- 대부분의 지표가 Real의 90-120% 범위
- 고주파 에너지만 58%로 낮음

---

## 3. Real vs Fake 통합 분석

### 3.1 통계적 비교

| 지표 | Real Mean | Fake Mean | Fake/Real | P-value | 유의성 |
|------|:---------:|:---------:|:---------:|:-------:|:------:|
| edge_dist_var | 232.34 | 268.38 | **116%** | 1.42e-04 | *** |
| lip_velocity_mean | 0.817 | 0.813 | 100% | 0.942 | n.s. |
| mouth_opening_std | 6.688 | 5.444 | **81%** | 2.01e-03 | ** |
| high_freq_ratio | 0.0183 | 0.0278 | **152%** | 1.99e-02 | * |
| autocorr_lag1 | 0.526 | 0.387 | **74%** | 1.24e-11 | *** |
| jitter | 0.541 | 0.683 | **126%** | 1.17e-04 | *** |

> 유의성: *** p<0.001, ** p<0.01, * p<0.05, n.s. not significant

### 3.2 주요 발견

#### ✅ 유의미한 차이 (p < 0.01)

1. **Autocorrelation (74%)**: Fake는 시간적 연속성이 부족
   - Real: 자연스러운 근육 움직임의 연속성
   - Fake: 프레임별 독립적 생성으로 인한 불연속성

2. **Mouth Opening STD (81%)**: Fake는 입 움직임 범위가 제한적
   - Real: 다양한 입 모양 표현
   - Fake: 평균적인 입 모양으로 수렴

3. **Jitter (126%)**: Fake는 더 많은 떨림
   - Real: 안정적인 가속도 변화
   - Fake: GAN 생성 불안정성

4. **Edge Distance Variance (116%)**: Fake가 구조적으로 더 불안정
   - Real: 일관된 얼굴 구조
   - Fake: 프레임마다 미세한 구조 변형

5. **High Frequency Ratio (152%)**: Fake에 고주파 노이즈 존재
   - GAN 아티팩트, 합성 경계 불완전성

---

## 4. 데모 데이터와의 비교

### 4.1 결과 비교

| 지표 | 데모 데이터 (44샘플) | Stage 3 (150샘플) | 일치 |
|------|:-------------------:|:-----------------:|:----:|
| Edge Dist Var | Fake = **50%** | Fake = **116%** | ❌ |
| Mouth Opening STD | Fake = **78%** | Fake = **81%** | ✅ |
| High Freq Ratio | Fake = **123%** | Fake = **152%** | ✅ |
| Lip Velocity | Fake = **85%** | Fake = **100%** | ⚠️ |
| Autocorrelation | Fake 낮음 | Fake = **74%** | ✅ |

### 4.2 Edge Distance Variance 차이 원인 분석

**데모 데이터** (Fake = 50%):
- 단일 딥페이크 유형 (106792 폴더)
- 고품질 smoothing 적용된 딥페이크
- 과도한 평균화로 인한 낮은 분산

**Stage 3 데이터** (Fake = 116%):
- 5가지 다양한 딥페이크 유형 혼합
- audio_driven, fsgan5 등 불안정한 유형 포함
- GAN 생성 불안정성이 분산을 증가시킴

**결론**: 딥페이크 유형에 따라 특성이 크게 다르므로, **유형별 분류기** 또는 **다중 특성 앙상블**이 필요

---

## 5. Langevin Negative 생성 시사점

### 5.1 현재 문제점

현재 Langevin dynamics perturbation:
- 크기: ~0.01 (너무 작음)
- 방향: 랜덤 (구조적 패턴 없음)
- 효과: Real-Fake 차이를 반영하지 못함

### 5.2 권장 개선 방향

#### 방향 1: Autocorrelation 감소
```
Real 데이터의 시간적 연속성을 깨뜨리는 perturbation
- 프레임 간 독립적인 노이즈 추가
- 움직임 방향의 급격한 변화
```

#### 방향 2: Mouth Opening 범위 축소
```
입 벌림 정도를 평균값으로 당기는 perturbation
- 극단적인 입 모양을 중간값으로 이동
- 표현력 감소 시뮬레이션
```

#### 방향 3: Jitter 증가
```
프레임 간 가속도 변화를 증가시키는 perturbation
- 2차 미분(가속도)에 노이즈 추가
- 불안정한 움직임 생성
```

#### 방향 4: 고주파 노이즈 추가
```
GAN 아티팩트를 시뮬레이션하는 고주파 성분 추가
- FFT 기반 고주파 노이즈 주입
- 특히 audio_driven, fsgan5 스타일
```

### 5.3 유형별 Negative 생성 전략

| 목표 유형 | 주요 perturbation |
|----------|-------------------|
| audio_driven 스타일 | 고주파↑, jitter↑, autocorr↓ |
| fsgan5 스타일 | 고주파↑, edge_var↑ |
| fo4 스타일 | mouth_opening↓ |
| dfl3 스타일 | mouth_opening↓, autocorr↓ |
| dffs2 스타일 | 약한 전체 perturbation |

---

## 6. 결론 및 다음 단계

### 6.1 핵심 결론

1. **Real과 Fake는 통계적으로 구별 가능** (p < 0.001)
2. **가장 구별이 쉬운 유형**: audio_driven, fsgan5
3. **가장 구별이 어려운 유형**: dffs2
4. **핵심 구별 지표**: autocorrelation, mouth_opening_std, jitter

### 6.2 다음 단계

1. [ ] 전체 Stage 3 데이터 전처리 완료 대기
2. [ ] 전체 데이터로 동일 분석 재수행
3. [ ] Langevin negative 생성 전략 개선
4. [ ] Stage 3 학습 (Real deepfake 데이터 사용)

---

## 7. 시각화

### 7.1 유형별 비교
![Stage 3 By Type Analysis](../visualizations/stage3_by_type_analysis.png)

### 7.2 Real vs Fake 분포
![Stage 3 Real vs Fake Distribution](../visualizations/stage3_real_vs_fake_dist.png)

---

## 부록: 분석 코드

```python
# 분석 스크립트 위치
/home/neuron/liveness_detection/scripts/analyze_stage3_sample.py

# 실행 방법
conda activate lip_analysis
python scripts/analyze_stage3_sample.py
```
