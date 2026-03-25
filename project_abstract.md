# 최종 파이프라인 (Warm-up → Prior-guided Langevin 본학습 → Real-fake HNM)

**landmark(57) → ST-GCN(+edge-importance) → EBM energy → score**

---

## 0) 목표 요약

- 입력: 얼굴 비디오에서 **입술+턱(하안면) motion** (MediaPipe FaceMesh landmark)
- 목적: **real manifold(정상 운동학)**의 energy landscape를 학습해 spoof(딥페이크/리플레이/합성)를 탐지
- 핵심 전략(순서 고정):
    1. **Warm-up**: real 주변 “near-negative”로 representation 안정화
    2. **본학습(EBM MLE 근사)**: **Prior-guided Langevin**으로 모델 샘플 항을 근사하며 real manifold 형성
    3. **실제 fake 기반 HNM**: real manifold는 유지한 채, “현실 hard-case fake”만 top-k로 보강/캘리브레이션

---

## 1) 환경/버전 고정 (MediaPipe 468 가정)

- Python: 3.10
- MediaPipe: `mediapipe==0.10.14`
- OpenCV: `opencv-python`
- FaceMesh landmark 개수 체크:
    - 출력이 468인지 확인
    - iris 포함 등으로 달라지면 **468 index만 사용**하는 안전장치

---

## 2) 데이터 → 랜드마크 추출

### 2.1 입력 비디오 클립

- 길이: T frames (예: 90)
- fps 고정(또는 학습 전 fps normalization)

### 2.2 FaceMesh

각 프레임 (I_t):

- 468 landmarks ({(x_{t,k},y_{t,k})}_{k=0}^{467}), 정규화 좌표(0~1)

---

## 3) 사용할 랜드마크/엣지 (너가 확정한 57 nodes / 68 edges)

### 3.1 노드(57)

### LIP_40

```python
LIP_40 = [0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91,
          95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311,
          312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415]

```

### CHIN (17)

- CHIN_CENTER: `[152, 148, 176, 377, 400]`
- CHIN_LEFT: `[132, 58, 172, 136, 150, 149]`
- CHIN_RIGHT: `[361, 288, 397, 365, 379, 378]`

→ 총 (N=57)

### 3.2 엣지(68) — 정적 topology

- CHIN_EDGES (16)
- LIP_OUTER_EDGES (20)
- LIP_INNER_EDGES (20)
- LIP_CORNER_EDGES (2)
- CHIN_LIP_EDGES (5) **(핵심: coordinated motion edge)**
- LIP_OUTER_INNER_EDGES (5)

> 그래프 연결 자체는 정적이고,
> 
> 
> ST-GCN 내부에서 **edge-importance mask (M)**로 “엣지 중요도”를 학습한다.
> 

---

## 4) 정렬/정규화 (필수)

목표: 카메라 drift/스케일 변화 제거 → **상대 운동학**에 집중

### 4.1 Anchor(권장)

- (C_{lip}(t)=mean(LIP_40))
- (C_{chin}(t)=mean(CHIN_CENTER))
- (C_{anchor}(t)=0.7C_{lip}(t)+0.3C_{chin}(t))

### 4.2 정렬

1. translation 제거: (X_t \leftarrow X_t - C_{anchor}(t))
2. scale: lip width(61–291 거리)로 나눔
3. (선택) 회전: (61–291)이 수평이 되도록

결과:

- (X \in \mathbb{R}^{T\times N \times 2})

---

## 5) 입력 피처(노드) 구성

### 5.1 좌표 + velocity

- 좌표: ((x,y))
- velocity: (V_t=X_t-X_{t-1}) (velocity만 약한 smoothing 권장)

### 5.2 θ(atan2) — 엣지 기반 방향각을 노드 채널로 요약

엣지 (i,j)에 대해:

[

\theta_{t,ij} = atan2(y_{t,j}-y_{t,i}, x_{t,j}-x_{t,i})

]

노드 i의 이웃 (N(i))에 대해:

- (\theta_mean(t,i)=mean_{j\in N(i)}\theta_{t,ij})

### 5.3 최종 입력 텐서(권장 기본)

- (F_{t,i}=[x,y,v_x,v_y,\theta_{mean}])
- (F\in\mathbb{R}^{T\times N\times 5})

---

## 6) 모델 구조

### 6.1 Encoder: ST-GCN-lite

입력: (F(T\times N\times C))

블록 K개(예: 6):

- Spatial graph conv (A + learnable edge importance mask M)
- Temporal conv (1D conv, kernel 3~5)
- Residual + Norm

출력:

- (H \in \mathbb{R}^{T\times N\times D})

### 6.2 Pooling: mean + max

1. 노드 평균:
- (\tilde{H}*t = mean_i(H*{t,i,:})\in\mathbb{R}^D)
1. 시간 mean + max:
- (z_{mean}=mean_t(\tilde{H}_t))
- (z_{max}=max_t(\tilde{H}_t))
- (z=[z_{mean};z_{max}]\in\mathbb{R}^{2D})

### 6.3 Energy head (EBM)

- (E_\theta(x)=MLP(z)\to\mathbb{R})
- real: 낮은 energy
- spoof/negative: 높은 energy

---

## 7) 학습 전체 흐름 (요청한 순서로 확정)

---

# Stage 1) Warm-up (real-only + near-negative)

**목표:** 초기 EBM 안정화 + “lip–chin 동기/위상”에 민감한 representation 형성

### near-negative 생성 q(x|x⁺)

1. tiny phase jitter (최우선)
- upper/lower lip 혹은 lip–chin 일부를 1~2 frame shift
- “겉은 정상, 동기만 살짝 깨짐”을 가장 잘 만듦
1. tiny time-warp (2순위)
- ±2~5% stretch/compress로 리듬만 변경
1. velocity-only micro jitter (후순위)
- 좌표 큰 노이즈 X, velocity에만 고주파 미세 흔들림

### loss (hinge)

[

\mathcal{L}_{warm}=\mathbb{E}\left[\max(0, m + E(x^+) - E(x^-))\right]

]

---

# Stage 2) 본학습 (Prior-guided Langevin로 모델 샘플 항 근사)

**목표:** real manifold energy landscape를 “모델 자체 negative”로 형성

### 2.1 Prior-guided Langevin negative sampling

[

x \leftarrow x - \eta \nabla_x\Big(E_\theta(x)+\lambda E_{local}(x)\Big) + \sqrt{2\eta}\epsilon

]

- (E_{local}): 샘플링 제약(학습 대상 아님)
- 목표: negative가 “입술/턱이 망가지지 않게” (겉은 정상 유지)

### 2.2 E_local 설계 (57노드/68엣지 반영, A+B+C 통합)

[

E_{local}(x)=

\sum_t\sum_{g}

\lambda_g\sum_{(i,j)\in N_g}

\rho\left(\frac{|x_{t,i}-x_{t,j}|-\mu_{ij}}{\sigma_{ij}+\epsilon}\right)

+

\lambda_{align}E_{align}(x)

]

- (A) 그룹별 가중치 분리: lip은 강하게, chin/특히 chin–lip은 매우 약하게
- (B) ρ는 Huber/Charbonnier 권장(특히 chin, chin–lip)
- (C) ((\mu_{ij},\sigma_{ij}))는 real에서 추정(턱 포함이라 σ정규화가 매우 중요)

**권장 상대 가중치(초기):**

- lip outer/inner: 1.0
- lip outer-inner / corner: 0.6
- chin: 0.2
- chin–lip: 0.05
- align: 0.3

> 중요: CHIN_LIP_EDGES는 그래프(메시지패싱)에서는 핵심이지만,
> 
> 
> prior에서까지 거리 고정을 강하게 걸면 “협응이 깨진 hard negative”가 안 나옴.
> 

### 2.3 CHIN_LIP_EDGES는 range barrier로 교체(강추천 옵션)

CHIN_LIP만 아래처럼 “분리/겹침 방지”로:

[

E_{CL}=\sum \max(0,|x_i-x_j|-u_{ij})^2 + \max(0,l_{ij}-|x_i-x_j|)^2

]

- l/u는 real에서 분위수(예: 5~95%)로 설정
- 의미: coupling을 “유지”가 아니라 “파손 방지”로만 사용

### 2.4 Stage2 loss (one-class 기본)

[

\mathcal{L}*{ebm} = \mathbb{E}[E(x^+)] - \mathbb{E}[E(x^-*{langevin})]

]

(hinge 버전 유지도 가능)

---

# Stage 3) 실제 fake 데이터 기반 HNM (후반 보강)

**목표:** Stage2까지 만든 real-manifold를 유지하면서,

현실 spoof(딥페이크/리플레이) 중 **모델이 헷갈리는 hard fake만** 선택적으로 반영

### 3.1 Fake pool 구성

- 실제 fake 데이터 {x_fake}
- (선택) fake-like aug를 섞어 pool 확장 가능(하지만 핵심은 “실제 fake”)

### 3.2 HNM: hard fake top-k 선별

- 에너지가 낮은 fake top-k만 사용
    
    (즉, 모델이 real로 착각하는 위험한 fake)
    

### 3.3 Stage3 loss (one-class 정체성 유지 버전, 권장)

[

\mathcal{L}*{stage3}=\mathbb{E}[E(x^+)]-\mathbb{E}[E(x^-*{langevin})]+\gamma\cdot \mathbb{E}[\max(0,m_f+E(x^+)-E(x^-_{fake})) ]]

- γ는 작게 시작(예: 0.1~0.3)
- langevin negative를 계속 포함 → real manifold 유지 장치

(대안) Stage3는 파라미터 업데이트를 최소화하고 threshold calibration 중심으로 운영 가능

---

## 8) 추론(Inference)

1. video → FaceMesh(468) → subset(57)
2. 정렬/정규화
3. feature 생성([x,y,v,θ_mean])
4. ST-GCN-lite → mean+max pooling → energy
5. threshold τ:
- E < τ: real
- E ≥ τ: spoof

(선택) sliding window로 여러 구간 energy 계산 후 max/mean으로 안정화

---

## 9) 핵심 논리(최종)

- 57노드/68엣지에서 **CHIN_LIP_EDGES(5개)**가 “coordinated motion”을 직접 관찰하는 핵심 통로
- ST-GCN의 edge-importance 학습으로 “어떤 엣지가 manifold에 중요한지” 자동 조절
- Warm-up은 “협응(동기/위상)”에 민감한 초기 representation 확보
- Stage2는 prior-guided Langevin으로 **겉은 정상인 hard negative** 생성 → real manifold 정교화
- Stage3는 실제 fake로 HNM을 수행해 **현실 hard-case만 보강** (one-class 정체성 유지)