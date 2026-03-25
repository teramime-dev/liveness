# Prior 개선 사항 (langevin.py)

## 개요

기존 Prior는 **공간적 제약(거리)**만 체크했지만, 개선된 Prior는 **시간적 제약(움직임)**까지 추가하여 더 정교한 negative 샘플을 생성합니다.

---

## 변경 파일

- `src/langevin.py`

---

## 1. PriorConfig 설정 추가

### 기존
```python
@dataclass
class PriorConfig:
    lambda_lip_outer: float = 1.0
    lambda_lip_inner: float = 1.0
    lambda_lip_outer_inner: float = 0.6
    lambda_lip_corner: float = 0.6
    lambda_chin: float = 0.2
    lambda_chin_lip: float = 0.05
    lambda_align: float = 0.3
    huber_delta: float = 0.1
    use_range_barrier: bool = True
    barrier_lower_percentile: float = 0.05
    barrier_upper_percentile: float = 0.95
```

### 추가됨
```python
    # === NEW: Temporal & Sync Priors ===
    lambda_temporal: float = 0.5   # 시간적 부드러움 (가속도 패널티)
    lambda_velocity: float = 0.3   # 속도 정규화
    lambda_sync: float = 0.8       # 입술-턱 동기화 (핵심!)
```

---

## 2. EdgeStatistics에 Velocity 통계 추가

### 추가된 변수
```python
self.velocity_mu = None     # 노드별 평균 속도
self.velocity_sigma = None  # 노드별 속도 표준편차
```

### compute_from_data()에 추가된 코드
```python
# velocity = landmarks[t] - landmarks[t-1]
velocity = landmarks[:, 1:, :, :] - landmarks[:, :-1, :, :]
velocity_magnitude = torch.norm(velocity, dim=-1)

self.velocity_mu = velocity_magnitude.mean(dim=(0, 1))
self.velocity_sigma = velocity_magnitude.std(dim=(0, 1)) + 1e-6
```

---

## 3. LocalPrior 클래스 수정

### 생성자에 추가된 파라미터
```python
def __init__(
    self,
    ...
    lip_indices: Optional[List[int]] = None,   # NEW
    chin_indices: Optional[List[int]] = None,  # NEW
):
    # NEW: For sync prior
    self.lip_indices = lip_indices or list(range(40))
    self.chin_indices = chin_indices or list(range(40, 57))
```

### 추가된 Prior 메서드 3개

#### 3.1 Temporal Smoothness Prior
```python
def _compute_temporal_energy(self, landmarks: torch.Tensor) -> torch.Tensor:
    """
    급격한 가속 방지
    E_temporal = Σ ||x[t] - 2*x[t-1] + x[t-2]||²
    """
    accel = landmarks[:, 2:, :, :] - 2 * landmarks[:, 1:-1, :, :] + landmarks[:, :-2, :, :]
    temporal_energy = (accel ** 2).sum(dim=(1, 2, 3))
    return temporal_energy
```

#### 3.2 Velocity Prior
```python
def _compute_velocity_energy(self, landmarks: torch.Tensor) -> torch.Tensor:
    """
    비정상 속도 방지
    E_velocity = Σ ((||v|| - μ_v) / σ_v)²
    """
    velocity = landmarks[:, 1:, :, :] - landmarks[:, :-1, :, :]
    velocity_mag = torch.norm(velocity, dim=-1)
    normalized = (velocity_mag - mu) / (sigma + 1e-6)
    velocity_energy = (normalized ** 2).sum(dim=(1, 2))
    return velocity_energy
```

#### 3.3 Phase Synchronization Prior (핵심!)
```python
def _compute_sync_energy(self, landmarks: torch.Tensor) -> torch.Tensor:
    """
    입술-턱 동기화 체크
    E_sync = Σ (1 - cosine(lip_motion, chin_motion))

    - 입술과 턱이 같은 방향으로 움직이면: penalty 낮음
    - 입술과 턱이 따로 움직이면: penalty 높음 (딥페이크 특징!)
    """
    lip_motion = motion[:, :, self.lip_indices, :]
    chin_motion = motion[:, :, self.chin_indices, :]

    cosine_sim = dot_product / (lip_norm * chin_norm)
    sync_penalty = 1 - cosine_sim

    return sync_energy
```

---

## 4. forward() 메서드 수정

### 기존
```python
total_energy = frame_energy + self.config.lambda_align * align_energy
```

### 수정 후
```python
total_energy = (
    frame_energy
    + self.config.lambda_align * align_energy
    + self.config.lambda_temporal * temporal_energy    # NEW
    + self.config.lambda_velocity * velocity_energy    # NEW
    + self.config.lambda_sync * sync_energy            # NEW
)
```

---

## 5. create_prior_from_data() 함수 수정

### 추가된 파라미터
```python
def create_prior_from_data(
    ...
    lip_indices: Optional[List[int]] = None,   # NEW
    chin_indices: Optional[List[int]] = None,  # NEW
) -> LocalPrior:
```

---

## 기존 vs 수정 후 비교

| 구분 | 기존 Prior | 수정 후 Prior |
|------|-----------|--------------|
| **공간적 제약** | 엣지 거리 체크 | 동일 |
| **시간적 제약** | ❌ 없음 | ✅ 가속도, 속도 체크 |
| **동기화 체크** | ❌ 없음 | ✅ 입술-턱 동기화 |
| **딥페이크 탐지** | 약함 | 강함 |

---

## 사용 예시

```python
from src.langevin import PriorConfig, create_prior_from_data
from src.constants import LIP_40_INDICES, CHIN_INDICES

# 설정
config = PriorConfig(
    lambda_sync=0.8,       # 동기화 중요도
    lambda_temporal=0.5,   # 시간적 부드러움
    lambda_velocity=0.3,   # 속도 정규화
)

# Prior 생성
prior = create_prior_from_data(
    train_loader,
    device,
    config,
    lip_indices=LIP_40_INDICES,
    chin_indices=CHIN_INDICES,
)
```

---

## 핵심 개선점

1. **Temporal Smoothness**: 갑자기 튀는 움직임 방지
2. **Velocity Prior**: 비정상적으로 빠르거나 느린 움직임 제약
3. **Sync Prior**: 입술-턱 비동기 감지 (딥페이크의 핵심 특징)

이로써 Langevin sampling이 "겉은 정상이지만 움직임 패턴이 이상한" 더 정교한 hard negative를 생성할 수 있습니다.
