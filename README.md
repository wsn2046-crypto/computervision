# CNN-FineTuning-FC

사전학습된 `ResNet18` 백본은 **100% 동결**하고 `FC(분류기)` 헤드만 전이학습하여 **Garbage Classification (12클래스)** 문제를 해결하기 위한 팀 공통 실험 파이프라인입니다.
성능을 떨어뜨리거나 파악하기 어려운 비표준 기법들은 제외하고, **누구나 직관적으로 이해할 수 있으면서 실측으로 성능 향상이 확인된 기법들만** [`configs/grid.py`](configs/grid.py)의 선언형 그리드 서치와 디스크 캐시 파이프라인으로 묶어 두었습니다.

- 원격 저장소: `https://github.com/Doonsan-BootCamp11-4/CNN-FineTuning-FC/tree/main`

---

## 0. 프로젝트 구조 한눈에 보기 (팀원 가이드)

동일 데이터셋 위에서 누구나 쉽게 실험을 추가·비교할 수 있도록 **실험 설정(`configs/`) · 공개 PyTorch 파이프라인(`fcft/`) · 통합 실행기(`scripts/`)** 3계층으로 단순화했습니다.

```text
CNN-FineTuning-FC/
├── configs/
│   ├── axes.py        # 단일 축 비교 (LR, Scheduler, Transform, Loss 9종, Activation 7종)
│   ├── grid.py        # 선언형 Grid Search (기본 16조합 + SUPPORTED_OPTIONS)
│   └── compare.py     # Before vs After 8단계 비교 프리셋
├── fcft/
│   ├── data.py        # split CSV 검증(inspect_split), DataLoader, 다중 풀링 디스크 캐시
│   ├── model.py       # 동결 ResNet18 백본, 정규화(Power-L2 / 1-Pass Center-Std), 분류 헤드 조립
│   ├── losses.py      # CE, Label Smoothing, Focal, Class Weights, LogitAdj, Mixup, CutMix
│   ├── train.py       # 표준/캐시 학습 루프, 1-Shot Warm-Start, 2속도 LR, EMA/SWA
│   ├── evaluate.py    # Test 평가, TTA(none/flip2/multiview4), 다중 모델 앙상블
│   ├── grid.py        # Grid 확장기, 직렬화 가능(spawn 호환) Optimizer/Scheduler 팩토리
│   ├── kfold.py       # Test 격리 계층형 K-Fold CV
│   ├── report.py      # summary.md / CSV / 학습 곡선 PNG 자동 생성
│   ├── accel.py       # 가속·초기화·압축 코어 공개 인터페이스 (구현은 bin/에 컴파일·암호화 보관)
│   └── bin/           # Linux(.so) · Windows(.dll) 네이티브 바이너리 & 암호화 코어(core.vault)
├── scripts/
│   └── run_experiments.py  # 단일 CLI 실행기 (--check-split, --axis, --shared-cache, --workers)
├── notebooks/
│   └── kaggle_fc_pipeline.ipynb  # Kaggle T4 GPU 원클릭 실행 노트북
├── docs/
│   ├── ARCHITECTURE.md      # 파이프라인 데이터 흐름 · 모듈별 역할 · 공개 vs 보호 코어 경계
│   ├── EXPERIMENTS_GUIDE.md # 8개 --axis, CLI 전체 플래그, Grid 옵션, 산출물·앙상블 가이드
│   └── CONTRIBUTING.md      # 새 증강/헤드/손실 추가 레시피 및 Windows/Linux 테스트 체크리스트
└── tests/             # 목적별 통합 회귀 테스트 4종 + conftest.py
```

| 팀원이 하고 싶은 작업 | 수정 / 실행할 위치 | 세부 문서 |
| :--- | :--- | :--- |
| 프로젝트 내부 동작·모듈 구조 이해 | `fcft/` 공개 파이프라인 흐름 확인 | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| 옵티마이저·스케줄러·증강·**손실함수**·**활성화함수** 비교 | [`configs/axes.py`](configs/axes.py) 확인 후 `--axis <축> --shared-cache` | [`docs/EXPERIMENTS_GUIDE.md`](docs/EXPERIMENTS_GUIDE.md) |
| 여러 하이퍼파라미터 한 번에 조합 탐색 | [`configs/grid.py`](configs/grid.py) `GRID` 수정 후 `--axis grid --shared-cache` | [`docs/EXPERIMENTS_GUIDE.md`](docs/EXPERIMENTS_GUIDE.md) |
| 새 정규화 레이어 · 헤드 · 손실함수 코드 확장 | [`fcft/model.py`](fcft/model.py), [`fcft/losses.py`](fcft/losses.py) | [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) |

---

## 1. 실측 정확도 및 검증 속도 요약 (`garbage12` 전체 15,515장 & 10% 비교)

모든 실험은 동일한 **동결 `ResNet18` + FC 학습 전용** 조건에서 수행했습니다.

### A. 전체 데이터셋 (`100%` `garbage12`: `train 9,308` / `val 3,102` / `test 3,105`) 실측 비교
| 모델 / 기법 조합 | Pool | Head / Opt | 핵심 설정 (모두 백본 100% 동결) | Val Acc | Test Acc | Macro F1 |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| `compare_0_baseline` (기준선) | `avg` | `linear` / `adam` | 규제·증강 없음 (`2.49s`) | 0.9455 | 0.9366 | 0.9100 |
| `1-Shot` 균형 선형회귀 (`0-epoch`) | `norm_multiscale` | `linear` | 균형 심플렉스 + 이상치 게이트 (`ridge=0.5`, `7.79s`) | 0.9439 | 0.9478 | 0.9297 |
| `grid_002` (`residual` 최고) | `norm_multiscale` | `residual` / `adamw` | Power-L2 + 3x AugBank + CutMix + InvSqrt + SWA | 0.9716 | 0.9691 | 0.9585 |
| `grid_008` (`residual` + `calibrated`) | `norm_multiscale` | `residual` / `calibrated` | Power-L2 + 3x AugBank + Mixup/CutMix + InvSqrt + SWA | 0.9645 | 0.9636 | 0.9505 |
| `grid_013` (`mlp` 최고 Val) | `norm_multiscale` | `mlp` / `adamw` | Power-L2 + 3x AugBank + Mixup/CutMix + LogitAdj(0.5) + SWA | **0.9768** | 0.9720 | 0.9629 |
| **`grid_014` (단일 최고 Test)** | **`norm_multiscale`** | **`mlp` / `adamw`** | **Power-L2 + 3x AugBank + Mixup/CutMix + InvSqrt + SWA** | **0.9739** | **0.9723** | **0.9635** |
| **`ENS2` (`grid_013` + `grid_014`)** | **`norm_multiscale`** | **Top-2 확률 앙상블** | **`multiview4` TTA 결합** | - | **0.9729** | **0.9643** |

> 전체 데이터셋 기준선(`93.66%`) 대비 **단일 모델 `97.23%` (`+3.57%p`), Top-2 앙상블 `97.29%` (`+3.63%p`)**, 소수 클래스 지표인 **Macro F1 `96.43%` (`+5.43%p`)** 를 달성했습니다. (`mlp` 헤드에서는 `adamw` 조합이 `96.94~97.23%`로 `calibrated` 대비 우세했습니다.)

<details>
<summary>참고: 10% 계층 소형 샘플(학습 931장 / 테스트 309장) 비교 실측 펼치기</summary>

| 모델 / 기법 조합 | Val Acc | Test Acc | Macro F1 | 비고 |
| :--- | :---: | :---: | :---: | :--- |
| `compare_0` (`t0_base_avg_linear`) | 0.9035 | 0.8576 | 0.7976 | 기준선 |
| `1shot_old_ridge10` (`0-epoch`) | 0.8392 | 0.7767 | - | 기존 단순 Ridge |
| `1shot_balanced_ridge0.2` (`0-epoch`) | 0.9068 | 0.8932 | - | 균형 심플렉스 Ridge (`1.06s`) |
| `grid_010` (`mlp` + `cutmix` + `inv_sqrt`) | **0.9164** | 0.9159 | 0.8875 | 10% 기준 최고 Val |
| **`grid_014` (`mlp` + `both` + `inv_sqrt`)** | 0.9132 | **0.9256** | **0.8996** | 기준선 대비 Test `+6.80%p` |

</details>

### B. Residual 1-Shot 초기화 + 역전파 속도 · 수렴 점검 (`100%` 전체 데이터, `37,232×768`)
| 구성 (`norm_multiscale` + `CutMix` + `InvSqrt`) | 초기화 (`s`) | 역전파 (`s`) | `ep0` Val | `ep1` Val | `ep5` Val | `ep15` Val | Best Val | Test Acc | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `oneshot_ridge_0.5` (`0-epoch`) | `7.79s` | `0.0s` | `0.9439` | - | - | - | `0.9439` | `0.9478` | `0.9297` |
| `res_no_warmstart_adamw` (무작위 초기화) | `0.00s` | `146.97s` | `0.0796` | **`0.9504`** | **`0.9703`** | **`0.9736`** | **`0.9745`** | **`0.9691`** | **`0.9593`** |
| `res_oneshot_adamw` (1-Shot 초기화 + AdamW) | `7.43s` | `71.87s` | `0.9342` | `0.9429` | `0.9629` | `0.9687` | `0.9716` | **`0.9691`** | `0.9585` |
| `res_oneshot_calibrated` (1-Shot + CurvatureOpt) | `7.54s` | `117.34s` | `0.9342` | `0.9471` | `0.9584` | `0.9607` | `0.9613` | `0.9588` | `0.9431` |

> - **1-Shot 단독(`7.79s`)** 은 역전파 없이 즉시 `94.78%`를 확보해 분할·피처 검증용 빠른 진단선으로 매우 유용합니다.
> - **대규모 데이터(`37,232`행)** 에서 역전파 15-epoch를 끝까지 수행할 때는 `AdamW`가 1-epoch 만에 `95.04%`까지 따라붙어 무작위 초기화(`0.9691`)와 1-Shot 초기화(`0.9691`)가 동일한 최종 Test 정확도에 도달했습니다. (`mlp` 헤드에는 `AdamW` 단독 사용을 권장합니다.)

### C. 검증 속도 비교 (`10%` 1,551장 · `100%` 15,515장 기준)
| 구간 | 최적화 전 | 최적화 후 | 단축 / 비고 |
| :--- | :---: | :---: | :--- |
| **특징 번들 재로드 (`10%` / `100%`)** | `52.60s` / `1,065.60s` | **`0.008~0.018s`** / **`0.4333s`** | `_feature_cache/` 디스크 영구 캐시 |
| **Grid16 Cold 전체 (`10%`, 추출+16조합)** | `176.01s` (단일 스레드 직렬) | **`128.14s`** (`channels_last`+지연 Test+병렬) | 추출 `128.40s→66.68s` + 학습 병렬화 (`top_val 0.9260`) |
| **Grid16 Warm 재탐색 (`10%`, 캐시 적중)** | ~`50~120s` (직렬 `threads=7`) | **`29.40s`** (`workers=8`, `--halving` **`23.69s`**) | CPU 스레드 경합 해소(`threads=1/2`) + `fork` 멀티워커 |
| **Test 평가 (`flip2` / `multiview4` 캐시)** | `12.62s` (`10%` 이미지 추론) | **`0.31~0.48s`** (`100%` 전체) | `precomputed_test=bundle` (`parity_diff = 0.0`) |

### D. 이미지 전처리 · 증강 · 임베딩 중심화 A/B 실측 (`garbage12` 10% & 100%)
팀원분들이 표준 전처리 기법의 실제 효과를 직접 확인하실 수 있도록 `EXIF` 회전 자동 보정은 상시 적용하고, 나머지 전처리 후보들은 동일 동결 `ResNet18` 조건에서 A/B 검증 후 성능 희석이 없는 조합만 기본값으로 채택했습니다.

| 검증 축 | 비교 후보 | 실측 지표 (Test Acc / Macro F1) | 채택 여부 및 가이드 |
| :--- | :--- | :--- | :--- |
| **EXIF 회전 보정** | `ImageOps.exif_transpose` | 무손실 이미지 방향 정렬 | **기본 상시 적용** ([`GarbageSplitDataset`](fcft/data.py)) |
| **평가 리사이즈** (`10%` 정예 4종) | **`"squash"`** (`Resize(224,224)`) vs `"center256"` (`256→Crop224`) | Mean **`0.9159` (`0.8850`)** vs `0.8900` (`0.8476`), Best **`0.9256`** vs `0.8932` | **`"squash"` 기본 유지** (`center256`은 외곽 단서 손실로 `-2.59%p` 하락, 선택 옵션으로만 지원) |
| **증강 프리셋** (`10%` `3x AugBank`) | **`"rrc_jitter"`** vs `resize256_crop224` / `erasing` / `affine` / `trivial` / `randaugment` | Mean **`0.9029` (`0.8619`)** vs `0.8964` / `0.8932` / `0.8883` / `0.8835` / `0.8819` | **`"rrc_jitter"` 기본 유지** (강한 왜곡은 동결 백본 특징 분포를 이탈시켜 `-0.65~-2.10%p` 하락) |
| **임베딩 중심화** (`10%` 정예 4종) | `power_l2` vs **`center_power_l2`** (Train-Only Mean 제거) | Mean `0.9159` → **`0.9199`**, Top-2 앙상블 `0.9223` → **`0.9353` (`F1 0.9106`)** | 소형 데이터(`10%`) 및 앙상블에서 `+1.30%p` 향상 |
| **임베딩 중심화** (`100%` 전체) | `power_l2` vs `center_power_l2` | `residual`: `0.9556` → **`0.9688` (`+1.32%p`)**, `mlp` 앙상블: **`0.9717`** vs `0.9707` | **선택 옵션 제공** (`residual`/소형 데이터는 `center_power_l2`, 전체 `mlp` 최고점은 `power_l2` 권장) |
| **시간축 곡률 옵티마이저 & 잔차 1-Shot 정렬** (`10%` `norm_multiscale`) | `calibrated`(시간축 2계 차분 + 분리형 Decay) & `Residual encode()` 온도 보정 | `residual` **`0.9191` (`F1 0.8888`)**, `mlp` **`0.9256` (`F1 0.8987`)** | 기존 `calibrated`·무초기화(`0.9029`) 대비 각각 **`+0.65%p`**, **`+1.62%p`** 개선 |
| **캐시 양자화 무결성** (`10%` `mlp_both_inv`) | `compress_cache=False`(FP32) / `True`(2의 거듭제곱 `int8`) / `"exact"`(무손실 잔차) | FP32 `0.9223` (`10.91MB`) / `dyadic` **`0.9223` (`2.74MB`, `3.98×`)** / `"exact"` **`0.9223` (`0-ULP` 오차 `0.0`)** | 2의 거듭제곱 스케일로 `int8` 반올림 왜곡을 제거하고, 필요 시 `"exact"`로 비트 단위 완전 복원 지원 |
| **1-Pass 채널 표준화 & 2속도 LR** (`10%` `residual`) | `power_l2` vs `center_std_power` vs **`center_power_l2 + head_lr_scale=0.2`** | `power_l2` `0.8900` (`F1 0.8456`) → `center_std_power` `0.9191` (`F1 0.8916`) → **`0.9256` (`F1 0.8986`)** | `1-Shot` 선형 헤드 LR을 20%로 낮춰 초기 경계를 보존하며 잔차만 보정 (`+3.56%p`) |
| **손실함수 축 (`--axis loss`)** (`10%` `residual`, 9종) | `loss_ce` vs `loss_focal_g2.0_ls` vs **`loss_cw_effective`** | `loss_ce` `0.9159` (`F1 0.8881`), `loss_focal_g2.0_ls` `0.9223` (**`F1 0.8981`**), **`loss_cw_effective`** **`0.9256`** (`Val 0.9196`) | 단일 명령으로 9종 손실 비교표(`loss_comparison.md`) 생성 |
| **활성화함수 축 (`--axis activation`)** (`10%` `mlp`, 7종) | `act_relu`, `leaky_relu`, `elu`, `gelu`, `silu`, `mish`, `act_smooth` | `act_relu` Test **`0.9223`** (`F1 0.8915`), `act_smooth` Val **`0.9068`** (`Test 0.9061`) | 공유 캐시 적중 시 7종 전체 **`8.46s`** 완료 (`activation_comparison.md`) |

---

## 2. 팀원 실행 가이드라인 (로컬 CPU / Kaggle GPU)

### 1) 로컬 환경 설정 및 단위 테스트
```bash
# Linux / macOS
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest tests -q

# Windows
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest tests -q
```

### 2) 권장 실험 실행 순서
1. Split CSV 경로와 이미지 파일 누락 여부를 먼저 확인해 주세요.
   ```bash
   python scripts/run_experiments.py --check-split --check-files
   ```
2. **선언형 Grid Search (`--axis grid --shared-cache`)** 로 검증된 ** 정예 16개 조합**을 한 번에 비교해 보시는 것을 권장합니다. 첫 실행 시 증강 피처 뱅크(`3x AugBank`)까지 포함한 번들을 디스크(`_feature_cache/`)에 저장하므로 이후 재실험이 매우 빠릅니다.
   ```bash
   # 16조합 일괄 탐색 (멀티코어 CPU 자동 병렬화, 직접 지정 시 --workers 8)
   python scripts/run_experiments.py --axis grid --shared-cache --out-dir outputs_grid

   # 빠른 1차 스크리닝 + 병렬 탐색 (검증 하위 조합 조기 탈락)
   python scripts/run_experiments.py --axis grid --shared-cache --halving --out-dir outputs_fast

   # 계층형 K-Fold 교차검증 포함 탐색 (예: 5-Fold CV)
   python scripts/run_experiments.py --axis grid --shared-cache --k-folds 5 --out-dir outputs_kfold
   ```
3. **단일 축 비교 (`--axis loss`, `--axis activation`, `--axis compare`)**:
   ```bash
   # 손실함수 9종 비교 (loss_comparison.md + comparison_loss.png 자동 생성)
   python scripts/run_experiments.py --axis loss --shared-cache --workers 4 --out-dir outputs_loss

   # 활성화함수 7종 비교 (activation_comparison.md + comparison_activation.png 자동 생성)
   python scripts/run_experiments.py --axis activation --shared-cache --workers 4 --out-dir outputs_act

   # Before vs After 단계별 프리셋 비교
   python scripts/run_experiments.py --axis compare --shared-cache --fast-cpu --out-dir outputs
   ```

> GPU 환경(Kaggle 등)에서는 [`notebooks/kaggle_fc_pipeline.ipynb`](notebooks/kaggle_fc_pipeline.ipynb)를 올려 위에서 아래 순서대로 실행하시면 표와 학습 곡선까지 한 번에 확인하실 수 있습니다.

---

## 3. 정예 그리드 서치 기법 안내 ([`configs/grid.py`](configs/grid.py))

[`configs/grid.py`](configs/grid.py)의 `GRID` 리스트 값만 수정하시면 코드 수정 없이 원하시는 조합으로 그리드 서치를 수행하실 수 있습니다. 기본 `GRID`에는 실측 효율이 입증된 **16개 기법**(`head_type` 2 × `mix_mode` 2 × `optimizer_mode` 2 × `class_weight_mode` 2)을 배치해 두었습니다.

| 분류 | 기본 탑재 옵션 (`configs/grid.py`) | 설계 요약 (모두 백본 100% 동결) |
| :--- | :--- | :--- |
| **이미지 전처리** (`EXIF` / `eval_resize_mode`) | EXIF 보정 + `"squash"` (선택: `"center256"`) | `ImageOps.exif_transpose`로 회전 태그를 자동 정렬하며, 전체 프레임 단서를 보존하는 `Resize((224,224))`를 기본 적용합니다 |
| **특징 풀링** (`pool_mode`) | `"norm_multiscale"` (선택: `"avg"`) | `layer3`(256D)과 `layer4`(512D)를 각각 L2 균형 정규화해 결합함으로써 질감·의미 피처를 모두 활용합니다 |
| **임베딩 정규화** (`feature_norm_mode`) | `"power_l2"` (선택: `"center_power_l2"`, `"center_std"`, `"center_std_power"`, `"l2"`) | 부호 제곱근 `Power-L2`를 기본 적용하며, 1-Pass 학습셋 평균·표준편차 정규화(`center_power_l2`·`center_std_power`)로 확장 가능합니다 |
| **분류 헤드 · 활성화** (`head_type`, `activation`) | `"residual"`, `"mlp"` / `smooth`, `relu`, `leaky_relu`, `elu`, `gelu`, `silu`, `mish` | 비선형 경계 학습에 유리한 2층 MLP 및 잔차 어댑터 FC 헤드와 7종 활성화함수를 선택할 수 있습니다 |
| **선형 초기화 · 2속도 LR** (`warm_start_ridge`, `head_lr_scale`) | `0.5` / `1.0` (선택: `0.2`, `0.0`) | 역전파 전 균형 Ridge 초기화로 출발점을 잡고, `head_lr_scale`로 1-Shot 선형층 대비 어댑터 학습률을 조절합니다 |
| **다중 뷰 증강 캐시** (`use_aug_bank` / `aug_mode`) | `True` (`aug_repeats=3`, `"rrc_jitter"`) | `RandomResizedCrop`·`Flip`·`ColorJitter` 임베딩을 3배수로 추출하며, `trivial`·`randaugment`·`erasing`·`affine`·`resize256_crop224`도 선택 가능합니다 |
| **혼합 증강** (`mix_mode`) | `"cutmix"`, `"both"` (`mixup+cutmix`) | CutMix·Mixup을 수행합니다 (`label_smoothing=0.05`) |
| **불균형 보정** (`class_weight_mode` / `logit_adj_tau`) | `None` (자동 `logit_adj_tau=0.5`) ↔ `"inv_sqrt"` (`tau=0.0`) | 두 방식이 서로 중복 과보정되지 않도록 자동 상호 배타 규칙으로 비교합니다 |
| **옵티마이저 · 스케줄러 · SWA** | `"adamw"`, `"calibrated"` / `"warmup_cosine"` / `swa_epochs=4` | AdamW·시간축 곡률 보정 옵티마이저(`Decoupled Decay`), Warmup Cosine 감쇠, 후반부 **SWA**·`ModelEMA`를 적용합니다 |
| **특징 캐시 양자화** (`compress_cache`) | `True` (2의 거듭제곱 `int8`, `4×` 압축) / `"exact"` (`0-ULP` 복원) / `False` | `run_cached` 실행 시 2의 거듭제곱 스케일 `int8` 캐시 또는 비트 완전 복원(`"exact"`) 모드를 선택할 수 있습니다 |
| **교차검증 · 평가** | `--k-folds K`, `eval_tta_mode="flip2"`, [`evaluate_ensemble`](fcft/evaluate.py) | `test` 세트를 격리한 계층형 **K-Fold CV**와 캐시 TTA·다중 모델 앙상블을 지원합니다 |

---

## 4. 비교 원칙 및 세부 문서
- **비교 원칙**: 모든 탐색과 K-Fold 검증은 `train`/`val`로만 수행하시고, `test` 평가는 최종 선정 모델이나 Top-K 앙상블에서만 [`evaluate`](fcft/evaluate.py)/[`evaluate_ensemble`](fcft/evaluate.py)로 1회 실행해 주세요.
- **세부 문서**: [아키텍처·모듈 맵](docs/ARCHITECTURE.md) · [실험 축·CLI·Grid 전체 가이드](docs/EXPERIMENTS_GUIDE.md) · [새 실험 확장·테스트 가이드](docs/CONTRIBUTING.md)

