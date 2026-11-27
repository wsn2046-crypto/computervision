# 팀원 확장 및 테스트 가이드 (`CONTRIBUTING`)

새로운 전처리, 분류 헤드, 손실함수, 비교 실험을 파이프라인에 안전하게 추가하기 위한 실전 레시피와 규약입니다.

---

## 1. 새로운 실험 추가 4가지 레시피

### ① 새 이미지 증강 프리셋 추가 (`aug_mode`)
1. [`fcft/data.py`](../fcft/data.py)의 `build_aug_transform()` 내 `presets` 딕셔너리에 키를 추가합니다.
   - 반드시 `transforms.ToTensor()`와 `transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)`를 포함하고 최종 텐서 shape `(3, 224, 224)`를 유지하세요.
2. 필요 시 [`configs/grid.py`](../configs/grid.py)의 `SUPPORTED_OPTIONS["aug_mode"]`와 [`configs/axes.py`](../configs/axes.py)의 `TRANSFORM_EXPERIMENTS`에도 등록합니다.

### ② 새 분류 헤드 또는 정규화 레이어 추가
1. [`fcft/model.py`](../fcft/model.py)에 `nn.Module` 클래스를 정의하고 `build_head()` 분기에 연결합니다.
2. **주의 — `FeatureCenterNormLayer`처럼 train 통계가 필요한 레이어**:
   - `fit_stats(raw_features)` 메서드를 구현하고 [`fcft/train.py`](../fcft/train.py)의 `_fit_head_center_stats()`에서 호출되도록 연결하면 `val`/`test` 데이터 누수 없이 동작합니다.
3. **체크포인트 복원 확인**: `build_head()`에 새 kwargs가 필요하면 `head_kwargs` 딕셔너리를 통해 전달하세요 (`best.pt` 및 `model_from_checkpoint()`가 자동으로 저장·복원합니다).

### ③ 새 손실함수 · 활성화함수 프리셋 추가
- **손실 프리셋**: [`fcft/grid.py`](../fcft/grid.py)의 `LOSS_PRESETS`에 키를 추가하고 [`configs/axes.py`](../configs/axes.py)의 `LOSS_SPECS`에 항목을 추가하면 `--axis loss`와 `--axis grid`에서 동시에 사용할 수 있습니다.
- **활성화함수**: [`fcft/accel.py`](../fcft/accel.py)의 `build_activation()` 공개 인터페이스를 통해 `"smooth"`(학습형 `"smooth_learn"`/`learnable_leak=True` 지원), `"relu"`, `"leaky_relu"`, `"elu"`, `"gelu"`, `"silu"`, `"mish"`를 바로 쓸 수 있습니다.

### ④ 새 비교 축(`--axis`) 또는 Grid 조합 추가
- 단일 축 비교 실험을 추가할 때는 [`configs/axes.py`](../configs/axes.py)에 엔트리를 추가합니다.
- **중요 (Windows `spawn` 직렬화 규약)**:
  - 팀원 PC(Windows)에서도 `--workers N` 병렬 실행이 깨지지 않도록 `optimizer`·`scheduler` 인자에 **`lambda` 클로저를 쓰지 말고** 반드시 [`fcft/grid.py`](../fcft/grid.py)의 `OptimizerFactory` / `SchedulerFactory`(또는 최상위 함수/클래스)를 사용하세요.
  - `python -c "import pickle; from configs import axes; pickle.dumps(axes.LR_EXPERIMENTS)"`가 오류 없이 통과해야 합니다.

---

## 2. 지켜야 할 파이프라인 불변식

1. **백본 동결 유지**: `build_backbone()`의 `ResNet18` 파라미터(`requires_grad=False`)와 BatchNorm 통계(`_freeze_bn_stats`)는 수정하지 않습니다.
2. **Test 세트 격리**: 하이퍼파라미터 탐색(`grid`, `loss`, `activation`)과 `kfold`는 항상 `train`/`val`만 사용하며, `test` 평가는 최종 단계에서 `evaluate()`/`evaluate_ensemble()`로만 실행합니다.
3. **데이터 누수 차단**: 평균/표준편차 통계(`FeatureCenterNormLayer`, `ChannelStandardizer`)와 1-Shot 초기화(`_warm_start_head`)는 반드시 `train` 분할 데이터로만 맞춥니다.

---

## 3. 변경 후 검증 체크리스트

코드를 수정한 뒤 PR/공유 전에 아래 회귀 테스트 스위트(목적별 4종)를 실행해 전수 통과를 확인하세요.

```bash
# Linux / macOS
python -m pytest tests -v

# Windows
py -3.12 -m pytest tests -v
```

| 테스트 파일 | 검증 범위 |
| :--- | :--- |
| [`tests/test_accel_core.py`](../tests/test_accel_core.py) | 네이티브 바이너리(`.so`/`.dll`) 및 코어 번들 로드, 1-Shot 솔버, 압축 뱅크, 멀티스레드 서술자 안전성, 직렬화 |
| [`tests/test_data_cache.py`](../tests/test_data_cache.py) | EXIF 보정, 흑백 변환, `inspect_split`/`--check-split`, `MultiPoolResNet18` 정합성, 디스크 캐시 격리, `fast_cpu` |
| [`tests/test_core_pipeline.py`](../tests/test_core_pipeline.py) | 헤드/풀링/손실함수, 동결 BN 불변, 학습 중단 시 `history.json` 보존, `center_std*`, `head_lr_scale`, 앙상블 |
| [`tests/test_axes_grid.py`](../tests/test_axes_grid.py) | 전체 실험 축 계약, `pickle` 직렬화, `loss`/`activation`/`compare` 리포트, Grid/Halving/K-Fold, `spawn` 멀티워커 정합성 |
