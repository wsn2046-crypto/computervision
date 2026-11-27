# 아키텍처 및 내부 동작 구조 (`CNN-FineTuning-FC`)

이 문서는 동결된 `ResNet18` 백본 위에서 **FC(분류 헤드)만 빠르고 공정하게 비교 실험**할 수 있도록 설계된 `CNN-FineTuning-FC`(wsn 브랜치)의 전체 데이터 흐름, 모듈별 역할, 그리고 공개 파이프라인과 보호 코어의 경계를 설명합니다.

---

## 1. 전체 실행 흐름 (End-to-End Pipeline)

```mermaid
flowchart LR
    CSV["split.csv + 이미지"] --> DATA["fcft/data.py<br/>inspect_split / DataLoader"]
    DATA -->|"표준 루프 (standard)"| TRAIN["fcft/train.py<br/>run()"]
    DATA -->|"공유 캐시 (cached / --shared-cache)"| BUNDLE["MultiPoolResNet18<br/>_feature_cache/*.pt"]
    BUNDLE --> CACHE["assemble_from_bundle<br/>+ 3x AugBank"]
    CACHE --> MOD["fcft/model.py<br/>Norm + Head"]
    MOD --> ACCEL["fcft/accel.py -> fcft/bin/<br/>1-Shot Warm-Start · 압축뱅크 · 가속 커널"]
    ACCEL --> LOOP["fcft/train.py<br/>run_cached() + 2속도 LR + EMA/SWA"]
    TRAIN --> EVAL["fcft/evaluate.py<br/>evaluate() / evaluate_ensemble()"]
    LOOP --> EVAL
    EVAL --> REP["fcft/report.py<br/>summary.md · CSV · PNG"]
```

### 단계별 핵심 설계

1. **데이터 검증 및 전처리 ([`fcft/data.py`](../fcft/data.py))**
   - `inspect_split()`이 `split.csv`의 필수 컬럼(`path`, `label`, `split`), 클래스 개수, 실제 이미지 존재 여부를 사전 검증합니다.
   - `GarbageSplitDataset`은 이미지를 열 때 `ImageOps.exif_transpose()`로 EXIF 회전 태그를 자동 정렬한 뒤 RGB 3채널로 변환합니다.
   - 평가 리사이즈는 `"squash"`(`Resize((224, 224))`)와 `"center256"`(`Resize(256) -> CenterCrop(224)`) 두 모드를 지원합니다.
2. **동결 백본 & 다중 풀링 단일 패스 추출 ([`fcft/data.py`](../fcft/data.py), [`fcft/model.py`](../fcft/model.py))**
   - `build_backbone(fuse_conv_bn=...)`는 `ResNet18`의 모든 파라미터를 `requires_grad=False`로 동결하고 `fc`를 `nn.Identity()`로 교체합니다. 특징 추출 러너(`--shared-cache`)에서는 `fuse_backbone_conv_bn()`으로 Conv-BN 층을 추론용으로 폴딩해 추출 속도를 높입니다.
   - `MultiPoolResNet18`은 이미지 1회 통과만으로 `avg`(512D), `avgmax`(1024D), `gem`(512D), `multiscale`(768D), `norm_multiscale`(768D) 특징과 flip/zoom TTA 뷰를 동시에 추출해 디스크(`_feature_cache/bundle_<hash>.pt`)에 저장합니다.
   - CPU에서는 `torch.channels_last`(NHWC) 메모리 포맷과 `target_pools` 필터로 추출 속도를 높이고, CUDA 환경에서는 `pin_memory=True` 및 임베딩 GPU 상주(`_AUTO_COMPRESS_BYTES` 이하)로 호스트-디바이스 전송을 최소화합니다. `test` 세트 추출은 `include_test=True` 호출 시 지연 병합해 탐색 단계 비용을 줄입니다.
3. **임베딩 정규화 & 분류 헤드 ([`fcft/model.py`](../fcft/model.py))**
   - **정규화 레이어(`feature_norm_mode`)**: `"none"`, `"l2"`, `"power_l2"`, `"center_power_l2"`(학습셋 평균 제거 + Power-L2), `"center_std"`(학습셋 채널별 평균·표준편차 Z-Score + L2), `"center_std_power"`(Z-Score + Power-L2), `"spectral"` 지원.
   - **분류 헤드(`head_type`)**: `"linear"`, `"cosine"`(`CosineClassifierHead`), `"subcenter"`(`SubCenterHead`), `"mlp"`(`MLPClassifierHead`), `"residual"`(`ResidualAdapterHead`), `"dual_anchor"`(`DualAnchorHybridHead`) 지원.
   - `"mlp"`, `"residual"`, `"dual_anchor"`는 [`build_activation`](../fcft/accel.py) 팩토리를 통해 `smooth`, `relu`, `leaky_relu`, `elu`, `gelu`, `silu`, `mish` 활성화를 선택할 수 있습니다.
4. **손실함수 · 학습 루프 ([`fcft/losses.py`](../fcft/losses.py), [`fcft/train.py`](../fcft/train.py))**
   - `UnifiedClassificationLoss` 하나에서 `label_smoothing`, `focal_gamma`, `class_weights`(`inv_sqrt` / `effective`), `logit_adj_tau`, `logit_margin`, `Mixup`, `CutMix`(4D 이미지·2D 특징 모두 지원)를 조합합니다.
   - 학습 시작 시 `_init_training_head()`가 학습셋 통계(`FeatureCenterNormLayer`, `ChannelStandardizer`)를 1회 맞추고, `warm_start_ridge`가 켜져 있으면 1-Shot 닫힌 해 초기화를 수행한 뒤 에폭별 역전파를 진행합니다.
   - `head_lr_scale`(기본 `1.0`)을 조절하면 1-Shot으로 초기화된 선형/앵커 파라미터와 비선형 잔차 어댑터의 학습률을 분리(`_apply_head_lr_scale`)할 수 있습니다.
   - 학습 중 `_freeze_bn_stats()`로 동결된 백본의 BatchNorm 통계를 항상 `eval()` 상태로 잠그며, `ModelEMA` 및 후반부 `ModelSWA`를 지원합니다.
5. **평가 · 앙상블 · 리포트 ([`fcft/evaluate.py`](../fcft/evaluate.py), [`fcft/report.py`](../fcft/report.py))**
   - `evaluate()`와 `evaluate_ensemble()`는 저장된 `best.pt`의 `head_type`, `pool_mode`, `feature_mode`, `feature_norm_mode`, `head_kwargs`, `eval_resize_mode`를 자동 복원해 동일한 전처리 조건으로 평가합니다.
   - `precomputed_test=bundle`을 전달하면 이미지 재추론 없이 캐시된 Test 임베딩만으로 `none`, `flip2`, `multiview4` TTA 평가를 즉시 수행합니다.

---

## 2. 모듈별 상세 맵

| 모듈 | 주요 공개 심볼 | 책임 |
| :--- | :--- | :--- |
| [`fcft/__init__.py`](../fcft/__init__.py) | 전체 공개 심볼 51종 re-export | 패키지 단일 엔트리포인트 |
| [`fcft/data.py`](../fcft/data.py) | `inspect_split`, `build_loaders`, `MultiPoolResNet18`, `extract_shared_feature_bundle`, `assemble_from_bundle`, `predict_logits_from_test_bundle` | CSV 무결성, 전처리/증강 로더, 디스크 번들 캐시 |
| [`fcft/model.py`](../fcft/model.py) | `build_backbone`, `fuse_backbone_conv_bn`, `build_head`, `build_model`, `model_from_checkpoint`, `FeatureNormLayer`, `FeatureCenterNormLayer`, `MLPClassifierHead`, `DualAnchorHybridHead` | 동결 백본·Conv-BN 폴딩·정규화·헤드 조립 및 체크포인트 복원 |
| [`fcft/losses.py`](../fcft/losses.py) | `UnifiedClassificationLoss`, `compute_class_weights`, `compute_log_priors`, `apply_cutmix` | 불균형 보정·Focal·Smoothing·Mixup/CutMix 통합 손실 |
| [`fcft/train.py`](../fcft/train.py) | `run`, `run_cached`, `co_train_heads_cached`, `run_once_epoch`, `ModelEMA`, `ModelSWA` | 표준/캐시/다중 헤드 `bmm` 학습, 통계 fitting, 2속도 LR, 체크포인트 저장 |
| [`fcft/evaluate.py`](../fcft/evaluate.py) | `evaluate`, `evaluate_ensemble`, `load_checkpoint_model`, `predict_logits` | Test 평가, Confusion Matrix, 학습 곡선, 다중 앙상블 |
| [`fcft/grid.py`](../fcft/grid.py) | `OptimizerFactory`, `SchedulerFactory`, `LOSS_PRESETS`, `expand_grid`, `format_grid_table` | Grid 조합 확장, `spawn` 호환 직렬화 팩토리, 손실 프리셋 |
| [`fcft/kfold.py`](../fcft/kfold.py) | `build_stratified_folds`, `extract_kfold_pool_bundle`, `run_kfold` | `test` 격리 계층형 K-Fold 교차검증 |
| [`fcft/report.py`](../fcft/report.py) | `collect_summaries`, `format_markdown_table`, `format_before_after_table`, `save_summary_csv`, `plot_comparison_curves`, `select_best_by_axis` | 순위표, 증감(%p) 표, CSV, 비교 곡선 플롯 생성 |
| [`fcft/accel.py`](../fcft/accel.py) | `is_accel_available`, `FusedLinearHeadSession`, `multihead_linear_forward`, `build_activation`, `SmoothActivation`, `bounded_loss`, `AdaptiveBoundedLossGate`, `auto_tune_resilient`, `ResidualAdapterHead`, `fit_balanced_ridge_head`, `fit_closed_form_head`, `CurvatureBalancedOptimizer`, `CompressedFeatureBank`, `extract_dual_descriptors`, `calibrated_softmax`, `spectral_power_norm`, `fit_dual_anchor_prototypes` | 컴파일/암호화 코어 공개 인터페이스 |

---

## 3. 공개 코드 vs 보호 코어 라이브러리 경계

팀원들이 이미지 분류 파이프라인의 **학습·전처리·손실·모델 조립 흐름을 투명하게 공부하고 수정**할 수 있도록 대부분의 코드는 표준 PyTorch 코드로 공개되어 있으며, 전용 수치·압축·가속 연산 코어만 바이너리 계층으로 분리되어 있습니다.

| 계층 | 위치 | 역할 |
| :--- | :--- | :--- |
| **공개 실험 파이프라인** | `configs/`, `fcft/(data,model,losses,train,evaluate,grid,kfold,report).py`, `scripts/` | 팀원이 직접 읽고 수정하며 실험을 확장하는 영역 |
| **보호된 가속 코어** | [`fcft/accel.py`](../fcft/accel.py) + `fcft/bin/` (`libfc_accel.so`, `fc_accel.dll`, `core.vault`) | 플랫폼 네이티브 바이너리(`ctypes`) 및 무결성 검증 코어 번들 — `import fcft.accel` 시 자동 로드 |

---

## 4. Linux · Windows 교차 호환 설계

팀원 환경(Linux/Kaggle GPU 및 Windows 로컬) 차이를 없애기 위해 아래 세 가지 장치를 내장했습니다.

1. **플랫폼 네이티브 바이너리 자동 선택**: [`fcft/accel.py`](../fcft/accel.py)가 OS를 감지해 Linux에서는 `fcft/bin/libfc_accel.so`, Windows에서는 `os.add_dll_directory()`를 등록한 뒤 `fcft/bin/fc_accel.dll`을 자동 로드합니다.
2. **비-POSIX(`spawn`) 멀티프로세스 안전 직렬화**: [`fcft/grid.py`](../fcft/grid.py)와 [`configs/axes.py`](../configs/axes.py), [`configs/compare.py`](../configs/compare.py)의 모든 Optimizer·Scheduler 팩토리를 람다 클로저 대신 최상위 클래스(`OptimizerFactory`, `SchedulerFactory`)로 구현해 Windows `spawn` 및 Linux Python 3.12 환경에서 경고 없이 `--workers N` 병렬 실행이 가능합니다.
3. **CPU 스레드 경합 방지**: `run_cached()`는 CPU 단일 학습 시 PyTorch 스레드 수를 2 이하로 제한하고, 병렬 워커 내부에서는 워커당 스레드 1개로 고정해 컨텍스트 스위칭 오버헤드를 차단합니다.
