# 실험 실행 & 비교 가이드 (`EXPERIMENTS_GUIDE`)

동일한 `split.csv` 데이터셋 위에서 다양한 조건을 **단일 CLI 명령어**로 재현·비교하는 방법을 정리한 실전 안내서입니다.

---

## 1. CLI 전체 플래그 레퍼런스 ([`scripts/run_experiments.py`](../scripts/run_experiments.py))

```bash
python scripts/run_experiments.py [옵션]
```

| 플래그 | 기본값 | 설명 및 권장 사용 시점 |
| :--- | :---: | :--- |
| `--check-split` | `False` | 학습 없이 `split.csv` 분할 집계 및 클래스 수만 점검 |
| `--check-files` | `False` | `--check-split`과 함께 사용해 실제 이미지 파일 누락 여부까지 검사 |
| `--expected-classes` | `12` | `--check-split` 시 기대 클래스 수 검증 |
| `--axis` | `"all"` | 실행할 실험 축 선택: `all`, `lr`, `scheduler`, `transform`, `loss`, `activation`, `compare`, `grid` |
| `--split-csv` | `BASE["split_csv"]` | 사용할 분할 CSV 경로 재정의 |
| `--data-root` | `BASE["data_root"]` | 이미지 루트 디렉터리 재정의 |
| `--out-dir` | `BASE["out_dir"]` | 결과(`best.pt`, `history.json`, 요약표, PNG) 저장 루트 |
| `--num-classes` | `BASE["num_classes"]` | 클래스 수 재정의 |
| `--epochs` | `BASE["epochs"]` (`15`) | 에폭 수 재정의 |
| `--batch-size` | `BASE["batch_size"]` (`32`) | 배치 크기 재정의 |
| `--num-workers` | `BASE["num_workers"]` (`2`) | DataLoader 워커 수 (Windows 소규모 디버깅 시 `0` 권장) |
| `--shared-cache` | `False` | **권장**: 동결 백본 특징·1-Shot 초기화(`precomputed_warm_start`)·Pre-Norm 평가를 공유해 다중 실험 가속 |
| `--fast-cpu` | `False` | 표준(`standard`) 축 실험도 `backbone+avg` 조건이면 공유 캐시로 가속 |
| `--no-disk-cache` | `False` | `_feature_cache/` 디스크 저장·재로드 비활성화 |
| `--cache-dir` | `<out_dir>/_feature_cache` | 디스크 피처 번들 캐시 저장 경로 지정 |
| `--workers` | `None` (자동) | CPU 병렬 워커 수 지정 (예: `--workers 4` — Windows/Linux `spawn` 지원) |
| `--co-train` | `False` | 동일 피처 번들·아키텍처를 공유하는 다중 헤드(`linear`/`mlp`/`residual`)를 단일 배치 + `torch.bmm`으로 동시 학습 가속 |
| `--auto-tune-resilient` | `False` | 실행 전 보호 코어 내부 경량 튜너(`auto_tune_resilient`)로 `resilient_auto`·`learn_leak` 파라미터 자동 탐색 (`tuned_resilient.json` 저장) |
| `--halving` | `False` | 초반 스크리닝 후 하위 조합 조기 탈락(Successive Halving) |
| `--halving-factor` | `3` | `--halving` 시 매 라운드 생존 비율 분모(`ceil(N / factor)`) |
| `--k-folds` | `1` | `2` 이상 지정 시 `test` 격리 계층형 K-Fold CV 실행 |
| `--max-runs` / `--limit` | `None` | 최대 실행 실험 개수 제한 (`--max-runs`는 Grid 셔플 부분 샘플, `--limit`는 앞 N개) |
| `--no-skip` | `False` | 이미 완료된 실험(`best.pt`+`history.json` 존재)도 건너뛰지 않고 재실행 |
| `--no-summarize` | `False` | 실행 후 `summary.md`/CSV/PNG 자동 요약 생략 |

---

## 2. 8개 `--axis` 실험 축 한눈에 보기

| `--axis` | 정의 위치 | 실험 수 | 무엇을 비교하나요? |
| :--- | :--- | :---: | :--- |
| `lr` | [`configs/axes.py`](../configs/axes.py) (`LR_EXPERIMENTS`) | 16 | `Adam`, `AdamW`, `no_bias_decay`, `SGD(Nesterov)`, `RMSprop`, `NAdam`, `RAdam` 학습률/WD 비교 |
| `scheduler` | [`configs/axes.py`](../configs/axes.py) (`SCHEDULER_EXPERIMENTS`) | 6 | `None`, `StepLR`, `MultiStepLR`, `CosineAnnealingLR`, `Warmup+Cosine`, `ReduceLROnPlateau` 비교 |
| `transform` | [`configs/axes.py`](../configs/axes.py) (`TRANSFORM_EXPERIMENTS`) | 6 | 기본, 좌우반전, 회전15, ColorJitter, Resize256+Crop224, TrivialAugment 비교 |
| `loss` | [`configs/axes.py`](../configs/axes.py) (`LOSS_EXPERIMENTS`) | 12 | 표준 CE, Label Smoothing(`0.05`/`0.1`), Focal(`1.5`/`2.0`), 클래스 가중치(`inv_sqrt`/`effective`), `LogitAdj(+Margin)`, 상한 포화(`resilient_ce`/`resilient_cw`/`resilient_auto`) 비교 |
| `activation` | [`configs/axes.py`](../configs/axes.py) (`ACTIVATION_EXPERIMENTS`) | 7 | `ReLU`, `LeakyReLU`, `ELU`, `GELU`, `SiLU/Swish`, `Mish`, `SmoothActivation` 비교 |
| `all` | 위 `lr` + `scheduler` + `transform` | 28 | 전통적인 3개 기본 비교 축 일괄 실행 |
| `compare` | [`configs/compare.py`](../configs/compare.py) | 8 | 무규제 기준선(`compare_0_baseline`)부터 단계별 개선 기법(TTA/서술자/하이브리드) 비교 |
| `grid` | [`configs/grid.py`](../configs/grid.py) | 16 | 실측 고효율 정예 조합(`Residual/MLP × CutMix/Both × AdamW/Calibrated × InvSqrt/LogitAdj`) 탐색 |

---

## 3. 선언형 Grid Search 옵션 치트시트 ([`configs/grid.py`](../configs/grid.py))

`configs/grid.py`의 `GRID` 딕셔너리에 아래 엔진 지원 키·값을 조합해 넣으면 즉시 새로운 실험 행렬을 탐색할 수 있습니다. *(각 행의 기본 정예 후보 목록은 `configs/grid.py`의 `SUPPORTED_OPTIONS`에도 정리되어 있습니다.)*

| 키 | 엔진 전체 지원 값 (`SUPPORTED_OPTIONS` 포함) | 비고 |
| :--- | :--- | :--- |
| `pool_mode` | `"avg"`, `"norm_multiscale"` *(엔진 확장: `"avgmax"`, `"gem"`, `"multiscale"`)* | `norm_multiscale`은 `layer3`·`layer4` 균형 결합(768D) |
| `head_type` | `"residual"`, `"mlp"`, `"linear"` *(엔진 확장: `"cosine"`, `"subcenter"`, `"dual_anchor"`)* | `residual`·`mlp`가 기본 추천 |
| `activation` | `"smooth"`, `"smooth_learn"`, `"relu"`, `"leaky_relu"`, `"elu"`, `"gelu"`, `"silu"`, `"mish"` | `residual`/`mlp`/`dual_anchor`에 적용 (`smooth_learn` 또는 `learnable_leak=True` 지원) |
| `feature_norm_mode` | `"power_l2"`, `"center_power_l2"`, `"center_std"`, `"center_std_power"`, `"l2"` *(확장: `"spectral"`, `"none"`)* | `center_*`는 train 전용 통계만 fit (누수 없음) |
| `loss_mode` | `"ce"`, `"ce_ls0.05"`, `"ce_ls0.1"`, `"focal_g1.5"`, `"focal_g2.0_ls"`, `"cw_inv_sqrt"`, `"cw_effective"`, `"logit_adj_tau0.5"`, `"logit_adj_margin"`, `"resilient_ce"`, `"resilient_cw"`, `"resilient_auto"` | 프리셋 외 `loss_cap_mode`(`"fixed"`/`"mad"`/`"quantile"`), `loss_cap_tau`, `loss_cap_alpha`, `loss_cap_param` 직접 지정 가능 |
| `optimizer_mode` | `"adamw"`, `"calibrated"`, `"sgd"` | - |
| `head_lr_scale` | `1.0`, `0.2`, `0.0` 등 0 이상 실수 | `ResidualAdapterHead`/`DualAnchorHybridHead`의 1-Shot 선형층 LR 비율 (`0.0`이면 동결) |
| `mix_mode` | `"none"`, `"mixup"`, `"cutmix"`, `"both"` | - |
| `class_weight_mode` | `None`, `"inv_sqrt"`, `"effective"` | 미지정(`None`)일 때만 기본 `logit_adj_tau=0.5` 자동 활성화 |
| `scheduler` | `"cosine"`, `"warmup_cosine"`, `"step"` *(확장: `"none"`)* | - |
| `swa_epochs` | `0`, `4` 등 정수 | 후반 N에폭 SWA 가중치 평균 |
| `eval_resize_mode` | `"squash"`, `"center256"` | `squash`가 기본값 |
| `aug_mode` | `"rrc_jitter"`, `"resize256_crop224"`, `"trivial"`, `"randaugment"`, `"erasing"`, `"affine"` | `use_aug_bank=True`일 때 적용 |

---

## 4. 생성되는 산출물 구조 및 최종 Test 평가

실행이 끝나면 `--out-dir` 아래에 다음 파일들이 자동 생성됩니다.

```text
outputs_dir/
├── <experiment_name>/
│   ├── best.pt              # 검증 최고 에폭 가중치 및 메타데이터(head_kwargs, norm 통계 포함)
│   ├── history.json         # 에폭별 lr, train_loss/acc, val_loss/acc 로그
│   ├── metrics.json         # evaluate() 실행 시 생성되는 Test 정밀도/재현율/F1/혼동행렬
│   ├── confusion_matrix.png # evaluate() 실행 시 생성
│   └── curves.png           # evaluate() 실행 시 생성
├── summary.md               # 전체 실험 Best Val Acc 내림차순 Markdown 표
├── summary.csv              # CSV 내보내기
├── comparison_<axis>.png    # 축 내 실험들의 Val Accuracy / Val Loss 비교 곡선
├── best_by_axis.json        # 축별 1위 실험 요약 JSON
├── grid_summary.md          # (--axis grid) 하이퍼파라미터별 순위표
├── loss_comparison.md       # (--axis loss) 기준선(loss_ce) 대비 Δ Val Acc(%p) 표
├── activation_comparison.md # (--axis activation) 기준선(act_relu) 대비 Δ Val Acc(%p) 표
├── compare_before_after.md  # (--axis compare) 기준선 대비 Δ Val Acc(%p) 표
└── kfold_summary.md         # (--k-folds >= 2) 폴드별 평균·표준편차 표
```

### 최종 선정 모델 & Top-2 앙상블 1회 Test 평가 스니펫

탐색 중에는 `val`로만 순위를 매기고, 최종 보고 직전에만 캐시된 `test` 번들로 빠르게 1회 평가합니다.

```python
from fcft import evaluate, evaluate_ensemble, extract_shared_feature_bundle, collect_summaries

out_dir = "outputs_grid"
base_cfg = {
    "split_csv": "../CNN-FineTuning-Dataset-Split/split.csv",
    "data_root": "/path/to/garbage_classification",
    "out_dir": out_dir,
    "num_classes": 12,
}
bundle = extract_shared_feature_bundle(base_cfg, include_flip=True, include_test=True, use_disk_cache=True)
top2 = collect_summaries(out_dir)[:2]

m_best = evaluate({**base_cfg, "name": top2[0]["name"]}, tta_mode="flip2", precomputed_test=bundle)
m_ens = evaluate_ensemble(
    [{**base_cfg, "name": r["name"]} for r in top2],
    out_name="top2_ensemble",
    tta_mode="multiview4",
    temperature=1.1,
    precomputed_test=bundle,
)
print("Best Test Acc:", m_best["accuracy"], "| Top-2 Ensemble:", m_ens["accuracy"])
```
