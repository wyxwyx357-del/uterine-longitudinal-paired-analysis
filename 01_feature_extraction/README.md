# 01 — Feature extraction

本模块负责正式的 outcome-blind 测量主链：

```text
(video + annotation + pose.npz)
        OR
(a0_tracks_cache + a0_layout_cache [+ optional a0_spacetime_cache])
        ↓
Frozen A0 / V1 measurement runtime
        ↓
V2 six primary measurements
        ↓
QC / status / provenance
        ↓
FINAL_DYNAMIC_FEATURES_V2.csv
```

病例数完全由 `manifest` 行数决定，不写死 40、273 或其他队列规模。
动态测量阶段不读取妊娠结局，也不调用分类器或 AUC 分析。

## Formal V2 measurement entry

唯一正式 V2 测量入口：

```bash
python 01_feature_extraction/run_v2_measurement.py \
  --manifest <manifest.csv> \
  --work-dir <new_work_dir>
```

该入口只做输入契约校验和子进程编排，不包含任何追踪或特征数学公式。
内部顺序固定为：

```text
run_feature_extraction.py --skip-r2 --no-compat-auto-features
        ↓
run_v2_frozen_batch.py
```

其中 `run_feature_extraction.py` 只是冻结 V1/A0 底层执行器，不再作为最终
V2 发表特征入口。通用 V2 导出器读取仓库内跟踪的：

```text
v2_shadow/V2_FROZEN_SEMANTIC_SPEC.json
```

因此不依赖本机历史 `outputs/.../V2_FEATURE_SPEC.json`。

正式 V2 产物位于：

```text
<work-dir>/v2/FINAL_DYNAMIC_FEATURES_V2.csv
<work-dir>/v2/V2_ADDITIONAL_FEATURES.csv
<work-dir>/v2/V2_FEATURE_SPEC.json
<work-dir>/v2/V2_FREEZE_VERIFICATION.json
<work-dir>/v2/V2_FEATURE_FREEZE_REPORT.md
```

## Formal input contract

每个 manifest 行必须满足下列两种路径之一。

### Path A — fresh A0

需要：

```text
video
annotation
pose
```

其中 `pose.npz` 必须与冻结 A0 的时间轴一致，并包含：

```text
time_s
poses
pose_epoch
```

可选：

```text
pose_valid
```

冻结 A0 会在本次工作目录中生成匹配的：

```text
tracks.npz
layout.npz
spacetime_2s.npz
```

fresh A0 追踪需要 CUDA-enabled OpenCV with CUDA Sparse PyrLK。
当前仓库不以其他历史 global-motion/rigid 实现替代正式 `pose.npz` 输入。

### Path B — existing A0 caches

至少需要成对提供：

```text
a0_tracks_cache
a0_layout_cache
```

可以同时提供：

```text
a0_spacetime_cache
```

若未提供 spacetime cache，冻结 V1 runtime 会从匹配的 tracks + layout
计算 `spacetime_2s.npz`。

只提供 `a0_spacetime_cache` 而缺少 matching tracks/layout 时，正式 V2
入口会直接报错；不会静默降级或把该病例伪装成 0。

复用完整 A0 缓存的路径与 V2 数值计算/单元测试不执行视频追踪，因此
不需要实际运行 CUDA Sparse PyrLK。若代码以 GitHub ZIP 等无 `.git` 元数据的
形式运行，普通 V2 导出会将 Git provenance 记录为 unavailable；显式
integrity-baseline 模式仍保持严格 Git/SHA 门禁。

## Frozen V1/A0 runtime

底层 integrated runtime 保持：

```text
frozen_runtime_20261126/
```

版本：

```text
UTERINE_DYNAMIC_FINAL_BATCH_20261126_V1
```

锁文件：

```text
PIPELINE_ORCHESTRATION_LOCK.json
frozen_runtime_20261126/SOURCE_LOCK.json
frozen_runtime_20261126/FINAL_PIPELINE_SPEC.json
```

不要修改冻结 runtime，也不要从 `wave_features/`、`m1/frozen_source/`、
`tracking/` 等历史来源目录重新拼装另一条生产主链。

## Final six primary measurements

正式 V2 primary measurement 固定为：

- `v2_anterior_robust_amplitude`
- `v2_posterior_robust_amplitude`
- `anterior_ER_mean_paired`
- `posterior_ER_mean_paired`
- `record_MSE_time_equal`
- `v2_bilateral_corr_zero`

`record_MSE_time_equal` 的公开名称为：

```text
Inter-wall Energy-Ratio Mean Squared Difference (ER-MSD)
```

它不是 multiscale entropy。

V1 amplitude 只保留为历史参考/QC，不与 V2 robust amplitude 同时作为独立
primary predictors。

## Non-primary / archived measurements

以下实现和历史结果保留，但不与六项 primary measurements 平级：

- `M1`：exploratory；
- `R2_frequency_cpm`：outside final primary analysis / engineering archive；
- centered pair-length：exploratory；
- `v2_shadow/` 中的 shadow/perturbation 代码：validation/provenance。

尤其不要删除：

```text
frozen_runtime_20261126/r2_frozen/
```

它仍属于冻结源码与审计链。正式 V2 入口默认 `--skip-r2`。

## Independent source archives

为可追溯性，仓库仍保留：

- `tracking/`：独立 P3/radial tracking 迁移源码；
- `wave_features/`：A0/radial wave research package；
- `m1/frozen_source/`、`er_mse/frozen_source/`：功能分类副本；
- `frozen_m1_mse_bundle/`：原 import 路径结构；
- `r2_frequency/`：R2 历史/冻结来源记录。

这些用于审计、验证和来源追溯，不取代正式 V2 主入口。

## QC, missingness and provenance

正式输出同时保留必要的 status、failure reason、有效支持和来源信息。

```text
measurement failure != zero
missing_policy = leave blank/NaN; never replace with zero
outcomes_read = false
```

不得根据 AUC、P 值或妊娠结局修改追踪参数、阈值或特征定义。

## Downstream clinical analysis

`02_longitudinal_analysis/` 是可选的 downstream clinical analysis 模块。
它可以读取冻结后的 V2 特征表与外部临床表，但不属于本模块正式测量主链，
`run_v2_measurement.py` 不会调用该目录下的分类器、AUC或结局分析。

## Synthetic tests

```bash
python -B 01_feature_extraction/v2_shadow/test_shadow.py
python -B 01_feature_extraction/v2_shadow/test_v2_frozen_export.py
python -B 01_feature_extraction/v2_shadow/test_v2_frozen_batch.py
python -B 01_feature_extraction/test_run_v2_measurement.py
```

新增入口测试只使用合成标识符和临时空文件，不读取患者数据、真实视频或临床结局。
