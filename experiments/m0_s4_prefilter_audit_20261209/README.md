# M0 + S4 频带质量控制与 ≤5 cpm 预滤波审计代码与结果（供 Codex 独立代码审查）

本目录汇总了针对 1 分钟经阴道超声（TVUS）子宫动态方向谱基准 **`M0`（20 s 2D-FFT ER / ER-MSD）** 的两层结局盲态物理质控与预滤波优化代码及去标识化汇总结果：
1. **第一层（`M0 + S4`）**：基于原始未滤波 20 s 窗内去共模生理频段能量与高频杂波能量比（`S4_wave_snr_db`），在纯模拟杂波上盲态标定轻度门槛 `≥ -9.4590 dB`（杂波 P90），剔除最差约 `12.2%` 低信噪比单壁窗（双壁可测 `164/239`，较冻结 `M0` 的 `167/239` 仅减少 3 例）。
2. **第二层（`M0 + S4 + PF_seg`）**：针对真实 `spacetime_2s.npz` 中 `>5 cpm` 频段占中位 `59.0%` 能量且原 `M0` 未做时间预滤波的客观现状，参照 Huang et al. (*IEEE TUFFC* 2022) 流程顺序，在每个连续有效时间段上先施加 **4 阶零相移 Butterworth `≤5 cpm` 低通预滤波（`sosfiltfilt`）**，再按原 `M0` 20 s 2D-FFT 计算 `ER` 与 `ER-MSD`（`S4` 严格仍在原始未滤波 20 s 窗上计算）。

> **合规声明**：
> - 未修改任何冻结源码（`01_feature_extraction/`、`02_longitudinal_analysis/` 保持原样）。
> - 所有结果文件 100% 去标识化（不含任何患者 ID、姓名或个体行数据）。
> - 本分支 `audit/m0-s4-prefilter-20261209` 仅用于独立代码与方法学审查。

---

## 目录清单

```text
experiments/m0_s4_prefilter_audit_20261209/
├── README.md                                  # 本说明文档
├── code/
│   ├── run_motion_screening_blind.py          # [Stage 6] 100% 结局盲态：S4 杂波 P90 标定、等误报率对比与 239 例可测率权衡
│   ├── run_m0_s4_sensitivity_check.py         # [Stage 6b] 单阈值 M0+S4 (>= -9.459 dB) 239 例 20x5 嵌套 CV 敏感性检验
│   ├── run_prefilter_blind_benchmark.py       # [Stage 7] 100% 结局盲态：<=5 cpm 预滤波 (PF_seg vs PF_win) 合成泄漏与 239 例盲态验证
│   ├── run_final_m0_s4_pfseg_eval.py          # [Stage 7b] 唯一通过盲态门禁的 M0+S4+PF_seg 239 例 20x5 嵌套 CV 对照
│   └── run_mainline_g0_g4.py                  # 被调用的严格嵌套 CV、折内预处理、Newton L2 求解器与分层 Bootstrap 参照实现
└── results/
    ├── motion_screening_blind_results.json    # Stage 6 盲态基准输出
    ├── m0_s4_univariate_vs_m0.csv             # M0+S4 vs M0 单变量表
    ├── m0_s4_cv_performance_vs_m0.csv         # M0+S4 vs M0 嵌套 CV 性能表
    ├── m0_s4_cv_paired_vs_m0.csv              # M0+S4 vs M0 患者级配对 ΔAUC 表
    ├── m0_s4_sensitivity_summary.json         # M0+S4 患者级相关与汇总
    ├── prefilter_blind_results.json           # Stage 7 预滤波盲态验证输出
    ├── final_pfseg_univariate.csv             # M0 / M0+S4 / M0+S4+PF_seg 单变量对比
    ├── final_pfseg_cv_performance.csv         # 三版本 20x5 嵌套 CV 性能对比
    └── final_pfseg_cv_paired.csv              # 三版本患者级配对 ΔAUC 对比
```

---

## 核心结果摘要（239 例开发队列：154 临床妊娠 / 85 未妊娠）

### 1. 盲态物理验证摘要（不涉及妊娠结局）
- **S4 轻度质控（`≥ -9.4590 dB`，纯杂波 P90）**：合成测试中联合纯杂波假方向误报率下降 4.5–5 倍（保留 `92.3%` 真实行波）；真实 239 例剔除最差 `12.2%` 单壁窗，双壁可测患者 `164/239`（较 `M0` 仅少 3 例）。
- **≤5 cpm 预滤波（`PF_seg` vs `PF_win`）**：
  - `PF_win`（孤立 20 s 窗内滤波）因短窗边界效应恶化性能（纯高频泄漏能量反升 `396,000 → 563,900`），在盲态阶段直接淘汰；
  - `PF_seg`（连续有效段零相移 4 阶 Butterworth `≤5 cpm` → 20 s 2D-FFT）将纯 `>5 cpm` 泄漏能量压低 **234 倍**（`396,000 → 1,691`），强高频污染下 `1.5 cpm` 方向准确率 `81% → 100%`，等误报率（FPR=5%）检出率 `+5.5 pp`，纯净 `1–4 cpm` 波零畸变，真实 239 例零额外患者损失（`164/239`），患者级 `ER-MSD` 与 `M0+S4` 高度相关（`ρ = 0.9631`）。

### 2. 三版本 239 例 20 轮 5 折严格嵌套交叉验证对比

| 指标 | `M0`（冻结基准, `n=167`） | `M0 + S4`（`n=164`） | `M0 + S4 + PF_seg`（`n=164`） |
| --- | ---: | ---: | ---: |
| 单变量 `ER-MSD` AUC (`P`) | `0.6118` (`0.0181`) | `0.6473` (`0.0019`) | `0.6355` (`0.0043`) |
| `G4`（12 特征）`L2_NestedCV` / `FixedC01` | `0.6294` / `0.6379` | `0.6419` / `0.6499` | `0.6404` / `0.6476` |
| `G2+ER-MSD`（7 特征）`L2_NestedCV` / `FixedC01` | `0.6385` / `0.6444` | `0.6522` / `0.6577` | `0.6496` / `0.6549` |
| `G2+ER-MSD` 相对 `G1` 配对 ΔAUC [条件 95%CI] | `+0.030 [+0.002, +0.061]` | `+0.044 [+0.007, +0.083]` | `+0.039 [+0.005, +0.076]` |

### 3. 当前结论定位
- `ER-MSD` 的妊娠相关性并非主要依赖于低质量窗口或 `>5 cpm` 高频谱泄漏；在频带质量控制和高频预滤波后，该关联仍然稳定存在。
- 正式开题报告继续保留冻结 `M0`；`M0 + S4 + PF_seg` 作为下一阶段新增独立病例与多源静态融合的预设动态测量方案。
