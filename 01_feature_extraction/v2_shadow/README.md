# V2 Shadow 3+1（2026-11-30预设批次）

本目录独立于V1入口；不被正式流水线导入。无临床或结局读取、无真实视频追踪、无阈值选优或自动采纳。

固定规则与试验网格见 `protocol.py`，运行前归档为 `PRESPECIFIED_PROTOCOL.json`。主分母为26次既有A0；40行输入清单中的14行上游缺失仅记录状态和NaN。只读取已引用spacetime及其**同目录**tracks/layout，不搜索混合不同文件夹的点对。

## 当前预设批次的运行顺序

使用已核验的Python 3.10 CUDA OpenCV环境，从仓库根目录执行。新输出固定在被git忽略的 `01_feature_extraction/outputs/v2_shadow_20261130/`；`prepare.py`拒绝复用已有目录。以下脚本不提交或推送代码。

```text
python -B 01_feature_extraction/v2_shadow/test_shadow.py
python -B 01_feature_extraction/v2_shadow/prepare.py
python -B 01_feature_extraction/v2_shadow/synthetic_runner.py
python -B 01_feature_extraction/v2_shadow/real_runner.py --workers 2
python -B 01_feature_extraction/v2_shadow/null_jitter_runner.py
python -B 01_feature_extraction/v2_shadow/refresh_support.py
python -B 01_feature_extraction/v2_shadow/aggregate.py
```

合成模块全程调用冻结CUDA LK，无CPU追踪后备。真实模块仅处理内存中的既有数组。实际运行时，刚体标定完成后可并行启动真实模块；阴性抖动模块等待对应合成缓存写完后处理。

`real_runner.py`会逐例复现原V1幅度、ER、MSE、M1，再计算内存扰动。冻结M1按正式运行时相同的 `intervention('M1')` 与固定噪声常数调用。R2不运行，原V1表不覆盖。

## 口径

- ①：每截面完整run使用冻结0.5–5 cpm FFT滤波，遵循V1原生12秒样本数规则。SD为样本数加权段内SD的RMS；MAD/P90针对全部独立滤波样本集合。完整矩阵为3统计量×2空间汇总×4覆盖×2跨度×2壁。
- ②：对固定匹配截面偶各共同连续段计算signed Pearson，按`n−3` Fisher-z段间加权，再跨全部可分析截面偶等权Fisher-z；另报截面相关中位数。每段15秒、至少4点、双侧方差大于1e−12，clip为±(1−1e−7)，无低活动否决。
- `bilateral_common_duration_s`为所有可分析固定截面偶各自共同支持区间并集秒数的等权平均，另报总pair-seconds。连续活动量为各截面偶共同支持双壁MAD之较小值，再跨截面偶取中位数。
- 共同支持时长和连续活动幅值不因Pearson零方差而删除：静止控制的相关为NaN，实测活动量可为0。`refresh_support.py`对所有内存扰动统一核对这一诊断口径，并验证各特征值完全保留；不改变任何阈值或原始输入。
- ③：内外点各自段编号可不同；任一内部步无效、任一点段编号改变、pose epoch改变或pose无效均断块。每段至少15秒。3A按段中位长度中心化，3B再以真实时间作段内线性去趋势。只聚合全部可分析截面。
- ④：两种刚体标定分别产生6个固定物理阈值。标定仅用冻结CUDA追踪的实测A_filt，真值轨迹不能进入标定。单壁ATF先按截面计算有效样本比例再空间等权；双壁重叠为both-active/common-observed，另报Jaccard。
- 所有绝对一致系数为ICC(A,1)。相对误差跳过基线0并报告分母；不将缺失置零。确定性裁切与定向缺失只有1个独特实现，十种子摘要的min=max；随机删除和抖动各有10个实现。
- 刚体残差是0.25px周期性全局平移校正误差。理想纯刚体变换保持点对长度；两套标定即便非常接近也不合并。

## 交付与隐私

完整消融与逐种子结果以聚合CSV保存；两份主交付为 `V2_SHADOW_VALIDATION_REPORT.md` 和 `v2_shadow_validation_summary.json`。聚合文件不含原始标识或本地实名路径。`records_local.json`、`integrity_before_local.json`仅供本机定位和校验，不能发布。所有数据与输出均被git忽略。

原NPZ每例处理前后及最终均校验SHA-256。最终核对main引用、所有已跟踪V1源文件、冻结运行时及原工作目录，任何字节变化使交付核验失败。测量结果允许不稳定或无法计算；只有软件不变量和数据保护采用硬门禁，不把测量弱证据强行改成“无波”。
