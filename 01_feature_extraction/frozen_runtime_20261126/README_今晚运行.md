# 正式运行入口

从仓库根目录依次运行：

```powershell
python 01_feature_extraction/frozen_runtime_20261126/verify_environment.py
python 01_feature_extraction/frozen_runtime_20261126/preflight_tests.py
python 01_feature_extraction/run_feature_extraction.py --manifest <manifest.csv> --work-dir <new-directory>
```

优先复用已安装的 CUDA-enabled OpenCV；不得用普通 OpenCV 覆盖。
缓存优先级：spacetime → tracks + layout → video + annotation + pose。
`mm_per_processed_pixel` 可空。正式输出为 `FINAL_DYNAMIC_FEATURES.csv`，失败值保持空值并记录原因。
`--resume` 必须匹配原输入指纹，否则使用新目录。归档脚本不属于生产链。
