# 北航数据挖掘导论 2026 · 课程代码

[GitHub 代码仓库](https://github.com/vogelimkafig202/BUAA-DataMining-2026-code)

包含四项必做实验与跨模态异常检测拓展。课程原始输入由有权限的课程成员自行取得，放在仓库同级的 `DM_2026_Dataset/`。使用 `Cluster.zip`、`Image_Anomaly_Detection.zip`、`weather.csv`、`thyroid.zip`，数据核对还需要 `course-report-template.zip`。同名解压目录也可读取。

## 环境

原始实验使用 Python 3.11 和 CPU。创建虚拟环境后，运行 `python -m pip install -r requirements.txt`。仅运行补充实验可另用 Python 3.14 环境及 `requirements-revision.txt`。以下命令从仓库根目录执行；完整训练会重新生成结果文件。

```powershell
python scripts/check_data.py
python -m unittest scripts.test_revision
python -m task1_clustering.run
python -m task1_clustering.study
python -m task1_clustering.brightness
python -m task2_image_anomaly.run
python -m task2_image_anomaly.patch
python -m task2_image_anomaly.optimize
python -m task2_image_anomaly.stability
python -m task2_image_anomaly.feature_cv
python -m task3_forecasting.run
python -m task3_forecasting.recurrent
python -m task3_forecasting.study
python -m task4_thyroid.run
python -m task4_thyroid.study
python -m task4_thyroid.plots
python -m extension.run
python -m extension.study
```

任务三的 `study` 生成预测和分组指标。已有预测时可运行 `python -m task3_forecasting.phases` 单独复核快变阶段。各任务结果写入对应的 `results/`。
