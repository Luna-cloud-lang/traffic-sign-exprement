# 智路识标

**基于改进YOLOv8的交通标志检测系统** · Windows 本地版 · GTSDB 静态图片

![Python](https://img.shields.io/badge/Python-3.13.5-356d9d)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-e64a24)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.3.221-3754c5)
![Vue](https://img.shields.io/badge/Vue-3.5-00856c)
![Flask](https://img.shields.io/badge/Flask-3.1-263749)
![SQLite](https://img.shields.io/badge/SQLite-local-36789e)

上传一张道路图片，查看目标位置、中文类别与置信度。也可以批量导出 ZIP，在同一张图上比较 YOLOv8n 和 YOLOv8-EPW，并检索本机历史、下载 Excel。训练集、验证集均来自 GTSDB。

[Windows 详细手册](README.txt) · [测试报告](docs/TEST_REPORT.md) · [数据说明](datasets/README.md) · [实验数据](docs/experiments) · [任务记录](TASKS.md)

> 项目用于毕业设计和算法实验。短轮次权重有明显漏检，不能用于真实驾驶决策。仓库不分发数据集、权重和个人历史记录。

## 快速部署

**用 PyCharm 打开整个项目**，按 [PYCHARM.txt](PYCHARM.txt) 选择已有的 `.venv-gpu\Scripts\python.exe` 或 `.venv\Scripts\python.exe`，运行根目录 [run.py](run.py)，点击控制台中的图片检测链接。附权重的本地包已包含前端构建和 GTSDB 实验模型，首次使用纯源码需先安装依赖并准备权重。

已有本机环境时运行 `start.bat`，打开 [工作台](http://127.0.0.1:5050/) 或 [模型管理与训练记录](http://127.0.0.1:5050/#models)。新电脑先安装 Python 3.13.5 x64 与 Node.js 24，在项目根目录的命令提示符执行以下命令。

```bat
install.bat
start.bat
```

NVIDIA 加速可另运行 `install_gpu.bat`。它使用独立 .venv-gpu，下载 PyTorch 官方 CUDA 12.8 包。启动和训练脚本优先选择可用的 GPU 环境。程序不会拉取预训练权重或数据集。

### 准备 GTSDB 并训练

在 [官方存档](https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html) 取得 FullIJCNN2013.zip，保留下载文件。在根目录执行以下命令，已经转换过的项目跳过解包与转换。

```bat
call .venv\Scripts\activate.bat
python -m scripts.unpack "%USERPROFILE%\Downloads\FullIJCNN2013.zip"
python -m scripts.prepare
python -m scripts.check_labels
train_gtsdb.bat --variant epw --epochs 100 --imgsz 640 --batch 4
```

手工调用 Python 时，GPU 环境用 `call .venv-gpu\Scripts\activate.bat`。每次训练单独写入 runs。首次训练自动复制 best.pt 到 weights，之后保留同名旧文件并为新权重添加实验标识。请明确选择要使用的文件。

```bat
python train.py --variant base --epochs 100 --imgsz 640 --batch 4
python val.py --weights weights\yolov8-epw.pt --split val
python predict.py --weights weights\yolov8-epw.pt --source datasets\gtsdb\images\val\00012.png
python export.py --weights weights\yolov8-epw.pt --imgsz 640
python ablation.py --variants base epw --epochs 100
python ablation.py --epochs 100
python -m unittest discover -s tests -v
```

最后两条消融命令分别运行两个端点和完整八组。上述 100 轮是正式实验命令示例。实际运行轮次见下表。

## 系统结构

```mermaid
flowchart TD
    A["GTSDB 全景图与标注"] --> B["按图片划分与标签校验"]
    B --> C["YOLOv8n 与 EPW 训练器"]
    C --> D["本地检测权重"]
    C --> E["验证、图表与实验导出"]
    F["Vue 3 · Element Plus · ECharts"] --> G["Flask API"]
    G --> H["单图与批量队列"]
    D --> I["PyTorch 与 OpenCV"]
    H --> I
    I --> J["SQLite 与结果图片"]
    J --> G
    E --> G
```

开发时 Vite 运行于 5173，Flask 监听本机 5050。部署时由 Flask 同源提供前端构建产物与 API。加载权重限定在本地可信目录，任务与数据均留在本机。

## 模型与训练

| 因素 | 实现 | 作用范围 |
|---|---|---|
| E | [C2f_EMA](algorithm/layers.py) | 主干四个 C2f 后接分组坐标注意力与局部卷积，通过跨空间双向聚合对特征加权 |
| P | [四尺度 YAML](algorithm/configs/yolov8-epw.yaml) | 上采样融合浅层 P2，再自底向上融合 P3、P4、P5，步长 4、8、16、32 |
| W | [WIoU v3](algorithm/wiou.py) | 正样本框回归，保留 DFL、分类损失和原始任务对齐分配器 |

[集成代码](algorithm/integration.py) 固定 Ultralytics 8.3.221。EPWTrainer 在构建模型时注册 C2f_EMA，借用原生 C2f 的宽深缩放和节点路由，再按 YAML 索引实例化注意力模块。通过 EPWModel.init_criterion 真正替换框损失。请使用项目入口，直接调用外部 yolo 命令不会自动装配自定义训练器。

令 $L=1-\mathrm{IoU}$，用训练期指数滑动均值 $\bar L$ 定义离群度 $\beta=L^*/\bar L$。星号表示停止梯度。WIoU v3 的逐框项为

$$
L_{W}=\frac{\beta}{\delta\alpha^{\beta-\delta}}\exp\left(\frac{\rho^2}{(c^2)^*}\right)L
$$

其中 $\rho$ 是两框中心距离，$c$ 为最小外接矩形对角线长度。采用 $\alpha=1.9$、$\delta=3$，均值更新半衰期 7000 次。实现对分母做数值保护，按分配器的正样本得分加权归一。测试在原生框损失被禁止调用时执行训练反传，检查滑动均值、DFL、四个注意力层梯度和验证时的冻结行为。

## 数据与实测

在官方前 600 张图中优先保护稀有类别，按 seed 42 整图划分。原始 1,213 行中有一行完全重复，保留 1,212 个框。按 43 个细类评估，区别于历史竞赛的分组评测。

| 集合 | 图片 | 有效框 | 覆盖类别 | 用途 |
|---|---:|---:|---:|---|
| 训练 | 510 | 716 | 43 | 模型优化和增强 |
| 验证 | 90 | 135 | 41 | 选择检查点，缺 ID 31 和 37 |
| 保留测试 | 300 | 361 | 38 | 未用于调参与本文计分 |

**GTSDB 验证集结果**。P、R、F1、mAP 为 0 到 1 的小数。CPU 使用 320 输入，FPS 用单图预处理、推理和后处理总时长计算。GFLOPs 由 THOP 估算。

| 模型 | 轮数 | P | R | F1 | mAP50 | mAP50-95 | 参数量 | GFLOPs | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 1 | 0 | 0 | 0 | 0 | 0 | 3,019,233 | 2.060 | 93.54 |
| YOLOv8-EPW | 1 | 0 | 0 | 0 | 0 | 0 | 3,025,364 | 3.389 | 53.12 |
| YOLOv8-EPW | 10，选第 8 轮 | 0.4839 | 0.0393 | 0.0727 | 0.0494 | 0.0295 | 3,025,364 | 3.389 | 50.98 |
| YOLOv8-EPW · RTX 5070 Laptop，640 输入 | 从上行最佳权重微调 12 轮 | 0.4067 | 0.2853 | 0.3353 | 0.2320 | 0.1603 | 3,025,364 | 13.557 | 72.78 |

最后一行使用 GTSDB 验证集单独复验。初始权重、输入尺寸、优化器配置和设备与单轮实验有差异，无法从这组结果单独推断某一模块的贡献。验证时的召回率仍低，不能用于交通安全决策。

![GPU 微调 12 轮的训练与验证曲线](docs/experiments/gpu/results.png)

[GPU 逐轮数据](docs/experiments/gpu/results.csv) · [复验指标](docs/experiments/gpu/metrics.xlsx) · [PR 曲线](docs/experiments/gpu/BoxPR_curve.png) · [混淆矩阵](docs/experiments/gpu/confusion_matrix.png)

两个单轮端点的速度来自[同一进程的复验](docs/experiments/speed-cpu.csv)。[完整八组短实验](docs/experiments/one-epoch/metrics.csv)含各自训练结束时的计时，运行负载与复验不同。八组单轮精度均为零，无法据此判定模块收益。第 10 轮末的指标与[最佳权重复验](docs/experiments/epw-10-cpu.csv)不同。正式长轮次八组实验和保留测试集成绩均未填报。

![10 轮 EPW 训练与验证曲线](docs/experiments/results.png)

[PR 曲线](docs/experiments/BoxPR_curve.png) · [混淆矩阵](docs/experiments/confusion_matrix.png) · [消融图](docs/experiments/one-epoch/comparison.png) · [Excel](docs/experiments/one-epoch/metrics.xlsx) · [640 结构统计](docs/structure-640.csv)

## 真实界面截图

下图为本机首次运行时的空库和缺权重提示。

![工作台](docs/screenshots/dashboard.jpg)
![图片检测](docs/screenshots/image.jpg)

训练完成后的模型管理、真实单图测试和图鉴见下图。单图 00012.png 在置信度 0.25 下漏检，原样保留页面结果。

![训练记录](docs/screenshots/training.jpg)
![真实验证图片检测](docs/screenshots/validation.jpg)
![图鉴](docs/screenshots/atlas.jpg)

## 参考资料

- [GTSDB 官方主页与原论文信息](https://github.com/houbensebastian/GermanTrafficSignBenchmarks)
- [Ultralytics v8.3.221](https://github.com/ultralytics/ultralytics/tree/v8.3.221)
- [Efficient Multi-Scale Attention Module with Cross-Spatial Learning](https://arxiv.org/abs/2305.13563)
- [Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing Mechanism](https://arxiv.org/abs/2301.10051)
- [PyTorch 官方历史版本与 CUDA 安装组合](https://pytorch.org/get-started/previous-versions/)

源码保持本地 Git 仓库。发布前请确认账号、仓库、可见范围，并核对上游依赖和数据集的使用及再分发条件。

## GTSDB 100 轮对照更新

两组 100 轮训练已完成。[验证指标和逐轮记录](docs/experiments/gtsdb-100/GTSDB-100.xlsx) · [验证曲线](docs/experiments/gtsdb-100/comparison.png)。EPW 的 mAP50 提高 6.07 个百分点，召回率下降 4.81 个百分点。
