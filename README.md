# 行人检测与属性识别系统

基于 **YOLOv8、PyTorch 与 FastAPI** 的视频智能分析 Demo。系统支持视频上传与自动转码，可检测行人、自行车和汽车，并对行人识别性别、年龄段、朝向及背包状态；分析结果通过 Web 页面与视频同步展示。

本项目为个人实践项目，独立完成属性模型训练、效果评估、后端服务、视频处理与前端可视化。

## 演示

- [![项目视频演示]](https://www.bilibili.com/video/BV18hyZzVEeN/)
> 点击图片跳转B站查看完整演示讲解


- [性能测试结果] 见benchmark测试结果.png

## 主要功能

- 检测行人、自行车和汽车
- 识别行人性别、年龄段、朝向和背包状态
- 视频上传、格式检查及 H.264/HLS 转码
- 检测框与视频时间戳同步回放
- 当前画面人数及属性统计看板
- GPU 批量推理、后台任务队列和 JSONL 增量存储
- NVIDIA NVENC 硬件转码与 CPU 回退

## 模型与评估结果

属性模型基于 **PA-100K** 数据集训练，使用 ResNet18 作为骨干网络，并将任务拆分为二分类 Head（性别、背包）与多分类 Head（年龄、朝向）。针对过拟合和类别不平衡，训练中采用 ASL、类别加权交叉熵、动态阈值、数据增强、学习率调度和 Early Stopping。

在 PA-100K 的 10,000 张测试图像上：

| 指标 | 结果 |
| --- | ---: |
| Macro mAP | **78.40%** |
| 性别 Macro F1 | **87.52%** |
| 朝向 Macro F1 | **84.47%** |
| 背包 Macro F1 | **78.63%** |
| 年龄 Macro F1 | **64.11%** |

年龄属性受类别分布不平衡、低分辨率和细粒度特征不足影响，仍是当前模型的主要优化方向。完整分类指标与混淆矩阵见 [`eval/`](eval/)。

## 工程性能

在 RTX 4090D 上，以 5 FPS 采样分析 1080P、25 FPS 视频，重复测试 3 次：

| 指标 | 平均结果 |
| --- | ---: |
| 30 秒视频分析耗时 | **5.06 秒** |
| 相对实时速度 | **5.95×** |
| 采样帧处理速度 | **29.77 FPS** |
| 单采样帧耗时 | **33.76 ms** |
| PyTorch 峰值分配显存 | **554.78 MB** |

测试包含视频解码、YOLO 检测、行人裁剪和属性识别，不包含模型加载与预热。完整环境、测试口径和分项耗时见 [`benchmark_output/benchmark_report.md`](benchmark_output/benchmark_report.md)。

## 系统流程

```text
上传视频 → FFmpeg 转码 → 固定频率采样 → YOLOv8 目标检测
         → 行人裁剪与属性识别 → JSONL 结果存储 → Web 同步回放
```

## 技术栈

- 模型：PyTorch、Torchvision、Ultralytics YOLOv8
- 服务：FastAPI、Uvicorn
- 视频：OpenCV、FFmpeg / FFprobe、HLS
- 前端：HTML、CSS、JavaScript、Canvas

## 快速开始

### 1. 安装环境

推荐使用 Python 3.10+。请先安装 FFmpeg，并确保 `ffmpeg` 和 `ffprobe` 可在命令行中使用。

```bash
python -m venv .venv
```

Windows：

```powershell
.venv\Scripts\Activate.ps1
```

Linux / macOS：

```bash
source .venv/bin/activate
```

安装运行依赖：

```bash
pip install fastapi "uvicorn[standard]" python-multipart opencv-python torch torchvision ultralytics numpy pillow
```

如需训练或评估属性模型，再安装：

```bash
pip install pandas scikit-learn matplotlib seaborn
```

### 2. 准备模型

将以下权重放在项目根目录：

```text
attr_model.pth   # 本项目训练的属性模型权重
yolov8m.pt       # YOLOv8 检测权重
```

权重路径可在 `config.py` 中修改。模型权重未随仓库提供时，请在此处补充 GitHub Release 或网盘下载地址。

### 3. 启动服务

```bash
python app.py
```

访问 <http://127.0.0.1:8000>，上传视频并等待转码与分析完成。

## 项目结构

```text
.
├── app.py                    # Web 服务与视频推理流程
├── train_attr_model.py       # 属性模型、数据集与训练逻辑
├── benchmark_performance.py  # 工程性能测试
├── config.py                 # 路径、训练与推理配置
├── index.html                # 前端页面
├── eval/                     # 测试集指标、预测结果与混淆矩阵
├── benchmark_output/         # 性能测试结果
└── 演示视频和截图/             # 项目演示素材
```

## 说明

- 属性识别结果属于模型预测，会受到遮挡、光照、清晰度、视角及数据分布影响。
- 本项目用于学习与技术验证，不应直接用于身份认定或其他高风险自动化决策。
- PA-100K 数据集、YOLO 权重及其他第三方资源需遵循各自的许可协议。

