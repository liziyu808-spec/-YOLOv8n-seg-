# AMTC Smart Desk - YOLOv8 Segmentation 桌面物品状态记忆系统

本项目基于 YOLOv8 实例分割模型，实现桌面收纳场景中的物品识别、盒内/桌面状态判断、关键事件记录，以及结合多模态大模型与 DeepSeek 的桌面记忆问答。项目包含在线实时检测和离线视频处理两部分。

## 项目功能

- 使用 YOLOv8n-seg 对桌面物品和收纳盒进行实例分割。
- 支持 9 类目标：`book`、`box_blue`、`box_green`、`box_red`、`card`、`drink`、`earphones`、`pen`、`snack`。
- 识别核心动作事件：`PUT_IN`、`OCCLUDED`、`REAPPEAR`、`TAKE_OUT`。
- 维护桌面物品状态记忆，记录物品在桌面、盒内可见、盒内被遮挡等状态。
- 在线版支持 RealSense D455 彩色流、普通摄像头、视频文件和 RTSP 输入。
- 在线版内置 Flask Web 控制面板，可查看实时画面、当前物品状态、近期事件并进行问答。
- 离线版支持对视频文件进行批处理，输出带检测结果和事件标注的视频。
- 使用 DashScope Qwen-VL 对关键帧进行细粒度物品识别和场景补充分析。
- 使用 DeepSeek + LangGraph + Tavily 实现基于桌面记忆的自然语言问答。

## 目录结构

```text
yolo v8-seg/
├── 在线检测/
│   └── v3_3_core_files/
│       ├── main_system.py          # 在线实时检测主程序
│       ├── web_dashboard.py        # Flask Web 控制面板
│       ├── llm_api.py              # DashScope 多模态接口
│       ├── deepseek_brain.py       # DeepSeek 问答与工具调用
│       ├── desk_memory.json        # 桌面记忆文件
│       ├── event_log.json          # 事件日志文件
│       ├── stage_test_logs/        # 阶段测试日志
│       └── old version/            # 历史版本备份
│
└── 离线视频/
    └── 离线视频/
        ├── main_system.py          # 离线视频处理主程序
        ├── 视觉.py                 # YOLOv8-seg 训练脚本
        ├── llm_api.py              # DashScope 多模态接口
        ├── deepseek_brain.py       # DeepSeek 问答模块
        ├── 222/                    # YOLOv8 格式数据集
        │   ├── data.yaml
        │   ├── train/
        │   ├── valid/
        │   └── test/
        ├── runs/segment/amtc_smart_desk/
        │   ├── results.csv         # 训练指标
        │   ├── results.png         # 训练曲线
        │   └── weights/
        │       ├── best.pt         # 最优模型权重
        │       └── last.pt         # 最后一轮模型权重
        ├── yolov8n-seg.pt          # YOLOv8 分割预训练权重
        └── yolo11n.pt              # 备用预训练权重
```

## 环境要求

建议环境：

- Windows 10/11
- Python 3.10 或更高版本
- NVIDIA GPU + CUDA，推荐用于训练和实时推理
- Intel RealSense D455，在线实时模式默认使用该设备

主要 Python 依赖：

```bash
pip install ultralytics opencv-python torch torchvision numpy flask python-dotenv
pip install dashscope langchain-deepseek langchain-community langgraph tavily-python
```

如果使用 RealSense D455：

```bash
pip install pyrealsense2
```

如果只运行离线视频处理，`pyrealsense2` 不是必须安装。

## API Key 配置

项目通过 `.env` 读取大模型和搜索服务密钥。请在在线版或离线版主程序所在目录创建 `.env` 文件：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
TAVILY_API_KEY=your_tavily_api_key
DASHSCOPE_API_KEY=your_dashscope_api_key
```

说明：

- `DASHSCOPE_API_KEY` 用于 Qwen-VL 多模态识别。
- `DEEPSEEK_API_KEY` 用于桌面记忆问答。
- `TAVILY_API_KEY` 用于 DeepSeek Agent 的联网搜索工具。
- `.env` 包含私密信息，上传 GitHub 前不要提交该文件。

## 数据集

数据集位于：

```text
离线视频/离线视频/222/
```

数据集来自 Roboflow，采用 YOLOv8 标注格式，许可为 CC BY 4.0。

- Roboflow 项目：https://universe.roboflow.com/s-workspace-mfq8s/my-first-project-7ql96/dataset/4
- 类别数：9
- 图像尺寸：640x640
- 数据量：

| 划分 | 图片数 | 标签数 |
| --- | ---: | ---: |
| train | 531 | 531 |
| valid | 38 | 38 |
| test | 38 | 38 |

类别列表：

```text
book, box_blue, box_green, box_red, card, drink, earphones, pen, snack
```

## 模型训练

训练脚本位于：

```text
离线视频/离线视频/视觉.py
```

进入离线视频目录后运行：

```bash
cd 离线视频/离线视频
python 视觉.py
```

训练配置：

- 基础模型：`yolov8n-seg.pt`
- 数据配置：`222/data.yaml`
- 训练轮数：100
- 输入尺寸：640
- batch size：16
- 设备：`device="0"`，默认使用第 1 块 GPU
- 输出目录：`runs/segment/amtc_smart_desk/`

训练完成后，最优权重位于：

```text
离线视频/离线视频/runs/segment/amtc_smart_desk/weights/best.pt
```

## 训练结果

当前 `runs/segment/amtc_smart_desk/results.csv` 第 100 轮结果：

| 指标 | 数值 |
| --- | ---: |
| Box Precision | 0.93964 |
| Box Recall | 0.86612 |
| Box mAP50 | 0.91577 |
| Box mAP50-95 | 0.82913 |
| Mask Precision | 0.93964 |
| Mask Recall | 0.86612 |
| Mask mAP50 | 0.91701 |
| Mask mAP50-95 | 0.77283 |

可视化训练曲线和混淆矩阵位于：

```text
离线视频/离线视频/runs/segment/amtc_smart_desk/
```

## 离线视频处理

离线主程序位于：

```text
离线视频/离线视频/main_system.py
```

默认读取：

```text
test_video1.mp4
```

默认输出：

```text
output_result_stateful_v3_9_core_history_memory.mp4
```

运行方式：

```bash
cd 离线视频/离线视频
python main_system.py
```

如果视频文件名不同，请修改 `main_system.py` 中的：

```python
VIDEO_PATH = "test_video1.mp4"
OUTPUT_PATH = "output_result_stateful_v3_9_core_history_memory.mp4"
```

## 在线实时检测

在线主程序位于：

```text
在线检测/v3_3_core_files/main_system.py
```

默认配置：

- 输入源：`INPUT_MODE = "realsense"`
- RealSense 彩色流：640x480 @ 30 FPS
- Web 控制面板：开启
- Web 地址：`http://127.0.0.1:7860`
- 录制输出：默认关闭

运行方式：

```bash
cd 在线检测/v3_3_core_files
python main_system.py
```

如果不使用 RealSense，可在 `main_system.py` 中修改输入源：

```python
INPUT_MODE = "camera"    # 普通摄像头
INPUT_MODE = "video"     # 本地视频
INPUT_MODE = "rtsp"      # RTSP 流
INPUT_MODE = "realsense" # RealSense D455
```

注意：在线版源码中的 `MODEL_PATH` 当前是本机绝对路径。上传 GitHub 或换机器运行时，请把它改成实际存在的模型路径，例如：

```python
MODEL_PATH = r"..\..\离线视频\离线视频\runs\segment\amtc_smart_desk\weights\best.pt"
```

也可以把 `best.pt` 复制到在线检测目录中，再将 `MODEL_PATH` 改为对应的相对路径。

## Web 控制面板

在线版启动后，浏览器访问：

```text
http://127.0.0.1:7860
```

控制面板提供：

- 实时检测画面
- 当前摄像头状态
- FPS 和帧计数
- 当前可置信物品记忆
- 最近核心事件
- 基于当前桌面记忆的自然语言问答

## GitHub 上传建议

上传前建议忽略以下文件或目录：

```gitignore
.env
__pycache__/
*.pyc
*.cache
stage_test_logs/
old version/
desk_memory.json
event_log.json
output_*.mp4
```

说明：

- `.env` 里包含 API Key，不能上传公开仓库。
- `__pycache__`、`*.pyc`、`*.cache` 是运行缓存，不需要上传。
- `desk_memory.json` 和 `event_log.json` 是运行时数据，如果包含个人测试信息，建议不要上传。
- 模型权重当前约 6-7 MB，可以直接上传；如果后续权重超过 GitHub 单文件限制，建议使用 Git LFS。
- 数据集来自 Roboflow CC BY 4.0，公开仓库中应保留来源与许可说明。

## 常见问题

### 1. 运行在线版时报找不到模型

检查 `在线检测/v3_3_core_files/main_system.py` 中的 `MODEL_PATH`，将其改为当前机器上 `best.pt` 的真实路径。

### 2. RealSense 无法打开

确认已安装：

```bash
pip install pyrealsense2
```

并检查 D455 是否正确连接。也可以临时将 `INPUT_MODE` 改为 `"camera"` 或 `"video"` 进行测试。

### 3. DeepSeek 或 Qwen-VL 无法调用

检查 `.env` 中是否配置了：

```env
DEEPSEEK_API_KEY=...
DASHSCOPE_API_KEY=...
```

如果网络环境使用代理，也需要确认代理端口可用，或临时关闭 `HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY`。

### 4. 训练时显存不足

可以在 `视觉.py` 中降低 batch size：

```python
batch=8
```

或：

```python
batch=4
```

## 项目状态

当前项目已经包含完整训练数据、训练输出权重、在线检测程序、离线视频处理程序和 Web 控制面板。代码许可尚未单独声明，如需开源发布，建议补充 `LICENSE` 文件。
