import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import copy
import cv2
import json
import importlib.metadata
import logging
import queue
import sys
import threading
import time
import warnings

import numpy as np
import torch
from ultralytics import YOLO

from llm_api import get_vlm_identity, analyze_video_storyboard
from deepseek_brain import chat_with_deepseek, diagnose_deepseek_error


# ==========================================
# 1. 基础配置
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 已按你提供的路径修改
MODEL_PATH = r"E:\desktop\机器视觉1\机器视觉1\runs\segment\amtc_smart_desk\weights\best.pt"

# ==========================================
# 诊断开关：用于定位 Windows 原生层崩溃
# ==========================================
DEBUG_MODE = False

# 实时输入源。可选值: "camera" / "video" / "rtsp" / "realsense"
# realsense 当前只使用 D455 彩色流，不做深度判断。
INPUT_MODE = "realsense"
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
REALSENSE_WIDTH = 640
REALSENSE_HEIGHT = 480
REALSENSE_FPS = 30
# 如果 D455 仍然偶发断流，可以尝试降低压力：
# REALSENSE_FPS = 15
# 或 REALSENSE_WIDTH = 424, REALSENSE_HEIGHT = 240, REALSENSE_FPS = 30
REALSENSE_RECONNECT_ENABLED = True
MAX_READ_FAILS_BEFORE_RECONNECT = 30
RECONNECT_SLEEP_SECONDS = 2.0
VIDEO_PATH = "test_video1.mp4"
RTSP_URL = "rtsp://..."

OUTPUT_PATH = "output_result_stateful_v3_3_realtime.mp4"
ENABLE_RECORDING = False
SHOW_WINDOW = False
ENABLE_QA_THREAD = False
WINDOW_TITLE = "AMTC Smart Desk Realtime"
QUIET_CONSOLE_WHEN_QA = True
USE_TKINTER_QA_WINDOW = False
USE_WEB_DASHBOARD = True
WEB_HOST = "127.0.0.1"
WEB_PORT = 7860

# 调试阶段默认不用 FP16，避免 half 在原生层触发崩溃。
USE_HALF_FORCE = False

# 诊断项：逐步缩小崩溃位置。
DEBUG_USE_PREDICT_INSTEAD_OF_TRACK = False
DEBUG_SKIP_STATE_MACHINE = False
DEBUG_REALSENSE_ONLY = False
DEBUG_SINGLE_FRAME_TEST = False
DEBUG_AUTO_MEMORY_TEXT_TEST = False
AUTO_MEMORY_TEXT_INTERVAL_SECONDS = 20
AUTO_STOP_SECONDS = 0

MEMORY_JSON_PATH = "desk_memory.json"
EVENT_JSON_PATH = "event_log.json"

BOX_CLASSES = {"box_blue", "box_green", "box_red"}
ITEM_CLASSES = {"book", "card", "drink", "earphones", "pen", "snack"}

# YOLO 实时推理参数
INFER_IMGSZ = 384
CONF_THRES = 0.35
IOU_THRES = 0.50
MAX_DET = 20

# 实时版使用秒数判断，不再依赖固定 FPS 下的帧数阈值。
DWELL_SECONDS = 1.0
TRACK_CONFIRM_SECONDS = 0.3
OCCLUDED_SECONDS = 2.0
TEMP_LOST_SECONDS = 6.0
STALE_TRACK_SECONDS = 20.0

HISTORY_LEN = 10
MOVE_THRESHOLD = 20

# 物品框与盒子内部 ROI 的重叠比例阈值
DEFAULT_INSIDE_RATIO_THRESHOLD = 0.50
INSIDE_RATIO_THRESHOLD_BY_CLASS = {
    "book": 0.50,
    "card": 0.45,
    "drink": 0.45,
    "earphones": 0.35,
    "pen": 0.35,
    "snack": 0.45,
}

# 上传给 VLM 的事件关键帧数量上限。实时版仍可保留事件帧，但默认不做全局故事板分析。
MAX_STORYBOARD_EVENT_FRAMES = 10

# 多实例类别，尤其 pen 容易出现多支，不轻易把桌面上的 pen 互相关联
MULTI_INSTANCE_CLASSES = {"pen"}

# V3.3 Core：最终只保留核心事件
CORE_EVENT_TYPES = {"PUT_IN", "OCCLUDED", "REAPPEAR", "TAKE_OUT"}

# 状态打印节奏
STATUS_FRAME_INTERVAL = 0
STATUS_SECONDS = 3.0
STATUS_PRINT_INTERVAL_SECONDS = 10.0
RECENT_EVENT_SECONDS = 60.0

# 退出时最多等待后台 VLM 线程的时间。避免 Ctrl+C 后被网络调用长时间卡住。
API_EXIT_WAIT_SECONDS = 2.0

# 可视化颜色 BGR
BOX_COLOR = (255, 0, 0)
ITEM_COLOR = (0, 255, 0)
FPS_COLOR = (0, 255, 255)
EVENT_COLOR = (0, 0, 255)
TEXT_BG_COLOR = (0, 0, 0)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
USE_HALF = DEVICE.startswith("cuda") and USE_HALF_FORCE


# ==========================================
# 2. 后台 VLM 识别队列
# ==========================================
api_queue = queue.Queue()


def debug_print(message):
    if DEBUG_MODE:
        print(message, flush=True)


class LatestFrameBuffer:
    """
    最新帧缓存。
    只保存最近一帧，视觉线程永远处理最新画面，避免无限排队造成延迟。
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.seq = 0
        self.timestamp = 0.0

    def set(self, frame):
        if frame is None:
            return

        with self.lock:
            self.frame = frame.copy()
            self.seq += 1
            self.timestamp = time.time()

    def get(self):
        with self.lock:
            if self.frame is None:
                return None, self.seq, self.timestamp

            return self.frame.copy(), self.seq, self.timestamp


class RuntimeState:
    """
    运行时共享状态。
    视觉线程写入，问答线程读取；DeepSeek 调用前只复制快照，不长期占用锁。
    """

    def __init__(self):
        self.object_memory = {}
        self.event_log = []
        self.current_boxes = {}
        self.latest_frame = None
        self.latest_annotated_frame = None
        self.running = True
        self.lock = threading.RLock()
        self.frame_count = 0
        self.captured_frame_count = 0
        self.fps = 0.0
        self.avg_fps = 0.0
        self.storyboard_summary = ""
        self.camera_status = "running"
        self.last_camera_error = ""

        # 状态机内部状态
        self.track_to_obj = {}
        self.next_obj_index = 1
        self.pending_tracks = {}
        self.track_origin_loc = {}
        self.dwell_tracker = {}
        self.item_history = {}
        self.logged_state_events = set()

        # 仅保留少量关键帧，供后续扩展“整体画面分析”时使用。
        self.start_frame = None
        self.end_frame = None
        self.event_frames = []

        self.start_time = time.time()
        self.last_status_time = 0.0
        self.last_status_frame = 0
        self.source_fps = CAMERA_FPS
        self.source_size = (CAMERA_WIDTH, CAMERA_HEIGHT)

    def is_running(self):
        with self.lock:
            return self.running

    def stop(self):
        with self.lock:
            self.running = False


# ==========================================
# 3. 路径与输入源
# ==========================================
def resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(BASE_DIR, path)


class RealSenseColorCapture:
    """
    RealSense D455 彩色流适配器。
    只取 color frame，返回 BGR 图像，让后续代码可以像 cv2.VideoCapture 一样使用。
    """

    def __init__(self, width=640, height=480, fps=30):
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise RuntimeError(
                "未安装 pyrealsense2，无法使用 D455。请先运行: pip install pyrealsense2"
            ) from e

        self.rs = rs
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.opened = False
        self.last_error = ""

        try:
            self.pipeline.start(self.config)
            self.opened = True
        except Exception as e:
            raise RuntimeError(f"RealSense D455 彩色流启动失败: {e}") from e

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.opened:
            return False, None

        try:
            self.last_error = ""
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)
            color_frame = frames.get_color_frame()
            if not color_frame:
                return False, None

            frame = np.asanyarray(color_frame.get_data())
            return True, frame
        except Exception as e:
            self.last_error = str(e)
            return False, None

    def get(self, prop_id):
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return self.width
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.height
        if prop_id == cv2.CAP_PROP_FPS:
            return self.fps
        return 0

    def set(self, prop_id, value):
        return True

    def release(self):
        if self.opened:
            try:
                self.pipeline.stop()
            except Exception:
                pass
        self.opened = False


def describe_input_source():
    if INPUT_MODE == "camera":
        return f"USB 摄像头 index={CAMERA_INDEX}, {CAMERA_WIDTH}x{CAMERA_HEIGHT}@{CAMERA_FPS}"
    if INPUT_MODE == "video":
        return resolve_path(VIDEO_PATH)
    if INPUT_MODE == "rtsp":
        return RTSP_URL
    if INPUT_MODE == "realsense":
        return f"RealSense D455 彩色流, {REALSENSE_WIDTH}x{REALSENSE_HEIGHT}@{REALSENSE_FPS}"
    return "未知输入源"


def create_video_capture():
    if INPUT_MODE == "camera":
        if os.name == "nt":
            cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(CAMERA_INDEX)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    if INPUT_MODE == "video":
        return cv2.VideoCapture(resolve_path(VIDEO_PATH))

    if INPUT_MODE == "rtsp":
        cap = cv2.VideoCapture(RTSP_URL)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    if INPUT_MODE == "realsense":
        return RealSenseColorCapture(REALSENSE_WIDTH, REALSENSE_HEIGHT, REALSENSE_FPS)

    raise ValueError(f"不支持的 INPUT_MODE: {INPUT_MODE}")


def live_capture_label():
    if INPUT_MODE == "realsense":
        return "RealSense"
    if INPUT_MODE == "camera":
        return "普通摄像头"
    if INPUT_MODE == "rtsp":
        return "RTSP"
    return "输入源"


def should_log_read_failure(read_fail_count):
    return read_fail_count <= 3 or read_fail_count % 20 == 0


def set_camera_status(runtime_state, status, error_message=""):
    with runtime_state.lock:
        runtime_state.camera_status = status
        runtime_state.last_camera_error = sanitize_text(error_message)


def update_capture_metadata(runtime_state, cap):
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if source_fps is None or source_fps <= 0:
        if INPUT_MODE == "camera":
            source_fps = CAMERA_FPS
        elif INPUT_MODE == "realsense":
            source_fps = REALSENSE_FPS
        else:
            source_fps = 25

    default_width = REALSENSE_WIDTH if INPUT_MODE == "realsense" else CAMERA_WIDTH
    default_height = REALSENSE_HEIGHT if INPUT_MODE == "realsense" else CAMERA_HEIGHT
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or default_width
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or default_height

    with runtime_state.lock:
        runtime_state.source_fps = source_fps
        runtime_state.source_size = (frame_width, frame_height)

    return source_fps, frame_width, frame_height


def reconnect_video_capture(runtime_state, cap, read_fail_count):
    source_label = live_capture_label()
    set_camera_status(runtime_state, "reconnecting")
    print(f"⚠️ {source_label} 连续 {read_fail_count} 次读帧失败，准备自动重连。", flush=True)

    if cap is not None:
        try:
            cap.release()
        except Exception as e:
            print(f"⚠️ {source_label} 释放旧采集流时出现异常: {e}", flush=True)

    reconnect_attempt = 0

    while runtime_state.is_running():
        time.sleep(RECONNECT_SLEEP_SECONDS)
        reconnect_attempt += 1

        try:
            new_cap = create_video_capture()
            if new_cap is None or not new_cap.isOpened():
                raise RuntimeError(f"{source_label} 重新打开失败")

            source_fps, frame_width, frame_height = update_capture_metadata(runtime_state, new_cap)
            set_camera_status(runtime_state, "running")

            if INPUT_MODE == "realsense":
                print("✅ RealSense 自动重连成功。", flush=True)
            else:
                print(f"✅ {source_label} 自动重连成功。", flush=True)

            print(f"📹 输入尺寸: {frame_width}x{frame_height}, 源 FPS: {source_fps:.2f}", flush=True)
            return new_cap, source_fps

        except Exception as e:
            set_camera_status(runtime_state, "failed", str(e))
            if reconnect_attempt <= 3 or reconnect_attempt % 5 == 0:
                print(
                    f"⚠️ {source_label} 自动重连失败: {e}。"
                    f"{RECONNECT_SLEEP_SECONDS:.1f} 秒后继续尝试...",
                    flush=True,
                )

    return None, None


# ==========================================
# 4. 工具函数
# ==========================================
def sanitize_text(text):
    """
    清洗非法 Unicode 字符，避免 DeepSeek / LangChain 调用时报：
    'utf-8' codec can't encode character ... surrogates not allowed
    """
    if text is None:
        return ""

    return str(text).encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")


def clamp_int(value, min_value, max_value):
    return max(min_value, min(int(value), max_value))


def box_area(box):
    if box is None:
        return 0.0

    x1, y1, x2, y2 = box
    return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))


def intersection_area(box_a, box_b):
    if box_a is None or box_b is None:
        return 0.0

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, float(ix2 - ix1))
    ih = max(0.0, float(iy2 - iy1))

    return iw * ih


def inside_ratio_by_box(item_box, region_box):
    """
    inside_ratio = 物品框与盒子内部 ROI 的交集面积 / 物品框面积
    """
    area = box_area(item_box)
    if area <= 0:
        return 0.0

    inter = intersection_area(item_box, region_box)
    return float(inter / area)


def get_threshold_for_class(base_name):
    return INSIDE_RATIO_THRESHOLD_BY_CLASS.get(base_name, DEFAULT_INSIDE_RATIO_THRESHOLD)


def make_inner_box(box):
    """
    根据盒子检测框构造内部 ROI。
    盒子的检测框不完全等于真实内部空间，所以向内收缩一圈。
    """
    x1, y1, x2, y2 = box

    w = x2 - x1
    h = y2 - y1

    inner_x1 = x1 + 0.08 * w
    inner_x2 = x2 - 0.08 * w
    inner_y1 = y1 + 0.10 * h
    inner_y2 = y2 - 0.03 * h

    return np.array([inner_x1, inner_y1, inner_x2, inner_y2], dtype=np.float32)


def expand_box(box, scale=1.60):
    """
    用于 TAKE_OUT 重关联：
    物品从盒子里拿出来时，第一次重新被检测到的位置可能在盒子边缘外侧，
    所以不能只看盒子内部 ROI，要看一个扩大的盒子邻域。
    """
    if box is None:
        return None

    x1, y1, x2, y2 = box

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = (x2 - x1) * scale
    h = (y2 - y1) * scale

    return np.array(
        [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
        dtype=np.float32
    )


def is_near_box(item_box, container_box):
    """
    判断新出现的物品是否出现在某个盒子附近。
    用于判断：这个新 track 是否可能是原来盒子里的物品被拿出来。
    """
    if item_box is None or container_box is None:
        return False

    expanded = expand_box(container_box, scale=1.65)
    if expanded is None:
        return False

    ratio = inside_ratio_by_box(item_box, expanded)
    return ratio >= 0.20


def box_center(box):
    x1, y1, x2, y2 = box
    return float((x1 + x2) / 2), float((y1 + y2) / 2)


def get_crop_from_box(frame, box, padding=8):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box

    cx1 = clamp_int(x1 - padding, 0, w - 1)
    cx2 = clamp_int(x2 + padding, 0, w - 1)
    cy1 = clamp_int(y1 - padding, 0, h - 1)
    cy2 = clamp_int(y2 + padding, 0, h - 1)

    if cx2 <= cx1 or cy2 <= cy1:
        return None

    return frame[cy1:cy2, cx1:cx2].copy()


def calculate_sharpness(img):
    if img is None or img.size == 0:
        return 0.0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def draw_label_with_background(frame, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2

    text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
    text_w, text_h = text_size

    x = max(0, int(x))
    y = max(text_h + 8, int(y))

    cv2.rectangle(
        frame,
        (x, y - text_h - 7),
        (x + text_w + 8, y + 5),
        TEXT_BG_COLOR,
        -1
    )

    cv2.putText(
        frame,
        text,
        (x + 4, y),
        font,
        font_scale,
        color,
        thickness
    )


def draw_detection_box(frame, box, label, color, thickness=2):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box

    x1 = clamp_int(x1, 0, w - 1)
    x2 = clamp_int(x2, 0, w - 1)
    y1 = clamp_int(y1, 0, h - 1)
    y2 = clamp_int(y2, 0, h - 1)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    draw_label_with_background(frame, label, x1, y1 - 8, color)


def annotate_event_frame(frame, event_text, box=None):
    marked = frame.copy()

    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(
            marked,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            EVENT_COLOR,
            5
        )

    cv2.putText(
        marked,
        event_text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        EVENT_COLOR,
        3
    )

    return marked


def format_timestamp(ts):
    if not ts:
        return ""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


# ==========================================
# 5. 记忆文本与保存
# ==========================================
def build_state_text(object_memory):
    """
    V3.3 Core：
    最终只给大模型可靠主记忆。

    对外输出状态只保留：
    1. ON_DESK_VISIBLE：桌面可见
    2. IN_BOX_VISIBLE：盒内可见
    3. IN_BOX_OCCLUDED：盒内不可见但记忆保留

    内部状态 TEMP_LOST / STALE_TRACK 不进入大模型。
    """
    lines = []

    for obj_id, info in object_memory.items():
        state = info.get("state", "UNKNOWN")

        if state not in {"ON_DESK_VISIBLE", "IN_BOX_VISIBLE", "IN_BOX_OCCLUDED"}:
            continue

        base_class = info.get("base_class", "unknown")
        real_name = info.get("real_name", base_class)
        location = info.get("location", "未知")
        visible_text = "可见" if info.get("visible", False) else "当前不可见"

        if state == "ON_DESK_VISIBLE":
            state_note = "当前在桌面上可见"
        elif state == "IN_BOX_VISIBLE":
            state_note = f"当前在 {location} 中可见"
        elif state == "IN_BOX_OCCLUDED":
            state_note = f"当前不可见，但根据历史事件仍记忆在 {location} 中"
        else:
            state_note = "状态未知"

        history = info.get("history", [])
        history_text = " → ".join(history[-6:]) if history else "暂无核心历史"

        lines.append(
            f"- {obj_id}: 【{real_name}】"
            f"（类别:{base_class}，状态:{state}，可见性:{visible_text}，"
            f"当前位置:{location}，说明:{state_note}，历史:{history_text}）"
        )

    if not lines:
        return "当前没有形成可靠桌面记忆。"

    return "\n".join(lines)


def build_event_text(event_log, max_events=40):
    """
    只输出核心事件：
    PUT_IN / OCCLUDED / REAPPEAR / TAKE_OUT
    """
    if not event_log:
        return "暂无核心历史事件。"

    filtered_events = [e for e in event_log if e.get("event_type") in CORE_EVENT_TYPES]
    if not filtered_events:
        return "暂无核心历史事件。"

    recent_events = filtered_events[-max_events:]

    lines = []
    for e in recent_events:
        real_name = e.get("real_name") or e.get("base_class", "unknown")
        lines.append(
            f"- [{e.get('time')}] {e.get('event_type')} | "
            f"{e.get('object_id')}【{real_name}】 "
            f"从 {e.get('from_loc')} 到 {e.get('to_loc')} "
            f"说明:{e.get('desc')}"
        )

    return "\n".join(lines)


def build_realtime_memory_text(object_memory, event_log, storyboard_summary=""):
    state_text = sanitize_text(build_state_text(object_memory))
    core_event_text = sanitize_text(build_event_text(event_log))
    storyboard_summary = sanitize_text(storyboard_summary).strip()

    if not storyboard_summary:
        storyboard_summary = "实时版默认不自动调用 VLM 全局故事板分析；当前回答以结构化桌面记忆和核心事件为准。"

    memory_text = f"""
【当前可靠桌面记忆】
{state_text}

【核心历史事件】
{core_event_text}

【VLM 全局桌面补充总结】
{storyboard_summary}

【回答原则】
1. 回答物品位置时，必须优先依据当前可靠桌面记忆和核心历史事件。
2. 如果某物品有 TAKE_OUT 事件，应以 TAKE_OUT 后的位置为准。
3. 如果某物品状态是 IN_BOX_OCCLUDED，表示它在对应盒子里；除非用户追问原因，否则不要机械解释。
4. 回答要自然简洁。
"""

    return sanitize_text(memory_text)


def refresh_event_real_names(event_log, object_memory):
    """
    后台 VLM 识别完成后，把 event_log 里的 real_name 同步更新。
    """
    for event in event_log:
        obj_id = event.get("object_id")

        if obj_id in object_memory:
            event["real_name"] = object_memory[obj_id].get(
                "real_name",
                event.get("real_name", event.get("base_class", "unknown"))
            )


def save_json_files(object_memory, event_log):
    """
    JSON 文件只保存用户可理解的核心状态和核心事件。
    内部 TEMP_LOST / STALE_TRACK 不写入主输出。
    """
    memory_to_save = {}

    for obj_id, info in object_memory.items():
        state = info.get("state")

        if state not in {"ON_DESK_VISIBLE", "IN_BOX_VISIBLE", "IN_BOX_OCCLUDED"}:
            continue

        memory_to_save[obj_id] = {
            "base_class": info.get("base_class"),
            "real_name": info.get("real_name"),
            "location": info.get("location"),
            "state": info.get("state"),
            "visible": info.get("visible"),
            "history": info.get("history", []),
            "last_seen_frame": info.get("last_seen_frame"),
            "last_seen_time": info.get("last_seen_time"),
            "last_seen_time_text": format_timestamp(info.get("last_seen_time")),
            "last_track_id": info.get("last_track_id"),
        }

    core_events_to_save = [
        e for e in event_log
        if e.get("event_type") in CORE_EVENT_TYPES
    ]

    with open(resolve_path(MEMORY_JSON_PATH), "w", encoding="utf-8") as f:
        json.dump(memory_to_save, f, ensure_ascii=False, indent=2)

    with open(resolve_path(EVENT_JSON_PATH), "w", encoding="utf-8") as f:
        json.dump(core_events_to_save, f, ensure_ascii=False, indent=2)

    print(f"💾 已保存 {resolve_path(MEMORY_JSON_PATH)} 和 {resolve_path(EVENT_JSON_PATH)}")


# ==========================================
# 6. 状态机核心逻辑
# ==========================================
def new_object_id(runtime_state):
    obj_id = f"obj_{runtime_state.next_obj_index:03d}"
    runtime_state.next_obj_index += 1
    return obj_id


def append_history(runtime_state, obj_id, text):
    if obj_id not in runtime_state.object_memory:
        return

    if "history" not in runtime_state.object_memory[obj_id]:
        runtime_state.object_memory[obj_id]["history"] = []

    runtime_state.object_memory[obj_id]["history"].append(text)


def add_event(runtime_state, event_type, obj_id, from_loc, to_loc, desc, frame=None, box=None, unique_key=None):
    if event_type not in CORE_EVENT_TYPES:
        return

    if unique_key is not None:
        if unique_key in runtime_state.logged_state_events:
            return
        runtime_state.logged_state_events.add(unique_key)

    info = runtime_state.object_memory.get(obj_id, {})
    now = time.time()

    event = {
        "time": time.strftime("%H:%M:%S", time.localtime(now)),
        "timestamp": now,
        "frame": runtime_state.frame_count,
        "event_type": event_type,
        "object_id": obj_id,
        "base_class": info.get("base_class", "unknown"),
        "real_name": info.get("real_name", info.get("base_class", "unknown")),
        "from_loc": from_loc,
        "to_loc": to_loc,
        "desc": desc,
    }

    runtime_state.event_log.append(event)
    print(f"\n📌 [核心事件] {event_type}: {desc}")

    if frame is not None and len(runtime_state.event_frames) < MAX_STORYBOARD_EVENT_FRAMES:
        marked = annotate_event_frame(frame, f"{event_type}: {obj_id}", box)
        runtime_state.event_frames.append({
            "desc": desc,
            "img": marked
        })


def update_pending_track(runtime_state, track_id, base_class, current_loc, now):
    track_id = int(track_id)

    if track_id not in runtime_state.pending_tracks:
        runtime_state.pending_tracks[track_id] = {
            "base_class": base_class,
            "seen_frames": 1,
            "first_loc": current_loc,
            "last_loc": current_loc,
            "first_seen_time": now,
            "last_seen_time": now,
            "last_seen_frame": runtime_state.frame_count,
        }

        runtime_state.track_origin_loc[track_id] = current_loc
        return False

    p = runtime_state.pending_tracks[track_id]

    if p["base_class"] != base_class:
        runtime_state.pending_tracks[track_id] = {
            "base_class": base_class,
            "seen_frames": 1,
            "first_loc": current_loc,
            "last_loc": current_loc,
            "first_seen_time": now,
            "last_seen_time": now,
            "last_seen_frame": runtime_state.frame_count,
        }

        runtime_state.track_origin_loc[track_id] = current_loc
        return False

    p["seen_frames"] += 1
    p["last_loc"] = current_loc
    p["last_seen_time"] = now
    p["last_seen_frame"] = runtime_state.frame_count

    return now - p["first_seen_time"] >= TRACK_CONFIRM_SECONDS


def cleanup_stale_pending_tracks(runtime_state, now):
    stale_ids = [
        track_id for track_id, info in runtime_state.pending_tracks.items()
        if now - info.get("last_seen_time", now) >= TEMP_LOST_SECONDS
    ]

    for track_id in stale_ids:
        runtime_state.pending_tracks.pop(track_id, None)
        runtime_state.track_origin_loc.pop(track_id, None)


def get_same_class_box_count(runtime_state, base_class, box_loc):
    """
    判断某个盒子里同类别遮挡物体数量。
    如果同一个盒子里同类别遮挡物体不止一个，就不要冒险重关联。
    """
    count = 0

    for _, info in runtime_state.object_memory.items():
        if info.get("base_class") != base_class:
            continue

        if info.get("location") != box_loc:
            continue

        if info.get("state") in {"IN_BOX_OCCLUDED", "IN_BOX_VISIBLE"}:
            count += 1

    return count


def find_reappear_or_takeout_candidate(runtime_state, base_class, current_loc, item_box, current_boxes):
    """
    V3.3 Core 的关键函数：
    解决“放入后盖盖子，再拿出来，新 track_id 如何对应旧 obj_id”的问题。

    逻辑：
    1. 如果新 track 出现在原盒子内部：REAPPEAR 候选
    2. 如果新 track 出现在原盒子附近并到了桌面：TAKE_OUT 候选
    3. 同盒同类别遮挡物体必须唯一，否则不冒险关联
    """
    candidates = []

    for obj_id, info in runtime_state.object_memory.items():
        if info.get("base_class") != base_class:
            continue

        state = info.get("state")
        old_loc = info.get("location")

        if state not in {"IN_BOX_OCCLUDED", "IN_BOX_VISIBLE"}:
            continue

        if old_loc == "桌面":
            continue

        same_class_count = get_same_class_box_count(runtime_state, base_class, old_loc)
        if same_class_count > 1:
            continue

        score = 0

        if current_loc == old_loc:
            score += 100

        elif current_loc == "桌面":
            container_box = None

            if old_loc in current_boxes:
                container_box = current_boxes[old_loc].get("box")
            else:
                last_box = info.get("last_container_box")
                if last_box is not None:
                    container_box = np.array(last_box, dtype=np.float32)

            if is_near_box(item_box, container_box):
                score += 80

        if score > 0:
            candidates.append((score, obj_id))

    if not candidates:
        return None

    candidates.sort(reverse=True)
    return candidates[0][1]


def create_new_object(runtime_state, track_id, base_class, current_loc, item_box=None, now=None):
    now = now or time.time()
    obj_id = new_object_id(runtime_state)

    if current_loc == "桌面":
        state = "ON_DESK_VISIBLE"
    else:
        state = "IN_BOX_VISIBLE"

    runtime_state.object_memory[obj_id] = {
        "base_class": base_class,
        "real_name": base_class,
        "location": current_loc,
        "state": state,
        "visible": True,
        "created_time": now,
        "last_seen_time": now,
        "last_seen_frame": runtime_state.frame_count,
        "last_track_id": int(track_id),
        "history": [f"INIT:{current_loc}"],
        "last_container_box": None,
    }

    if current_loc != "桌面" and current_loc in runtime_state.current_boxes:
        runtime_state.object_memory[obj_id]["last_container_box"] = (
            runtime_state.current_boxes[current_loc]["box"].tolist()
        )

    runtime_state.track_to_obj[int(track_id)] = obj_id
    runtime_state.pending_tracks.pop(int(track_id), None)
    return obj_id


def get_or_assign_object(runtime_state, track_id, base_class, current_loc, item_box, now=None):
    now = now or time.time()
    track_id = int(track_id)

    if track_id in runtime_state.track_to_obj:
        obj_id = runtime_state.track_to_obj[track_id]
        if obj_id in runtime_state.object_memory:
            return obj_id, False

    candidate = find_reappear_or_takeout_candidate(
        runtime_state=runtime_state,
        base_class=base_class,
        current_loc=current_loc,
        item_box=item_box,
        current_boxes=runtime_state.current_boxes
    )

    if candidate is not None:
        runtime_state.track_to_obj[track_id] = candidate
        runtime_state.object_memory[candidate]["last_track_id"] = track_id
        runtime_state.pending_tracks.pop(track_id, None)
        return candidate, True

    obj_id = create_new_object(
        runtime_state,
        track_id,
        base_class,
        current_loc,
        item_box=item_box,
        now=now
    )
    return obj_id, False


def process_detections_with_state(runtime_state, frame, detections, now):
    """
    保留原 V3.3 状态机逻辑，但所有防抖/遮挡判断改为基于 time.time() 的秒数。
    调用者必须已经持有 runtime_state.lock。
    """
    seen_obj_ids_this_frame = set()
    runtime_state.current_boxes.clear()

    # 1. 提取盒子
    for det in detections:
        base_name = det["name"]
        if base_name not in BOX_CLASSES:
            continue

        box = det["box"]
        area = box_area(box)

        if base_name not in runtime_state.current_boxes or area > runtime_state.current_boxes[base_name]["area"]:
            runtime_state.current_boxes[base_name] = {
                "box": box.copy(),
                "inner_box": make_inner_box(box),
                "area": area,
            }

    # 2. 处理物品
    for det in detections:
        base_name = det["name"]
        track_id = det["track_id"]
        item_box = det["box"]

        if base_name not in ITEM_CLASSES:
            continue

        if track_id is None:
            continue

        track_id = int(track_id)
        current_loc = "桌面"
        best_box_name = None
        best_inside_ratio = 0.0
        threshold = get_threshold_for_class(base_name)

        for b_name, b_info in runtime_state.current_boxes.items():
            ratio = inside_ratio_by_box(item_box, b_info["inner_box"])

            if ratio > best_inside_ratio:
                best_inside_ratio = ratio
                best_box_name = b_name

        if best_box_name is not None and best_inside_ratio >= threshold:
            current_loc = best_box_name

        if track_id not in runtime_state.track_to_obj:
            confirmed = update_pending_track(runtime_state, track_id, base_name, current_loc, now)
            if not confirmed:
                continue

        obj_id, is_reassociated = get_or_assign_object(
            runtime_state,
            track_id,
            base_name,
            current_loc,
            item_box,
            now=now
        )

        info = runtime_state.object_memory[obj_id]
        old_state = info.get("state")
        old_loc = info.get("location")

        if current_loc != "桌面" and current_loc in runtime_state.current_boxes:
            info["last_container_box"] = runtime_state.current_boxes[current_loc]["box"].tolist()

        if is_reassociated:
            if old_state == "IN_BOX_OCCLUDED" and current_loc == old_loc:
                info["visible"] = True
                info["state"] = "IN_BOX_VISIBLE"
                info["last_seen_time"] = now
                info["last_seen_frame"] = runtime_state.frame_count

                append_history(runtime_state, obj_id, f"REAPPEAR:{current_loc}")

                add_event(
                    runtime_state,
                    "REAPPEAR",
                    obj_id,
                    old_loc,
                    current_loc,
                    f"{obj_id}【{info.get('real_name', base_name)}】在 {current_loc} 中重新可见，继承原有记忆。",
                    frame,
                    item_box,
                    unique_key=("REAPPEAR", obj_id, current_loc, int(now // 3))
                )

        seen_obj_ids_this_frame.add(obj_id)

        info["visible"] = True
        info["last_seen_time"] = now
        info["last_seen_frame"] = runtime_state.frame_count
        info["last_track_id"] = int(track_id)

        cx, cy = box_center(item_box)
        runtime_state.item_history.setdefault(obj_id, []).append((cx, cy))

        if len(runtime_state.item_history[obj_id]) > HISTORY_LEN:
            runtime_state.item_history[obj_id].pop(0)

        known_loc = info.get("location", "桌面")

        if current_loc != known_loc:
            if known_loc != "桌面" and current_loc != "桌面":
                continue

            if obj_id not in runtime_state.dwell_tracker or runtime_state.dwell_tracker[obj_id]["target_loc"] != current_loc:
                crop_img = get_crop_from_box(frame, item_box)
                sharpness = calculate_sharpness(crop_img)

                runtime_state.dwell_tracker[obj_id] = {
                    "target_loc": current_loc,
                    "frames": 1,
                    "first_time": now,
                    "last_time": now,
                    "best_crop": crop_img,
                    "best_sharpness": sharpness,
                    "best_box": item_box.copy(),
                    "best_inside_ratio": best_inside_ratio,
                }

            else:
                tracker = runtime_state.dwell_tracker[obj_id]
                tracker["frames"] += 1
                tracker["last_time"] = now

                crop_img = get_crop_from_box(frame, item_box)
                sharpness = calculate_sharpness(crop_img)

                if sharpness > tracker.get("best_sharpness", 0):
                    tracker["best_crop"] = crop_img
                    tracker["best_sharpness"] = sharpness
                    tracker["best_box"] = item_box.copy()
                    tracker["best_inside_ratio"] = best_inside_ratio

            dwell_info = runtime_state.dwell_tracker[obj_id]
            if now - dwell_info["first_time"] >= DWELL_SECONDS:
                from_loc = known_loc
                to_loc = current_loc

                info["location"] = to_loc
                info["visible"] = True
                info["last_seen_time"] = now
                info["last_seen_frame"] = runtime_state.frame_count

                if from_loc == "桌面" and to_loc != "桌面":
                    info["state"] = "IN_BOX_VISIBLE"

                    if to_loc in runtime_state.current_boxes:
                        info["last_container_box"] = runtime_state.current_boxes[to_loc]["box"].tolist()

                    append_history(runtime_state, obj_id, f"PUT_IN:{to_loc}")

                    desc = (
                        f"{obj_id}【{info.get('real_name', base_name)}】"
                        f"被放入 {to_loc}，inside_ratio={dwell_info['best_inside_ratio']:.2f}。"
                    )

                    add_event(
                        runtime_state,
                        "PUT_IN",
                        obj_id,
                        from_loc,
                        to_loc,
                        desc,
                        frame,
                        dwell_info.get("best_box")
                    )

                    if info.get("real_name") == base_name:
                        best_crop = dwell_info.get("best_crop")
                        if best_crop is not None:
                            api_queue.put((obj_id, best_crop, base_name))

                elif from_loc != "桌面" and to_loc == "桌面":
                    info["state"] = "ON_DESK_VISIBLE"

                    append_history(runtime_state, obj_id, f"TAKE_OUT:{from_loc}->桌面")

                    desc = (
                        f"{obj_id}【{info.get('real_name', base_name)}】"
                        f"从 {from_loc} 被取出，当前位置更新为桌面。"
                    )

                    add_event(
                        runtime_state,
                        "TAKE_OUT",
                        obj_id,
                        from_loc,
                        to_loc,
                        desc,
                        frame,
                        dwell_info.get("best_box")
                    )

                runtime_state.dwell_tracker.pop(obj_id, None)

        else:
            runtime_state.dwell_tracker.pop(obj_id, None)

            if current_loc == "桌面":
                if info.get("state") not in {"ON_DESK_VISIBLE"}:
                    info["state"] = "ON_DESK_VISIBLE"
                info["visible"] = True
            else:
                if info.get("state") not in {"IN_BOX_VISIBLE"}:
                    info["state"] = "IN_BOX_VISIBLE"
                info["visible"] = True

    # 3. 遮挡 / 内部防抖状态管理，全部按秒数判断
    for obj_id, info in list(runtime_state.object_memory.items()):
        if obj_id in seen_obj_ids_this_frame:
            continue

        last_seen_time = info.get("last_seen_time", now)
        missing_seconds = now - last_seen_time
        loc = info.get("location", "桌面")
        state = info.get("state")

        if loc != "桌面":
            if missing_seconds >= OCCLUDED_SECONDS and state != "IN_BOX_OCCLUDED":
                info["visible"] = False
                info["state"] = "IN_BOX_OCCLUDED"

                append_history(runtime_state, obj_id, f"OCCLUDED:{loc}")

                add_event(
                    runtime_state,
                    "OCCLUDED",
                    obj_id,
                    loc,
                    loc,
                    f"{obj_id}【{info.get('real_name', info.get('base_class'))}】此前在 {loc}，当前不可见，推断为被盒盖或遮挡物遮住，位置记忆保留。",
                    frame,
                    None,
                    unique_key=("OCCLUDED", obj_id)
                )

        else:
            if missing_seconds >= TEMP_LOST_SECONDS and state not in {"TEMP_LOST", "STALE_TRACK"}:
                info["visible"] = False
                info["state"] = "TEMP_LOST"

            if missing_seconds >= STALE_TRACK_SECONDS and state != "STALE_TRACK":
                info["visible"] = False
                info["state"] = "STALE_TRACK"

    cleanup_stale_pending_tracks(runtime_state, now)


# ==========================================
# 7. 线程函数
# ==========================================
def api_worker(runtime_state):
    """
    后台线程：
    只负责把 PUT_IN 事件截图发给 VLM 识别具体物品名。
    不阻塞视觉主循环。
    """
    while True:
        task = api_queue.get()

        try:
            if task is None:
                break

            obj_id, crop_img, base_name = task

            try:
                real_name = get_vlm_identity(crop_img, base_name)
            except Exception as e:
                print(f"\n❌ 后台 VLM 识别异常: {e}")
                real_name = base_name

            with runtime_state.lock:
                if obj_id in runtime_state.object_memory:
                    runtime_state.object_memory[obj_id]["real_name"] = real_name
                    refresh_event_real_names(runtime_state.event_log, runtime_state.object_memory)
                    print(f"\n✅ [VLM识别完成] {obj_id} 确认为【{real_name}】")

        finally:
            api_queue.task_done()


def capture_loop(runtime_state, frame_buffer):
    cap = None
    read_fail_count = 0

    try:
        cap = create_video_capture()

        if not cap.isOpened():
            print(f"❌ 输入源打开失败: {describe_input_source()}")
            set_camera_status(runtime_state, "failed", "输入源打开失败")
            runtime_state.stop()
            return

        source_fps, frame_width, frame_height = update_capture_metadata(runtime_state, cap)
        set_camera_status(runtime_state, "running")

        print(f"📹 输入源已打开: {describe_input_source()}")
        print(f"📹 输入尺寸: {frame_width}x{frame_height}, 源 FPS: {source_fps:.2f}")

        while runtime_state.is_running():
            ret, frame = cap.read()

            if not ret or frame is None:
                if INPUT_MODE == "video":
                    print("✅ 本地视频读取结束，准备停止实时系统。")
                    runtime_state.stop()
                    break

                read_fail_count += 1
                source_label = live_capture_label()
                error_message = getattr(cap, "last_error", "") if cap is not None else ""

                if read_fail_count < MAX_READ_FAILS_BEFORE_RECONNECT:
                    set_camera_status(runtime_state, "temporary_lost", error_message)
                else:
                    set_camera_status(runtime_state, "reconnecting", error_message)

                if should_log_read_failure(read_fail_count):
                    if INPUT_MODE == "realsense":
                        print("⚠️ RealSense 暂时读不到帧，正在短暂等待...", flush=True)
                    elif INPUT_MODE == "camera":
                        print("⚠️ 普通摄像头暂时读不到帧，正在短暂等待...", flush=True)
                    elif INPUT_MODE == "rtsp":
                        print("⚠️ RTSP 暂时读不到帧，正在短暂等待...", flush=True)
                    else:
                        print(f"⚠️ {source_label} 暂时读不到帧，正在短暂等待...", flush=True)

                    if error_message:
                        print(f"   最近读帧异常: {error_message}", flush=True)

                if read_fail_count >= MAX_READ_FAILS_BEFORE_RECONNECT:
                    if INPUT_MODE == "realsense" and not REALSENSE_RECONNECT_ENABLED:
                        time.sleep(RECONNECT_SLEEP_SECONDS)
                        continue

                    cap, source_fps = reconnect_video_capture(runtime_state, cap, read_fail_count)
                    read_fail_count = 0

                    if cap is None:
                        break

                    continue

                time.sleep(0.05 if read_fail_count <= 3 else 0.1)
                continue

            if read_fail_count > 0:
                print(f"✅ {live_capture_label()} 读帧已恢复。", flush=True)
            read_fail_count = 0
            set_camera_status(runtime_state, "running")

            frame_buffer.set(frame)

            with runtime_state.lock:
                runtime_state.captured_frame_count += 1
                runtime_state.latest_frame = frame.copy()

            if INPUT_MODE == "video" and source_fps > 0:
                time.sleep(max(0.0, 1.0 / source_fps))

    except NotImplementedError as e:
        print(f"❌ {e}")
        set_camera_status(runtime_state, "failed", str(e))
        runtime_state.stop()
    except Exception as e:
        print(f"❌ 采集线程异常: {e}")
        set_camera_status(runtime_state, "failed", str(e))
        runtime_state.stop()
    finally:
        if cap is not None:
            cap.release()
        print("📷 采集线程已退出。")


def extract_detections(result):
    detections = []

    if result.boxes is None or len(result.boxes) <= 0:
        return detections

    boxes = result.boxes.xyxy.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy()
    names = result.names

    if result.boxes.id is not None:
        track_ids = result.boxes.id.int().cpu().numpy()
    else:
        track_ids = [None] * len(boxes)

    for box, cls, track_id in zip(boxes, clss, track_ids):
        base_name = names[int(cls)]
        detections.append({
            "box": box,
            "name": base_name,
            "track_id": track_id,
        })

    return detections


def draw_runtime_overlay(frame, detections, fps):
    for det in detections:
        base_name = det["name"]
        box = det["box"]

        if base_name in BOX_CLASSES:
            draw_detection_box(frame, box, base_name, BOX_COLOR, 2)
        elif base_name in ITEM_CLASSES:
            draw_detection_box(frame, box, base_name, ITEM_COLOR, 2)

    cv2.putText(
        frame,
        f"Proc FPS: {fps:.1f}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        FPS_COLOR,
        2
    )
    cv2.putText(
        frame,
        f"Input Mode: {INPUT_MODE}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        FPS_COLOR,
        2
    )
    cv2.putText(
        frame,
        "Press q to quit",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        FPS_COLOR,
        2
    )


def maybe_print_status(runtime_state, now):
    if QUIET_CONSOLE_WHEN_QA and ENABLE_QA_THREAD:
        return

    with runtime_state.lock:
        frame_count = runtime_state.frame_count
        due_by_frame = (
            STATUS_FRAME_INTERVAL > 0
            and frame_count > 0
            and frame_count % STATUS_FRAME_INTERVAL == 0
            and frame_count != runtime_state.last_status_frame
        )
        due_by_time = now - runtime_state.last_status_time >= STATUS_PRINT_INTERVAL_SECONDS

        if not (due_by_frame or due_by_time):
            return

        runtime_state.last_status_time = now
        runtime_state.last_status_frame = frame_count
        valid_object_count = sum(
            1 for info in runtime_state.object_memory.values()
            if info.get("state") in {"ON_DESK_VISIBLE", "IN_BOX_VISIBLE", "IN_BOX_OCCLUDED"}
        )
        recent_event_count = sum(
            1 for event in runtime_state.event_log
            if event.get("event_type") in CORE_EVENT_TYPES
            and now - event.get("timestamp", now) <= RECENT_EVENT_SECONDS
        )
        fps = runtime_state.fps
        avg_fps = runtime_state.avg_fps

    print(
        f"📌 状态 | Proc FPS: {fps:.1f} | Avg FPS: {avg_fps:.1f} | "
        f"有效物品: {valid_object_count} | 最近核心事件: {recent_event_count}"
    )


def vision_loop(runtime_state, frame_buffer, model):
    writer = None
    last_seq = -1
    prev_time = time.time()
    first_inference_checked = False
    window_created = False

    try:
        while runtime_state.is_running():
            debug_print("🧪 DEBUG: before frame_buffer.get")
            frame, seq, _ = frame_buffer.get()
            debug_print(f"🧪 DEBUG: after frame_buffer.get seq={seq}, has_frame={frame is not None}")

            if frame is None or seq == last_seq:
                time.sleep(0.005)
                continue

            last_seq = seq

            with runtime_state.lock:
                runtime_state.frame_count += 1
                frame_count = runtime_state.frame_count
                if runtime_state.start_frame is None:
                    runtime_state.start_frame = frame.copy()
                    print("📸 [开头截图] 已捕获初始桌面全局图。")

            try:
                if DEBUG_USE_PREDICT_INSTEAD_OF_TRACK:
                    debug_print("🧪 DEBUG: before model.predict")
                    results = model.predict(
                        frame,
                        verbose=False,
                        device=DEVICE,
                        imgsz=INFER_IMGSZ,
                        half=USE_HALF,
                        conf=CONF_THRES,
                        iou=IOU_THRES,
                        max_det=MAX_DET
                    )
                    debug_print("🧪 DEBUG: after model.predict")
                else:
                    debug_print("🧪 DEBUG: before model.track")
                    results = model.track(
                        frame,
                        persist=True,
                        verbose=False,
                        device=DEVICE,
                        imgsz=INFER_IMGSZ,
                        half=USE_HALF,
                        conf=CONF_THRES,
                        iou=IOU_THRES,
                        max_det=MAX_DET
                    )
                    debug_print("🧪 DEBUG: after model.track")
            except Exception as e:
                print(f"❌ YOLO 推理异常: {e}")
                time.sleep(0.05)
                continue

            result = results[0]

            if not first_inference_checked:
                first_inference_checked = True
                print("\n" + "=" * 50)
                print("🔍 [第一次推理后检查]")
                print("🔥 model.device:", getattr(model, "device", "unknown"))

                try:
                    print("🔥 模型参数所在设备:", next(model.model.parameters()).device)
                except Exception as e:
                    print("⚠️ 无法读取模型参数设备:", e)

                try:
                    print("🔥 Ultralytics speed:", result.speed)
                except Exception as e:
                    print("⚠️ 无法读取 speed:", e)

                print("=" * 50 + "\n")

            debug_print("🧪 DEBUG: before extract_detections")
            detections = extract_detections(result)
            debug_print(f"🧪 DEBUG: after extract_detections count={len(detections)}")
            now = time.time()

            if DEBUG_SKIP_STATE_MACHINE:
                debug_print("🧪 DEBUG: skip process_detections_with_state")
                with runtime_state.lock:
                    runtime_state.end_frame = frame.copy()
            else:
                debug_print("🧪 DEBUG: before process_detections_with_state")
                with runtime_state.lock:
                    process_detections_with_state(runtime_state, frame, detections, now)
                    runtime_state.end_frame = frame.copy()
                debug_print("🧪 DEBUG: after process_detections_with_state")

            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0.0
            prev_time = curr_time

            elapsed = curr_time - runtime_state.start_time
            avg_fps = frame_count / elapsed if elapsed > 0 else 0.0

            annotated = frame.copy()
            debug_print("🧪 DEBUG: before draw_runtime_overlay")
            draw_runtime_overlay(annotated, detections, fps)
            debug_print("🧪 DEBUG: after draw_runtime_overlay")

            with runtime_state.lock:
                runtime_state.fps = fps
                runtime_state.avg_fps = avg_fps
                runtime_state.latest_annotated_frame = annotated.copy()

            if ENABLE_RECORDING:
                if writer is None:
                    h, w = annotated.shape[:2]
                    source_fps = runtime_state.source_fps or CAMERA_FPS
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(resolve_path(OUTPUT_PATH), fourcc, source_fps, (w, h))

                    if not writer.isOpened():
                        print(f"❌ 输出视频创建失败: {resolve_path(OUTPUT_PATH)}")
                        writer = None
                    else:
                        print(f"💾 正在保存视频: {resolve_path(OUTPUT_PATH)}")

                if writer is not None:
                    writer.write(annotated)

            if SHOW_WINDOW:
                if not window_created:
                    debug_print("🧪 DEBUG: before cv2.namedWindow")
                    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
                    window_created = True
                    debug_print("🧪 DEBUG: after cv2.namedWindow")

                debug_print("🧪 DEBUG: before cv2.imshow")
                cv2.imshow(WINDOW_TITLE, annotated)
                debug_print("🧪 DEBUG: after cv2.imshow")
                debug_print("🧪 DEBUG: before cv2.waitKey")
                key = cv2.waitKey(1) & 0xFF
                debug_print("🧪 DEBUG: after cv2.waitKey")
                if key == ord("q"):
                    print("👋 已在视觉窗口收到 q，准备退出整个实时系统。")
                    runtime_state.stop()
                    break

            maybe_print_status(runtime_state, curr_time)

    except Exception as e:
        print(f"❌ 视觉线程异常: {e}")
        runtime_state.stop()
    finally:
        if writer is not None:
            writer.release()
        if SHOW_WINDOW and window_created:
            cv2.destroyAllWindows()
        print("👁️ 视觉线程已退出。")


def qa_loop(runtime_state):
    print("\n🤖 实时桌面问答已启动。你可以一边移动物品，一边提问。输入 q / exit / 退出 结束。")
    print("   说明：在问答里输入 q / exit / 退出 会停止整个实时系统。")

    while runtime_state.is_running():
        try:
            print("\n请在当前 PowerShell 窗口输入问题，然后回车。OpenCV 窗口只显示画面，不能输入文字。")
            query = sanitize_text(input("\n🧑‍💻 你：").strip())
        except EOFError:
            print("\n⚠️ 当前运行环境不支持 input()，问答线程已退出；视觉系统会继续运行。")
            break
        except KeyboardInterrupt:
            print("\n👋 问答线程收到 Ctrl+C，准备停止整个实时系统。")
            runtime_state.stop()
            break

        if query.lower() in ["q", "exit", "退出"]:
            print("👋 已收到退出指令，准备停止整个实时系统。")
            runtime_state.stop()
            break

        if not query:
            continue

        with runtime_state.lock:
            object_memory_snapshot = copy.deepcopy(runtime_state.object_memory)
            event_log_snapshot = copy.deepcopy(runtime_state.event_log)
            storyboard_summary = runtime_state.storyboard_summary

        current_memory_text = build_realtime_memory_text(
            object_memory_snapshot,
            event_log_snapshot,
            storyboard_summary=storyboard_summary
        )

        print("🧠 正在根据当前最新桌面记忆思考...")

        try:
            response = chat_with_deepseek(
                current_memory_text=current_memory_text,
                user_query=sanitize_text(query)
            )
        except Exception as e:
            response = diagnose_deepseek_error(e)

        print(f"\n🤖 {response}")


def qa_tkinter_window_loop(runtime_state):
    """
    独立 Tkinter 问答窗口。
    UI 更新只在 Tk 主循环线程里执行；DeepSeek 调用放到后台线程，避免卡住窗口。
    """
    try:
        import tkinter as tk
        from tkinter import scrolledtext
    except Exception as e:
        print(f"❌ Tkinter 加载失败，问答窗口无法启动: {e}")
        return

    root = tk.Tk()
    root.title("昱宝牌智能桌面问答沈旭")
    root.geometry("700x500")
    root.minsize(620, 420)

    root.configure(bg="#eef5ff")

    title_label = tk.Label(
        root,
        text="昱宝牌智能桌面问答沈旭",
        font=("Microsoft YaHei UI", 15, "bold"),
        bg="#eef5ff",
        fg="#0f3d73"
    )
    title_label.pack(fill=tk.X, padx=14, pady=(12, 6))

    chat_text = scrolledtext.ScrolledText(
        root,
        wrap=tk.WORD,
        font=("Microsoft YaHei UI", 10),
        bg="#ffffff",
        fg="#1f2937",
        relief=tk.SOLID,
        bd=1,
        state=tk.DISABLED
    )
    chat_text.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 10))

    input_frame = tk.Frame(root, bg="#eef5ff")
    input_frame.pack(fill=tk.X, padx=14, pady=(0, 12))

    question_entry = tk.Entry(
        input_frame,
        font=("Microsoft YaHei UI", 11),
        relief=tk.SOLID,
        bd=1
    )
    question_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6)

    send_button = tk.Button(
        input_frame,
        text="发送",
        width=8,
        bg="#1d4ed8",
        fg="#ffffff",
        activebackground="#1e40af",
        activeforeground="#ffffff",
        relief=tk.FLAT
    )
    send_button.pack(side=tk.LEFT, padx=(8, 0), ipady=4)

    exit_button = tk.Button(
        input_frame,
        text="退出系统",
        width=10,
        bg="#ef4444",
        fg="#ffffff",
        activebackground="#b91c1c",
        activeforeground="#ffffff",
        relief=tk.FLAT
    )
    exit_button.pack(side=tk.LEFT, padx=(8, 0), ipady=4)

    busy_lock = threading.Lock()
    busy = {"value": False}

    def append_chat(text):
        chat_text.configure(state=tk.NORMAL)
        chat_text.insert(tk.END, text + "\n")
        chat_text.see(tk.END)
        chat_text.configure(state=tk.DISABLED)

    def set_busy(value):
        busy["value"] = value
        send_button.configure(state=(tk.DISABLED if value else tk.NORMAL))
        question_entry.configure(state=(tk.DISABLED if value else tk.NORMAL))
        if not value:
            question_entry.focus_set()

    def answer_worker(question):
        try:
            with runtime_state.lock:
                object_memory_snapshot = copy.deepcopy(runtime_state.object_memory)
                event_log_snapshot = copy.deepcopy(runtime_state.event_log)
                storyboard_summary = runtime_state.storyboard_summary

            current_memory_text = build_realtime_memory_text(
                object_memory_snapshot,
                event_log_snapshot,
                storyboard_summary=storyboard_summary
            )

            answer = chat_with_deepseek(
                current_memory_text=current_memory_text,
                user_query=sanitize_text(question)
            )
        except Exception as e:
            answer = diagnose_deepseek_error(e)

        def update_ui():
            append_chat(f"助手：{sanitize_text(answer)}")
            with busy_lock:
                set_busy(False)

        try:
            root.after(0, update_ui)
        except Exception:
            pass

    def send_question(event=None):
        if not runtime_state.is_running():
            append_chat("系统：视觉系统已停止，无法继续问答。")
            return

        question = sanitize_text(question_entry.get().strip())
        if not question:
            return

        with busy_lock:
            if busy["value"]:
                return
            set_busy(True)

        question_entry.delete(0, tk.END)
        append_chat(f"用户：{question}")
        append_chat("助手：正在根据当前桌面记忆思考...")

        worker = threading.Thread(
            target=answer_worker,
            args=(question,),
            daemon=True,
            name="TkinterQADeepSeekWorker"
        )
        worker.start()

    def exit_system():
        append_chat("系统：正在退出实时系统...")
        runtime_state.stop()
        root.after(150, root.destroy)

    def close_window_only():
        append_chat("系统：问答窗口已关闭，视觉系统继续运行。")
        root.after(150, root.destroy)

    def poll_runtime_state():
        if AUTO_STOP_SECONDS > 0 and time.time() - runtime_state.start_time >= AUTO_STOP_SECONDS:
            append_chat(f"系统：自动测试时间 {AUTO_STOP_SECONDS} 秒已到，正在退出实时系统。")
            runtime_state.stop()
            root.after(500, root.destroy)
            return

        if not runtime_state.is_running():
            try:
                append_chat("系统：视觉系统已停止，问答窗口即将关闭。")
                root.after(800, root.destroy)
            except Exception:
                pass
            return

        root.after(500, poll_runtime_state)

    send_button.configure(command=send_question)
    exit_button.configure(command=exit_system)
    question_entry.bind("<Return>", send_question)
    root.protocol("WM_DELETE_WINDOW", close_window_only)

    append_chat("系统：问答窗口已启动。请在下方输入问题，按 Enter 或点击“发送”。")
    append_chat("系统：OpenCV 窗口只显示实时画面，问题请在本窗口输入。")
    question_entry.focus_set()
    root.after(500, poll_runtime_state)

    try:
        root.mainloop()
    except Exception as e:
        print(f"❌ Tkinter 问答窗口异常: {e}")


def get_package_version(package_name):
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT INSTALLED"
    except Exception as e:
        return f"读取失败: {e}"


def configure_console_quietness():
    if not (QUIET_CONSOLE_WHEN_QA and ENABLE_QA_THREAD):
        return

    warnings.filterwarnings("ignore", message=".*not enough matching points.*")

    for logger_name in ["ultralytics", "ultralytics.trackers", "ultralytics.utils"]:
        logging.getLogger(logger_name).setLevel(logging.ERROR)

    try:
        from ultralytics.utils import LOGGER
        LOGGER.setLevel(logging.ERROR)
    except Exception:
        pass


def print_environment_check():
    """
    启动前环境检测。
    只打印信息，不改变主流程，方便定位 Windows 原生层崩溃。
    """
    print("\n" + "=" * 60)
    print("🧪 [环境检测]")
    print("sys.executable:", sys.executable)
    print("torch.__version__:", torch.__version__)
    print("torch.version.cuda:", torch.version.cuda)
    print("torch.cuda.is_available():", torch.cuda.is_available())

    if torch.cuda.is_available():
        try:
            print("torch.cuda.get_device_name(0):", torch.cuda.get_device_name(0))
        except Exception as e:
            print("torch.cuda.get_device_name(0) 读取失败:", e)
    else:
        print("torch.cuda.get_device_name(0): NO CUDA")

    print("cv2.__version__:", cv2.__version__)
    print("ultralytics version:", get_package_version("ultralytics"))
    print("DEEPSEEK_API_KEY:", "已检测到" if os.getenv("DEEPSEEK_API_KEY") else "未检测到")
    print("DASHSCOPE_API_KEY:", "已检测到" if os.getenv("DASHSCOPE_API_KEY") else "未检测到")
    print("HTTP_PROXY:", "存在" if (os.getenv("HTTP_PROXY") or os.getenv("http_proxy")) else "不存在")
    print("HTTPS_PROXY:", "存在" if (os.getenv("HTTPS_PROXY") or os.getenv("https_proxy")) else "不存在")
    print("ALL_PROXY:", "存在" if (os.getenv("ALL_PROXY") or os.getenv("all_proxy")) else "不存在")

    try:
        import pyrealsense2  # noqa: F401
        print("pyrealsense2 import: OK")
    except Exception as e:
        print("pyrealsense2 import: FAILED", e)

    model_path = resolve_path(MODEL_PATH)
    print("MODEL_PATH:", model_path)
    print("MODEL_PATH exists:", os.path.exists(model_path))
    print("INPUT_MODE:", INPUT_MODE)
    print("SHOW_WINDOW:", SHOW_WINDOW)
    print("ENABLE_RECORDING:", ENABLE_RECORDING)
    print("ENABLE_QA_THREAD:", ENABLE_QA_THREAD)
    print("USE_TKINTER_QA_WINDOW:", USE_TKINTER_QA_WINDOW)
    print("USE_WEB_DASHBOARD:", USE_WEB_DASHBOARD)
    print("WEB_HOST:", WEB_HOST)
    print("WEB_PORT:", WEB_PORT)
    print("QUIET_CONSOLE_WHEN_QA:", QUIET_CONSOLE_WHEN_QA)
    print("STATUS_PRINT_INTERVAL_SECONDS:", STATUS_PRINT_INTERVAL_SECONDS)
    print("USE_HALF_FORCE:", USE_HALF_FORCE)
    print("USE_HALF:", USE_HALF)
    print("DEBUG_MODE:", DEBUG_MODE)
    print("DEBUG_USE_PREDICT_INSTEAD_OF_TRACK:", DEBUG_USE_PREDICT_INSTEAD_OF_TRACK)
    print("DEBUG_SKIP_STATE_MACHINE:", DEBUG_SKIP_STATE_MACHINE)
    print("DEBUG_REALSENSE_ONLY:", DEBUG_REALSENSE_ONLY)
    print("DEBUG_SINGLE_FRAME_TEST:", DEBUG_SINGLE_FRAME_TEST)
    print("DEBUG_AUTO_MEMORY_TEXT_TEST:", DEBUG_AUTO_MEMORY_TEXT_TEST)
    print("AUTO_MEMORY_TEXT_INTERVAL_SECONDS:", AUTO_MEMORY_TEXT_INTERVAL_SECONDS)
    print("AUTO_STOP_SECONDS:", AUTO_STOP_SECONDS)
    print("REALSENSE_RECONNECT_ENABLED:", REALSENSE_RECONNECT_ENABLED)
    print("MAX_READ_FAILS_BEFORE_RECONNECT:", MAX_READ_FAILS_BEFORE_RECONNECT)
    print("RECONNECT_SLEEP_SECONDS:", RECONNECT_SLEEP_SECONDS)
    print("=" * 60 + "\n")


def debug_realsense_only_test():
    """
    只测试 D455 彩色流。
    不运行 YOLO，不调用 imshow，读取 100 帧后退出。
    """
    print("\n" + "=" * 60)
    print("🧪 [测试 1] RealSense-only 取流测试开始")

    cap = None

    try:
        cap = RealSenseColorCapture(REALSENSE_WIDTH, REALSENSE_HEIGHT, REALSENSE_FPS)
        print("🧪 DEBUG: RealSenseColorCapture opened:", cap.isOpened())

        if not cap.isOpened():
            print("❌ RealSense 打开失败")
            return

        for index in range(1, 101):
            ok, frame = cap.read()

            if not ok or frame is None:
                print(f"❌ 第 {index} 帧读取失败")
                time.sleep(0.05)
                continue

            if index % 10 == 0:
                print(
                    f"🧪 frame {index}: shape={frame.shape}, "
                    f"dtype={frame.dtype}, mean={float(np.mean(frame)):.2f}"
                )

        print("✅ RealSense-only 取流测试完成：已读取 100 帧")

    except Exception as e:
        print(f"❌ RealSense-only 测试异常: {e}")
    finally:
        if cap is not None:
            cap.release()
        print("🧪 [测试 1] RealSense-only 取流测试结束")
        print("=" * 60 + "\n")


def print_yolo_result_summary(label, result):
    print(f"🧪 {label}: result.speed =", getattr(result, "speed", "UNKNOWN"))
    print(f"🧪 {label}: result.names =", getattr(result, "names", "UNKNOWN"))

    if result.boxes is None:
        print(f"🧪 {label}: 检测框数量 = 0")
        print(f"🧪 {label}: 检测类别 = []")
        return

    box_count = len(result.boxes)
    print(f"🧪 {label}: 检测框数量 = {box_count}")

    detected_names = []
    if box_count > 0:
        clss = result.boxes.cls.cpu().numpy()
        names = result.names
        detected_names = [names[int(cls)] for cls in clss]

    print(f"🧪 {label}: 检测类别 = {detected_names}")


def debug_single_frame_yolo_test(model):
    """
    不启线程、不显示窗口、不跑状态机。
    只取一帧，分别测试 model.predict 和 model.track。
    """
    print("\n" + "=" * 60)
    print("🧪 [测试 2] 单帧 YOLO predict / track 测试开始")

    cap = None

    try:
        print("🧪 DEBUG: before create_video_capture")
        cap = create_video_capture()
        print("🧪 DEBUG: after create_video_capture, opened:", cap.isOpened())

        if not cap.isOpened():
            print(f"❌ 输入源打开失败: {describe_input_source()}")
            return

        ok, frame = cap.read()
        if not ok or frame is None:
            print("❌ 单帧读取失败")
            return

        print("🧪 DEBUG: frame.shape =", frame.shape)
        print("🧪 DEBUG: frame.dtype =", frame.dtype)
        debug_frame_path = resolve_path("debug_first_frame.jpg")
        cv2.imwrite(debug_frame_path, frame)
        print("💾 已保存首帧:", debug_frame_path)

        print("\n🧪 A. before model.predict half=False")
        predict_results = model.predict(
            frame,
            verbose=False,
            device=DEVICE,
            imgsz=INFER_IMGSZ,
            half=False,
            conf=CONF_THRES,
            iou=IOU_THRES,
            max_det=MAX_DET
        )
        print("🧪 A. after model.predict half=False")
        print_yolo_result_summary("predict half=False", predict_results[0])

        print("\n🧪 B. before model.track half=False persist=True")
        track_results = model.track(
            frame,
            persist=True,
            verbose=False,
            device=DEVICE,
            imgsz=INFER_IMGSZ,
            half=False,
            conf=CONF_THRES,
            iou=IOU_THRES,
            max_det=MAX_DET
        )
        print("🧪 B. after model.track half=False persist=True")
        print_yolo_result_summary("track half=False", track_results[0])

        if USE_HALF_FORCE and DEVICE.startswith("cuda"):
            print("\n🧪 C. before model.predict half=True")
            half_results = model.predict(
                frame,
                verbose=False,
                device=DEVICE,
                imgsz=INFER_IMGSZ,
                half=True,
                conf=CONF_THRES,
                iou=IOU_THRES,
                max_det=MAX_DET
            )
            print("🧪 C. after model.predict half=True")
            print_yolo_result_summary("predict half=True", half_results[0])

        print("✅ 单帧 YOLO predict / track 测试完成")

    except Exception as e:
        print(f"❌ 单帧 YOLO 测试异常: {e}")
    finally:
        if cap is not None:
            cap.release()
        print("🧪 [测试 2] 单帧 YOLO predict / track 测试结束")
        print("=" * 60 + "\n")


# ==========================================
# 8. 启动、退出与清理
# ==========================================
def print_startup_info():
    print("🚀 [系统启动] AMTC 智能桌面状态记忆系统 V3.3 Realtime")
    print("📌 实时版：采集线程 + 视觉线程 + 问答线程，宁可丢旧帧也不排队延迟。")
    print("📌 VLM 只在 PUT_IN 事件截图识别时后台调用；默认不做频繁故事板全局分析。")
    print(f"当前运行的 Python 路径: {sys.executable}")
    print(f"CUDA 是否可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"✅ 检测到 GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("❌ 未检测到 CUDA，程序将使用 CPU")
    print(f"当前输入模式: {INPUT_MODE}")
    print(f"输入源: {describe_input_source()}")
    print(f"YOLO 模型路径: {resolve_path(MODEL_PATH)}")
    print(f"显示窗口: {SHOW_WINDOW}")
    print(f"保存视频: {ENABLE_RECORDING}")
    print(f"问答模式: ENABLE_QA_THREAD={ENABLE_QA_THREAD}, USE_TKINTER_QA_WINDOW={USE_TKINTER_QA_WINDOW}")
    print(f"Web 控制面板: USE_WEB_DASHBOARD={USE_WEB_DASHBOARD}, URL=http://{WEB_HOST}:{WEB_PORT}")
    print(f"YOLO 推理参数: imgsz={INFER_IMGSZ}, conf={CONF_THRES}, iou={IOU_THRES}, max_det={MAX_DET}")
    print(f"设备参数: device={DEVICE}, half={USE_HALF}")
    print(f"控制台安静模式: QUIET_CONSOLE_WHEN_QA={QUIET_CONSOLE_WHEN_QA}, STATUS_PRINT_INTERVAL_SECONDS={STATUS_PRINT_INTERVAL_SECONDS}")


def load_model():
    model_path = resolve_path(MODEL_PATH)

    print(f"🔍 正在检查 YOLO 模型文件: {model_path}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"\nYOLO 模型文件不存在:\n{model_path}\n\n"
            f"请检查 MODEL_PATH 是否正确。\n"
            f"你当前设置的 MODEL_PATH 是:\n{MODEL_PATH}\n"
        )

    model = YOLO(model_path)
    model.to(DEVICE)

    print(f"🔥 YOLO 模型已成功加载: {model_path}")
    print(f"🔥 YOLO 模型已移动到设备: {DEVICE}")
    print(f"📚 模型类别名: {model.names}")

    return model


def save_runtime_snapshot(runtime_state):
    with runtime_state.lock:
        refresh_event_real_names(runtime_state.event_log, runtime_state.object_memory)
        object_memory_snapshot = copy.deepcopy(runtime_state.object_memory)
        event_log_snapshot = copy.deepcopy(runtime_state.event_log)

    save_json_files(object_memory_snapshot, event_log_snapshot)


def shutdown_workers(runtime_state, threads):
    runtime_state.stop()

    for thread in threads:
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)


def main():
    os.chdir(BASE_DIR)
    configure_console_quietness()
    print_startup_info()
    print_environment_check()

    if DEBUG_REALSENSE_ONLY:
        debug_realsense_only_test()
        return

    try:
        model = load_model()
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    if DEBUG_SINGLE_FRAME_TEST:
        debug_single_frame_yolo_test(model)
        return

    runtime_state = RuntimeState()
    frame_buffer = LatestFrameBuffer()
    web_thread = None

    worker_thread = threading.Thread(
        target=api_worker,
        args=(runtime_state,),
        daemon=True,
        name="VLMWorker"
    )
    capture_thread = threading.Thread(
        target=capture_loop,
        args=(runtime_state, frame_buffer),
        daemon=True,
        name="CaptureThread"
    )
    vision_thread = threading.Thread(
        target=vision_loop,
        args=(runtime_state, frame_buffer, model),
        daemon=False,
        name="VisionLoop"
    )
    qa_thread = None
    if ENABLE_QA_THREAD and not USE_TKINTER_QA_WINDOW:
        qa_thread = threading.Thread(
            target=qa_loop,
            args=(runtime_state,),
            daemon=True,
            name="QALoop"
        )

    worker_thread.start()
    capture_thread.start()
    vision_thread.start()

    if USE_WEB_DASHBOARD:
        try:
            from web_dashboard import start_web_dashboard
            web_thread = start_web_dashboard(
                runtime_state=runtime_state,
                build_realtime_memory_text=build_realtime_memory_text,
                chat_with_deepseek=chat_with_deepseek,
                sanitize_text=sanitize_text,
                host=WEB_HOST,
                port=WEB_PORT,
                input_mode=INPUT_MODE,
                device=DEVICE,
                torch_cuda_available=torch.cuda.is_available(),
                torch_device_name=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO CUDA"),
                core_event_types=CORE_EVENT_TYPES,
            )
            print(f"✅ Web 控制面板已启动：http://{WEB_HOST}:{WEB_PORT}")
        except Exception as e:
            print(f"❌ Web 控制面板启动失败: {e}")

    if qa_thread is not None:
        qa_thread.start()
    elif ENABLE_QA_THREAD and USE_TKINTER_QA_WINDOW:
        print("✅ 已启用 Tkinter 问答窗口，PowerShell 不再接收问题输入。")
    else:
        print("🧪 DEBUG: 问答线程已禁用。")

    threads_to_join = [capture_thread, vision_thread]
    last_auto_memory_text_test_time = 0.0

    try:
        if ENABLE_QA_THREAD and USE_TKINTER_QA_WINDOW:
            qa_tkinter_window_loop(runtime_state)

        while runtime_state.is_running():
            if AUTO_STOP_SECONDS > 0 and time.time() - runtime_state.start_time >= AUTO_STOP_SECONDS:
                print(f"🧪 自动测试时间 {AUTO_STOP_SECONDS} 秒已到，准备退出。")
                runtime_state.stop()
                break

            if (
                DEBUG_AUTO_MEMORY_TEXT_TEST
                and time.time() - last_auto_memory_text_test_time >= AUTO_MEMORY_TEXT_INTERVAL_SECONDS
            ):
                last_auto_memory_text_test_time = time.time()
                test_query = "当前桌面上有什么？"

                with runtime_state.lock:
                    object_memory_snapshot = copy.deepcopy(runtime_state.object_memory)
                    event_log_snapshot = copy.deepcopy(runtime_state.event_log)
                    storyboard_summary = runtime_state.storyboard_summary

                memory_text = build_realtime_memory_text(
                    object_memory_snapshot,
                    event_log_snapshot,
                    storyboard_summary=storyboard_summary
                )

                print(
                    f"🧪 Stage 3B: 自动构造测试问题【{test_query}】，"
                    f"memory_text 长度={len(memory_text)}，不调用 DeepSeek。"
                )

            if not vision_thread.is_alive():
                runtime_state.stop()
                break

            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n👋 收到 Ctrl+C，正在安全退出...")
        runtime_state.stop()
    finally:
        shutdown_workers(runtime_state, threads_to_join)

        if SHOW_WINDOW:
            cv2.destroyAllWindows()

        api_queue.put(None)
        if worker_thread.is_alive():
            worker_thread.join(timeout=API_EXIT_WAIT_SECONDS)

        save_runtime_snapshot(runtime_state)

        total_time = time.time() - runtime_state.start_time
        with runtime_state.lock:
            frame_count = runtime_state.frame_count
            avg_fps = frame_count / total_time if total_time > 0 else 0.0
            valid_object_count = sum(
                1 for info in runtime_state.object_memory.values()
                if info.get("state") in {"ON_DESK_VISIBLE", "IN_BOX_VISIBLE", "IN_BOX_OCCLUDED"}
            )
            core_event_count = sum(
                1 for event in runtime_state.event_log
                if event.get("event_type") in CORE_EVENT_TYPES
            )

        print("\n" + "=" * 50)
        print("✅ 实时系统已退出")
        print(f"📊 已处理帧数: {frame_count}")
        print(f"📊 平均处理 FPS: {avg_fps:.2f}")
        print(f"📊 有效物品数量: {valid_object_count}")
        print(f"📊 核心事件数量: {core_event_count}")
        print("=" * 50)


if __name__ == "__main__":
    main()

















































































































































