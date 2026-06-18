import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import sys
import cv2
import json
import time
import queue
import torch
import threading
import numpy as np
from ultralytics import YOLO

from llm_api import get_vlm_identity, analyze_video_storyboard, analyze_action_keyframes
from deepseek_brain import chat_with_deepseek


# ==========================================
# 1. 基础配置
# ==========================================
MODEL_PATH = "runs/segment/amtc_smart_desk/weights/best.pt"
VIDEO_PATH = "test_video1.mp4"
OUTPUT_PATH = "output_result_stateful_v3_9_core_history_memory.mp4"

MEMORY_JSON_PATH = "desk_memory.json"
EVENT_JSON_PATH = "event_log.json"

BOX_CLASSES = {"box_blue", "box_green", "box_red"}
ITEM_CLASSES = {"book", "card", "drink", "earphones", "pen", "snack"}

# 高速稳定参数
INFER_IMGSZ = 384
CONF_THRES = 0.35
IOU_THRES = 0.50
MAX_DET = 20

# 视觉判断参数
DWELL_THRESHOLD = 15
HISTORY_LEN = 10
MOVE_THRESHOLD = 20

# 新 track 必须连续出现 N 帧才进入长期记忆，减少碎片 ID
TRACK_CONFIRM_FRAMES = 5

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

# 严格取出阈值：即使物体被判为“桌面”，如果它仍有较大比例压在原盒子内部，
# 不触发 TAKE_OUT，避免盒口边缘/盒盖遮挡造成误判。
TAKEOUT_MAX_INSIDE_RATIO = 0.12

# 桌面物品短暂消失：内部防抖，不打印，不进大模型
TEMP_LOST_AFTER_FRAMES = 90

# 内部过期轨迹：只用于清理 track 碎片，不打印，不进大模型
STALE_TRACK_AFTER_FRAMES = 300

# 盒子里的物品消失：认为被遮挡或盒盖盖住
OCCLUDED_AFTER_FRAMES = 35

# 上传给 VLM 的事件关键帧数量上限
MAX_STORYBOARD_EVENT_FRAMES = 8

# 为了减少视频结束后的 VLM 耗时，只上传真正有视觉价值的事件帧。
# OCCLUDED 由程序状态机判断，不再上传给 VLM。
EVENT_FRAME_TYPES_FOR_VLM = {"PUT_IN", "TAKE_OUT"}

# 多实例类别，尤其 pen 容易出现多支，不轻易把桌面上的 pen 互相关联
MULTI_INSTANCE_CLASSES = {"pen"}

# 容易出现短时误分类的类别组。
# 例如零食包装在某些角度可能被 YOLO 临时识别成 card。
CONFUSABLE_CLASS_GROUPS = [
    {"snack", "card"},
]

# V3.9 Core History Memory：最终只保留核心事件
CORE_EVENT_TYPES = {"PUT_IN", "OCCLUDED", "REAPPEAR", "TAKE_OUT"}

# 可视化颜色 BGR
BOX_COLOR = (255, 0, 0)
ITEM_COLOR = (0, 255, 0)
FPS_COLOR = (0, 255, 255)
EVENT_COLOR = (0, 0, 255)
TEXT_BG_COLOR = (0, 0, 0)


# ==========================================
# 2. 设备配置
# ==========================================
print("当前运行的 Python 路径:", sys.executable)
print("CUDA 可用性:", torch.cuda.is_available())

if torch.cuda.is_available():
    DEVICE = "cuda:0"
    print("✅ 检测到 GPU:", torch.cuda.get_device_name(0))
else:
    DEVICE = "cpu"
    print("❌ 未检测到 CUDA，程序将使用 CPU")


# ==========================================
# 3. 后台 VLM 识别队列
# ==========================================
api_queue = queue.Queue()


def api_worker(object_memory):
    """
    后台线程：
    只负责把截图发给 VLM 识别具体物品名。
    不阻塞主视频处理。
    """
    while True:
        task = api_queue.get()

        if task is None:
            break

        obj_id, crop_img, base_name = task

        try:
            real_name = get_vlm_identity(crop_img, base_name)
        except Exception as e:
            print(f"\n❌ 后台 VLM 识别异常: {e}")
            real_name = base_name

        if obj_id in object_memory:
            object_memory[obj_id]["real_name"] = real_name
            print(f"\n✅ [VLM识别完成] {obj_id} 确认为【{real_name}】")

        api_queue.task_done()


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


def classes_compatible(class_a, class_b):
    """
    判断两个检测类别是否可以视为短时误分类下的兼容类别。
    兼容只用于遮挡重关联和盒内噪声抑制，不会改写已锁定对象的 base_class。
    """
    if class_a == class_b:
        return True

    for group in CONFUSABLE_CLASS_GROUPS:
        if class_a in group and class_b in group:
            return True

    return False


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



def get_relation_crop_from_boxes(frame, item_box, container_box, padding_ratio=0.22):
    """
    关键动作局部关系图：裁出“物品 + 目标盒子 + 少量桌面背景”。

    用途：
    - PUT_IN：让 VLM 看到物品和盒子的相对关系。
    - TAKE_OUT：让 VLM 看到物品已经离开原盒子并位于桌面区域。

    注意：这不是物品小裁图。物品小裁图只截物品本身，用于识别具体名称。
    """
    if frame is None or item_box is None or container_box is None:
        return None

    h, w = frame.shape[:2]
    ix1, iy1, ix2, iy2 = item_box
    bx1, by1, bx2, by2 = container_box

    x1 = min(ix1, bx1)
    y1 = min(iy1, by1)
    x2 = max(ix2, bx2)
    y2 = max(iy2, by2)

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad = max(bw, bh) * padding_ratio

    cx1 = clamp_int(x1 - pad, 0, w - 1)
    cy1 = clamp_int(y1 - pad, 0, h - 1)
    cx2 = clamp_int(x2 + pad, 0, w - 1)
    cy2 = clamp_int(y2 + pad, 0, h - 1)

    if cx2 <= cx1 or cy2 <= cy1:
        return None

    crop = frame[cy1:cy2, cx1:cx2].copy()
    return crop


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



# ==========================================
# 4.1 面向问答的中文化记忆整理
# ==========================================
CLASS_CN = {
    "book": "书",
    "card": "卡片",
    "drink": "饮料",
    "earphones": "耳机",
    "pen": "笔",
    "snack": "零食",
}

BOX_CN = {
    "box_blue": "蓝盒子",
    "box_red": "红盒子",
    "box_green": "绿盒子",
    "桌面": "桌面",
}

MEASURE_WORD = {
    "book": "本",
    "card": "张",
    "drink": "杯",
    "earphones": "副",
    "pen": "支",
    "snack": "包",
}

NUMBER_CN = {
    1: "一",
    2: "两",
    3: "三",
    4: "四",
    5: "五",
    6: "六",
    7: "七",
    8: "八",
    9: "九",
    10: "十",
}


def cn_box_name(location):
    return BOX_CN.get(location, location)


def normalize_item_name(real_name, base_class):
    """
    把程序内部英文类别转换成问答可读的中文名称。
    如果 VLM 已经识别出“薯片/百事可乐”等具体名称，则优先保留。
    """
    real_name = sanitize_text(real_name).strip()
    base_class = sanitize_text(base_class).strip()

    if not real_name:
        return CLASS_CN.get(base_class, base_class or "物品")

    lower = real_name.lower()

    # VLM 返回英文类别或原始 base_class 时，转成中文。
    if lower == base_class.lower() or lower in CLASS_CN:
        return CLASS_CN.get(lower, CLASS_CN.get(base_class, base_class or "物品"))

    # 避免把括号、句号等多余内容带进问答。
    for ch in ["。", ".", "，", ",", "：", ":", "；", ";"]:
        real_name = real_name.replace(ch, "")

    return real_name[:12]


def quantity_phrase(name, base_class, count):
    if count <= 0:
        return ""

    unit = MEASURE_WORD.get(base_class, "个")

    if count == 1:
        return f"一{unit}{name}"

    num = NUMBER_CN.get(count, str(count))
    return f"{num}{unit}{name}"


def join_cn_phrases(items):
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return "、".join(items[:-1]) + "和" + items[-1]


def build_desk_visible_text(object_memory):
    """
    生成给 DeepSeek 优先读取的自然语言桌面摘要，避免回答 book(obj_028) 这种机械格式。
    """
    counter = {}

    for _, info in object_memory.items():
        state = info.get("state")
        location = info.get("location")

        if state != "ON_DESK_VISIBLE" or location != "桌面":
            continue

        base_class = info.get("base_class", "unknown")
        name = normalize_item_name(info.get("real_name"), base_class)
        key = (name, base_class)
        counter[key] = counter.get(key, 0) + 1

    if not counter:
        return "当前桌面上没有可靠可见物品记录。"

    phrases = [quantity_phrase(name, base_class, count) for (name, base_class), count in sorted(counter.items())]
    return f"桌面上有{join_cn_phrases(phrases)}。"


def build_box_content_text(object_memory, event_log=None, seen_box_classes=None):
    """
    根据当前 object_memory 动态生成盒内物品索引。

    这不是写死答案：
    - 只有当前 location 是盒子，且 state 是 IN_BOX_VISIBLE / IN_BOX_OCCLUDED 的物品，才算盒内物品。
    - TAKE_OUT 后对象 location 会变成“桌面”，因此会自动从盒内索引中消失。
    - 空盒子只来自本次视频中 YOLO 见过的盒子，或核心事件涉及过的盒子，不人工固定三盒。
    """
    event_log = event_log or []
    seen_box_classes = set(seen_box_classes or [])

    box_items = {}
    relevant_boxes = set(seen_box_classes)

    for event in event_log:
        for loc_key in ["from_loc", "to_loc"]:
            loc = event.get(loc_key)
            if loc in BOX_CLASSES:
                relevant_boxes.add(loc)

    for _, info in object_memory.items():
        state = info.get("state")
        location = info.get("location")

        if location == "桌面":
            continue

        if state not in {"IN_BOX_VISIBLE", "IN_BOX_OCCLUDED"}:
            continue

        relevant_boxes.add(location)
        base_class = info.get("base_class", "unknown")
        name = normalize_item_name(info.get("real_name"), base_class)
        box_items.setdefault(location, {})[(name, base_class)] = box_items.setdefault(location, {}).get((name, base_class), 0) + 1

    if not relevant_boxes:
        return "当前没有可靠盒内物品记录。"

    lines = []
    box_order = ["box_blue", "box_red", "box_green"]
    ordered_boxes = [b for b in box_order if b in relevant_boxes] + sorted([b for b in relevant_boxes if b not in box_order])

    for box_name in ordered_boxes:
        counter = box_items.get(box_name, {})
        if counter:
            phrases = [quantity_phrase(name, base_class, count) for (name, base_class), count in sorted(counter.items())]
            lines.append(f"- {cn_box_name(box_name)}里有{join_cn_phrases(phrases)}。")
        else:
            lines.append(f"- {cn_box_name(box_name)}当前没有可靠盒内物品记录。")

    return "\n".join(lines)


def build_state_text(object_memory):
    """
    给大模型的当前物品事实表。
    尽量中文化，不输出 obj_id，避免问答直接照抄内部编号。
    """
    lines = []

    for _, info in object_memory.items():
        state = info.get("state", "UNKNOWN")

        if state not in {"ON_DESK_VISIBLE", "IN_BOX_VISIBLE", "IN_BOX_OCCLUDED"}:
            continue

        base_class = info.get("base_class", "unknown")
        name = normalize_item_name(info.get("real_name"), base_class)
        location = info.get("location", "未知")
        loc_cn = cn_box_name(location)

        if state == "ON_DESK_VISIBLE":
            lines.append(f"- {name}：在桌面上。")
        elif state == "IN_BOX_VISIBLE":
            lines.append(f"- {name}：在{loc_cn}里。")
        elif state == "IN_BOX_OCCLUDED":
            lines.append(f"- {name}：在{loc_cn}里。")

    if not lines:
        return "当前没有可靠物品位置事实。"

    return "\n".join(lines)


def build_event_text(event_log, max_events=30):
    """
    只输出核心事件，但转成自然中文。
    """
    if not event_log:
        return "暂无核心历史事件。"

    filtered_events = [e for e in event_log if e.get("event_type") in CORE_EVENT_TYPES]

    if not filtered_events:
        return "暂无核心历史事件。"

    recent_events = filtered_events[-max_events:]

    lines = []
    for e in recent_events:
        event_type = e.get("event_type")
        base_class = e.get("base_class", "unknown")
        real_name = normalize_item_name(e.get("real_name"), base_class)
        from_loc = cn_box_name(e.get("from_loc"))
        to_loc = cn_box_name(e.get("to_loc"))
        t = e.get("time")

        if event_type == "PUT_IN":
            sentence = f"{real_name}被放入{to_loc}。"
        elif event_type == "OCCLUDED":
            sentence = f"{real_name}在{to_loc}里被遮挡。"
        elif event_type == "REAPPEAR":
            sentence = f"{real_name}在{to_loc}里重新可见。"
        elif event_type == "TAKE_OUT":
            sentence = f"{real_name}从{from_loc}取出到桌面。"
        else:
            sentence = f"{real_name}发生了{event_type}。"

        lines.append(f"- [{t}] {sentence}")

    return "\n".join(lines)


def build_box_history_text(event_log, object_memory):
    """
    生成“历史放入记录”，用于回答：这个盒子里放入过什么、刚才发生过什么。

    与【当前盒内物品】不同：
    - 当前问题只看最终 location/state；
    - 历史问题看 PUT_IN / TAKE_OUT 事件，并说明是否后来取出。
    """
    if not event_log:
        return "暂无盒子历史放入记录。"

    box_entries = {}

    for event in event_log:
        if event.get("event_type") != "PUT_IN":
            continue

        box_name = event.get("to_loc")
        obj_id = event.get("object_id")

        if box_name not in BOX_CLASSES or not obj_id:
            continue

        box_entries.setdefault(box_name, {})[obj_id] = {
            "base_class": event.get("base_class", "unknown"),
            "real_name": event.get("real_name", event.get("base_class", "unknown")),
        }

    if not box_entries:
        return "暂无盒子历史放入记录。"

    lines = []
    box_order = ["box_blue", "box_red", "box_green"]
    ordered_boxes = [b for b in box_order if b in box_entries] + sorted([b for b in box_entries if b not in box_order])

    for box_name in ordered_boxes:
        all_counter = {}
        still_counter = {}
        taken_counter = {}

        for obj_id, meta in box_entries[box_name].items():
            info = object_memory.get(obj_id, {})
            base_class = info.get("base_class") or meta.get("base_class", "unknown")
            real_name = info.get("real_name") or meta.get("real_name", base_class)
            name = normalize_item_name(real_name, base_class)
            key = (name, base_class)

            all_counter[key] = all_counter.get(key, 0) + 1

            current_loc = info.get("location")
            current_state = info.get("state")
            if current_loc == box_name and current_state in {"IN_BOX_VISIBLE", "IN_BOX_OCCLUDED"}:
                still_counter[key] = still_counter.get(key, 0) + 1
            else:
                taken_counter[key] = taken_counter.get(key, 0) + 1

        all_phrases = [quantity_phrase(name, base_class, count) for (name, base_class), count in sorted(all_counter.items())]
        still_phrases = [quantity_phrase(name, base_class, count) for (name, base_class), count in sorted(still_counter.items())]
        taken_phrases = [quantity_phrase(name, base_class, count) for (name, base_class), count in sorted(taken_counter.items())]

        line = f"- {cn_box_name(box_name)}放入过{join_cn_phrases(all_phrases)}"

        if still_phrases and taken_phrases:
            line += f"，其中{join_cn_phrases(still_phrases)}目前还在盒子里，{join_cn_phrases(taken_phrases)}后来已经取出。"
        elif still_phrases:
            line += "，目前仍在盒子里。"
        elif taken_phrases:
            line += "，后来已经取出。"
        else:
            line += "。"

        lines.append(line)

    return "\n".join(lines)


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
            "last_track_id": info.get("last_track_id"),
        }

    core_events_to_save = [
        e for e in event_log
        if e.get("event_type") in CORE_EVENT_TYPES
    ]

    with open(MEMORY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(memory_to_save, f, ensure_ascii=False, indent=2)

    with open(EVENT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(core_events_to_save, f, ensure_ascii=False, indent=2)

    print(f"💾 已保存 {MEMORY_JSON_PATH} 和 {EVENT_JSON_PATH}")


# ==========================================
# 5. 主程序
# ==========================================
def main():
    print("🚀 [系统启动] 正在加载 AMTC 智能桌面状态记忆系统 V3.9 Core History Memory...")
    print("📌 V3.9 Core History Memory：识别、追踪、放入、物品小裁图识别、关键动作局部图、遮挡记忆、严格取出更新、自然问答")
    print("📌 TEMP_LOST / STALE_TRACK 仅作为内部防抖与轨迹清理，不打印、不进入大模型")
    print("📌 MOVE_BOX 已删除")
    print("📌 输出模式：保存 MP4，不弹窗")

    try:
        model = YOLO(MODEL_PATH)
        model.to(DEVICE)

        print(f"🔥 YOLO 模型已移动到设备: {DEVICE}")
        print(f"📚 模型类别名: {model.names}")

    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print(f"❌ 视频打开失败，请检查 {VIDEO_PATH}")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if source_fps is None or source_fps <= 0:
        source_fps = 25

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        OUTPUT_PATH,
        fourcc,
        source_fps,
        (frame_width, frame_height)
    )

    if not out.isOpened():
        print(f"❌ 输出视频创建失败: {OUTPUT_PATH}")
        cap.release()
        return

    print(f"💾 输出视频: {OUTPUT_PATH}")
    print(f"📹 原视频尺寸: {frame_width}x{frame_height}, FPS: {source_fps:.2f}")

    object_memory = {}
    track_to_obj = {}
    next_obj_index = 1

    pending_tracks = {}
    track_origin_loc = {}

    current_boxes = {}
    seen_box_classes = set()
    dwell_tracker = {}
    item_history = {}
    event_log = []

    logged_state_events = set()

    start_frame = None
    end_frame = None
    event_frames = []

    worker_thread = threading.Thread(
        target=api_worker,
        args=(object_memory,),
        daemon=True
    )
    worker_thread.start()

    frame_count = 0
    start_time = time.time()
    prev_time = time.time()
    first_inference_checked = False

    def new_object_id():
        nonlocal next_obj_index
        obj_id = f"obj_{next_obj_index:03d}"
        next_obj_index += 1
        return obj_id

    def append_history(obj_id, text):
        if obj_id not in object_memory:
            return

        if "history" not in object_memory[obj_id]:
            object_memory[obj_id]["history"] = []

        object_memory[obj_id]["history"].append(text)

    def add_event(event_type, obj_id, from_loc, to_loc, desc, frame=None, box=None, unique_key=None, event_img=None):
        if event_type not in CORE_EVENT_TYPES:
            return

        if unique_key is not None:
            if unique_key in logged_state_events:
                return
            logged_state_events.add(unique_key)

        info = object_memory.get(obj_id, {})

        event = {
            "time": time.strftime("%H:%M:%S"),
            "frame": frame_count,
            "event_type": event_type,
            "object_id": obj_id,
            "base_class": info.get("base_class", "unknown"),
            "real_name": info.get("real_name", info.get("base_class", "unknown")),
            "from_loc": from_loc,
            "to_loc": to_loc,
            "desc": desc,
        }

        event_log.append(event)

        print(f"\n📌 [核心事件] {event_type}: {desc}")

        if (
            event_type in EVENT_FRAME_TYPES_FOR_VLM
            and len(event_frames) < MAX_STORYBOARD_EVENT_FRAMES
        ):
            # 这里保存的是“关键动作局部关系图”：物品 + 盒子 + 少量背景。
            # 如果没有提供局部关系图，才退回到带标注的整帧图。
            if event_img is not None:
                marked = event_img
            elif frame is not None:
                marked = annotate_event_frame(frame, f"{event_type}: {obj_id}", box)
            else:
                marked = None

            if marked is not None:
                event_frames.append({
                    "event_type": event_type,
                    "object_id": obj_id,
                    "desc": desc,
                    "img": marked
                })

    def update_pending_track(track_id, base_class, current_loc):
        track_id = int(track_id)

        if track_id not in pending_tracks:
            pending_tracks[track_id] = {
                "base_class": base_class,
                "seen_frames": 1,
                "first_loc": current_loc,
                "last_loc": current_loc,
                "last_seen_frame": frame_count,
            }

            track_origin_loc[track_id] = current_loc
            return False

        p = pending_tracks[track_id]

        if p["base_class"] != base_class:
            pending_tracks[track_id] = {
                "base_class": base_class,
                "seen_frames": 1,
                "first_loc": current_loc,
                "last_loc": current_loc,
                "last_seen_frame": frame_count,
            }

            track_origin_loc[track_id] = current_loc
            return False

        p["seen_frames"] += 1
        p["last_loc"] = current_loc
        p["last_seen_frame"] = frame_count

        return p["seen_frames"] >= TRACK_CONFIRM_FRAMES

    def get_compatible_class_box_count(base_class, box_loc):
        """
        统计某个盒子里与 base_class 相同或容易混淆的遮挡/盒内对象数量。
        如果候选不唯一，就不冒险重关联。
        """
        count = 0

        for _, info in object_memory.items():
            memory_class = info.get("base_class")

            if not classes_compatible(base_class, memory_class):
                continue

            if info.get("location") != box_loc:
                continue

            if info.get("state") in {"IN_BOX_OCCLUDED", "IN_BOX_VISIBLE"}:
                count += 1

        return count

    def find_reappear_or_takeout_candidate(base_class, current_loc, item_box, current_boxes):
        """
        V3.9 Core History Memory 的关键函数：只做“盒内重新出现”的重关联。

        重要改动：
        1. 不再允许“盒子附近突然出现同类物体”直接绑定旧对象并触发 TAKE_OUT。
        2. 取出必须走两阶段：
           IN_BOX_OCCLUDED/IN_BOX_VISIBLE -> REAPPEAR in same box -> TAKE_OUT to desk。
        3. snack/card 这类短时误分类可以兼容重关联，但不会改写旧对象类别。
        4. 同盒同兼容类别候选必须唯一，否则不冒险关联。
        """

        candidates = []

        for obj_id, info in object_memory.items():
            memory_class = info.get("base_class")

            if not classes_compatible(base_class, memory_class):
                continue

            state = info.get("state")
            old_loc = info.get("location")

            if state not in {"IN_BOX_OCCLUDED", "IN_BOX_VISIBLE"}:
                continue

            if old_loc == "桌面":
                continue

            # 严格模式：只有重新出现在原盒子内部，才允许继承旧记忆。
            # 不再支持“出现在盒子附近的桌面区域就直接认为被取出”。
            if current_loc != old_loc:
                continue

            compatible_count = get_compatible_class_box_count(base_class, old_loc)
            if compatible_count > 1:
                continue

            same_class = (base_class == memory_class)
            score = 100 if same_class else 75
            candidates.append((score, obj_id))

        if not candidates:
            return None

        candidates.sort(reverse=True)
        return candidates[0][1]

    def create_new_object(track_id, base_class, current_loc, item_box=None):
        obj_id = new_object_id()

        if current_loc == "桌面":
            state = "ON_DESK_VISIBLE"
        else:
            state = "IN_BOX_VISIBLE"

        object_memory[obj_id] = {
            "base_class": base_class,
            "real_name": base_class,
            "location": current_loc,
            "state": state,
            "visible": True,
            "last_seen_frame": frame_count,
            "last_track_id": int(track_id),
            "history": [f"INIT:{current_loc}"],
            # 严格取出开关：只有 REAPPEAR 后才允许 TAKE_OUT。
            "takeout_ready": False,
            "last_container_box": None,
        }

        if current_loc != "桌面" and current_loc in current_boxes:
            object_memory[obj_id]["last_container_box"] = current_boxes[current_loc]["box"].tolist()

        track_to_obj[int(track_id)] = obj_id
        return obj_id

    def get_or_assign_object(track_id, base_class, current_loc, item_box):
        """
        获取或分配逻辑：
        1. 已有 track_id：直接使用旧 obj，并锁定旧类别。
        2. 新 track：优先尝试与盒内遮挡对象重关联。
        3. 新 track 第一次就出现在盒子里，且不能重关联：忽略，不创建正式对象。
           这样可以避免 snack 被某几帧误识别为 card 后凭空生成 INIT:box_red 的假对象。
        4. 如果这个 track 的起点是桌面，后来进入盒子，则先以桌面对象创建，后续由 dwell 触发 PUT_IN。
        """
        track_id = int(track_id)

        if track_id in track_to_obj:
            obj_id = track_to_obj[track_id]
            if obj_id in object_memory:
                return obj_id, False

        candidate = find_reappear_or_takeout_candidate(
            base_class=base_class,
            current_loc=current_loc,
            item_box=item_box,
            current_boxes=current_boxes
        )

        if candidate is not None:
            track_to_obj[track_id] = candidate
            object_memory[candidate]["last_track_id"] = track_id
            return candidate, True

        origin_loc = track_origin_loc.get(track_id, current_loc)

        if current_loc != "桌面":
            if origin_loc != "桌面":
                # 关键：禁止物体凭空初始化在盒子中。
                return None, False

            # 它确实是从桌面 track 过来的，先建成桌面对象，后续连续帧确认 PUT_IN。
            obj_id = create_new_object(track_id, base_class, "桌面", item_box=item_box)
            return obj_id, False

        obj_id = create_new_object(track_id, base_class, current_loc, item_box=item_box)
        return obj_id, False

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        if start_frame is None:
            start_frame = frame.copy()
            print("📸 [开头截图] 已捕获初始桌面全局图。")

        use_half = True if DEVICE.startswith("cuda") else False

        results = model.track(
            frame,
            persist=True,
            verbose=False,
            device=DEVICE,
            imgsz=INFER_IMGSZ,
            half=use_half,
            conf=CONF_THRES,
            iou=IOU_THRES,
            max_det=MAX_DET
        )

        result = results[0]

        if not first_inference_checked:
            first_inference_checked = True
            print("\n" + "=" * 50)
            print("🔍 [第一次推理后检查]")
            print("🔥 model.device:", model.device)

            try:
                print("🔥 模型参数所在设备:", next(model.model.parameters()).device)
            except Exception as e:
                print("⚠️ 无法读取模型参数设备:", e)

            try:
                print("🔥 Ultralytics speed:", result.speed)
            except Exception as e:
                print("⚠️ 无法读取 speed:", e)

            print("=" * 50 + "\n")

        seen_obj_ids_this_frame = set()
        detections = []

        if result.boxes is not None and len(result.boxes) > 0:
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

        # ======================================
        # 1. 提取盒子
        # ======================================
        current_boxes.clear()

        for det in detections:
            base_name = det["name"]

            if base_name not in BOX_CLASSES:
                continue

            box = det["box"]
            area = box_area(box)

            if base_name not in current_boxes or area > current_boxes[base_name]["area"]:
                current_boxes[base_name] = {
                    "box": box,
                    "inner_box": make_inner_box(box),
                    "area": area,
                }

        seen_box_classes.update(current_boxes.keys())

        # ======================================
        # 2. 处理物品
        # ======================================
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

            for b_name, b_info in current_boxes.items():
                ratio = inside_ratio_by_box(item_box, b_info["inner_box"])

                if ratio > best_inside_ratio:
                    best_inside_ratio = ratio
                    best_box_name = b_name

            if best_box_name is not None and best_inside_ratio >= threshold:
                current_loc = best_box_name

            if track_id not in track_to_obj:
                confirmed = update_pending_track(track_id, base_name, current_loc)

                if not confirmed:
                    continue

            obj_id, is_reassociated = get_or_assign_object(
                track_id,
                base_name,
                current_loc,
                item_box
            )

            # 新 track 如果第一次出现在盒子里且无法和已有遮挡对象重关联，直接忽略。
            if obj_id is None:
                continue

            info = object_memory[obj_id]

            # 类别锁定：正式对象一旦建立，后续短时误分类不改写 base_class。
            # 例如 snack 某几帧被识别成 card，仍按原 snack 对象处理。
            locked_base_name = info.get("base_class", base_name)
            if base_name != locked_base_name:
                base_name = locked_base_name

            old_state = info.get("state")
            old_loc = info.get("location")

            if current_loc != "桌面" and current_loc in current_boxes:
                info["last_container_box"] = current_boxes[current_loc]["box"].tolist()

            if is_reassociated:
                if old_state == "IN_BOX_OCCLUDED" and current_loc == old_loc:
                    info["visible"] = True
                    info["state"] = "IN_BOX_VISIBLE"
                    info["last_seen_frame"] = frame_count
                    # 严格取出：只有重新在原盒内出现过，后续才允许 TAKE_OUT。
                    info["takeout_ready"] = True

                    append_history(obj_id, f"REAPPEAR:{current_loc}")

                    add_event(
                        "REAPPEAR",
                        obj_id,
                        old_loc,
                        current_loc,
                        f"{obj_id}【{info.get('real_name', base_name)}】在 {current_loc} 中重新可见，继承原有记忆。",
                        frame,
                        item_box,
                        unique_key=("REAPPEAR", obj_id, current_loc, frame_count // 30)
                    )

            # 保险逻辑：有时 Ultralytics tracker 在遮挡前后会沿用同一个 track_id，
            # 这时不会进入“新 track 重关联”分支，但只要 IN_BOX_OCCLUDED 的物品
            # 重新在原盒子内部被检测到，也应该触发 REAPPEAR，并打开 TAKE_OUT 许可。
            if (
                not is_reassociated
                and old_state == "IN_BOX_OCCLUDED"
                and current_loc == old_loc
                and old_loc != "桌面"
            ):
                info["visible"] = True
                info["state"] = "IN_BOX_VISIBLE"
                info["last_seen_frame"] = frame_count
                info["takeout_ready"] = True

                append_history(obj_id, f"REAPPEAR:{current_loc}")

                add_event(
                    "REAPPEAR",
                    obj_id,
                    old_loc,
                    current_loc,
                    f"{obj_id}【{info.get('real_name', base_name)}】在 {current_loc} 中重新可见。",
                    frame,
                    item_box,
                    unique_key=("REAPPEAR", obj_id, current_loc, frame_count // 30)
                )

            seen_obj_ids_this_frame.add(obj_id)

            info["visible"] = True
            info["last_seen_frame"] = frame_count
            info["last_track_id"] = int(track_id)

            cx, cy = box_center(item_box)

            if obj_id not in item_history:
                item_history[obj_id] = []

            item_history[obj_id].append((cx, cy))

            if len(item_history[obj_id]) > HISTORY_LEN:
                item_history[obj_id].pop(0)

            known_loc = info.get("location", "桌面")

            # ======================================
            # 位置发生变化：只处理 桌面 -> 盒子，盒子 -> 桌面
            # MOVE_BOX 完全删除
            # ======================================
            if current_loc != known_loc:

                # 盒子 -> 盒子：不作为核心功能，直接忽略，不生成事件
                if known_loc != "桌面" and current_loc != "桌面":
                    continue

                # --------------------------------------
                # 严格 TAKE_OUT 前置过滤
                # --------------------------------------
                # 如果物品从盒子变成桌面，不能只因为当前帧 current_loc="桌面" 就开始计数。
                # 必须满足：
                # 1. 该物体此前已经 REAPPEAR 过；
                # 2. 原盒子当前仍被检测到；
                # 3. 当前物品框与原盒子内部 ROI 的重叠很低。
                # 这样可以避免“盒口边缘/盒盖附近误检”把盒内物品误判为 TAKE_OUT。
                takeout_ratio_to_old_box = None
                if known_loc != "桌面" and current_loc == "桌面":
                    if not info.get("takeout_ready", False):
                        dwell_tracker.pop(obj_id, None)
                        continue

                    if known_loc not in current_boxes:
                        dwell_tracker.pop(obj_id, None)
                        continue

                    takeout_ratio_to_old_box = inside_ratio_by_box(
                        item_box,
                        current_boxes[known_loc]["inner_box"]
                    )

                    if takeout_ratio_to_old_box > TAKEOUT_MAX_INSIDE_RATIO:
                        dwell_tracker.pop(obj_id, None)
                        continue

                # --------------------------------------
                # 根据当前运动类型准备局部关系图
                # --------------------------------------
                relation_container_box = None
                if known_loc == "桌面" and current_loc != "桌面":
                    if current_loc in current_boxes:
                        relation_container_box = current_boxes[current_loc]["box"]
                elif known_loc != "桌面" and current_loc == "桌面":
                    if known_loc in current_boxes:
                        relation_container_box = current_boxes[known_loc]["box"]

                relation_img = get_relation_crop_from_boxes(
                    frame,
                    item_box,
                    relation_container_box
                )

                if obj_id not in dwell_tracker or dwell_tracker[obj_id]["target_loc"] != current_loc:
                    crop_img = get_crop_from_box(frame, item_box)
                    sharpness = calculate_sharpness(crop_img)

                    dwell_tracker[obj_id] = {
                        "target_loc": current_loc,
                        "frames": 1,
                        "best_crop": crop_img,
                        "best_sharpness": sharpness,
                        "best_box": item_box.copy(),
                        "best_inside_ratio": best_inside_ratio,
                        "best_relation_img": relation_img,
                        # TAKE_OUT 专用：记录连续确认阶段中，与原盒内部 ROI 的最大重叠。
                        # 只要这段过程中有明显压回盒内，就不允许取出确认。
                        "takeout_ratio_max": takeout_ratio_to_old_box,
                    }

                else:
                    dwell_tracker[obj_id]["frames"] += 1

                    crop_img = get_crop_from_box(frame, item_box)
                    sharpness = calculate_sharpness(crop_img)

                    if takeout_ratio_to_old_box is not None:
                        prev_max = dwell_tracker[obj_id].get("takeout_ratio_max")
                        if prev_max is None:
                            dwell_tracker[obj_id]["takeout_ratio_max"] = takeout_ratio_to_old_box
                        else:
                            dwell_tracker[obj_id]["takeout_ratio_max"] = max(prev_max, takeout_ratio_to_old_box)

                    if sharpness > dwell_tracker[obj_id].get("best_sharpness", 0):
                        dwell_tracker[obj_id]["best_crop"] = crop_img
                        dwell_tracker[obj_id]["best_sharpness"] = sharpness
                        dwell_tracker[obj_id]["best_box"] = item_box.copy()
                        dwell_tracker[obj_id]["best_inside_ratio"] = best_inside_ratio
                        dwell_tracker[obj_id]["best_relation_img"] = relation_img

                if dwell_tracker[obj_id]["frames"] >= DWELL_THRESHOLD:
                    from_loc = known_loc
                    to_loc = current_loc

                    if from_loc == "桌面" and to_loc != "桌面":
                        info["location"] = to_loc
                        info["visible"] = True
                        info["state"] = "IN_BOX_VISIBLE"
                        # 放入后默认不允许直接 TAKE_OUT；必须先经历 OCCLUDED -> REAPPEAR。
                        info["takeout_ready"] = False

                        if to_loc in current_boxes:
                            info["last_container_box"] = current_boxes[to_loc]["box"].tolist()

                        append_history(obj_id, f"PUT_IN:{to_loc}")

                        desc = (
                            f"{obj_id}【{info.get('real_name', base_name)}】"
                            f"被放入 {to_loc}，inside_ratio={dwell_tracker[obj_id]['best_inside_ratio']:.2f}。"
                        )

                        add_event(
                            "PUT_IN",
                            obj_id,
                            from_loc,
                            to_loc,
                            desc,
                            frame,
                            dwell_tracker[obj_id].get("best_box"),
                            event_img=dwell_tracker[obj_id].get("best_relation_img")
                        )

                        # 放入时同时产生两类图：
                        # 1. 物品小裁图：发给 VLM 识别具体名称，如 snack -> 薯片。
                        # 2. 局部关系图：已随 PUT_IN 事件保存，后续用于 VLM 动作补充。
                        if info.get("real_name") == base_name:
                            best_crop = dwell_tracker[obj_id].get("best_crop")
                            if best_crop is not None:
                                api_queue.put((obj_id, best_crop, base_name))

                    elif from_loc != "桌面" and to_loc == "桌面":
                        # V3.7 严格取出：必须先 REAPPEAR，再连续稳定离开原盒内部。
                        takeout_ratio_max = dwell_tracker[obj_id].get("takeout_ratio_max")
                        if takeout_ratio_max is None or takeout_ratio_max > TAKEOUT_MAX_INSIDE_RATIO:
                            dwell_tracker.pop(obj_id, None)
                            continue

                        info["location"] = to_loc
                        info["visible"] = True
                        info["state"] = "ON_DESK_VISIBLE"
                        info["takeout_ready"] = False

                        append_history(obj_id, f"TAKE_OUT:{from_loc}->桌面")

                        desc = (
                            f"{obj_id}【{info.get('real_name', base_name)}】"
                            f"从 {from_loc} 被取出，当前位置更新为桌面。"
                        )

                        add_event(
                            "TAKE_OUT",
                            obj_id,
                            from_loc,
                            to_loc,
                            desc,
                            frame,
                            dwell_tracker[obj_id].get("best_box"),
                            event_img=dwell_tracker[obj_id].get("best_relation_img")
                        )

                    dwell_tracker.pop(obj_id, None)

            else:
                dwell_tracker.pop(obj_id, None)

                if current_loc == "桌面":
                    if info.get("state") not in {"ON_DESK_VISIBLE"}:
                        info["state"] = "ON_DESK_VISIBLE"
                    info["visible"] = True
                else:
                    if info.get("state") not in {"IN_BOX_VISIBLE"}:
                        info["state"] = "IN_BOX_VISIBLE"
                    info["visible"] = True

        # ======================================
        # 3. 遮挡 / 内部防抖状态管理
        # ======================================
        for obj_id, info in list(object_memory.items()):
            if obj_id in seen_obj_ids_this_frame:
                continue

            last_seen = info.get("last_seen_frame", frame_count)
            missing_frames = frame_count - last_seen
            loc = info.get("location", "桌面")
            state = info.get("state")

            # 盒内物品消失：这是核心能力，输出 OCCLUDED
            if loc != "桌面":
                if missing_frames >= OCCLUDED_AFTER_FRAMES and state != "IN_BOX_OCCLUDED":
                    info["visible"] = False
                    info["state"] = "IN_BOX_OCCLUDED"
                    info["takeout_ready"] = False

                    append_history(obj_id, f"OCCLUDED:{loc}")

                    add_event(
                        "OCCLUDED",
                        obj_id,
                        loc,
                        loc,
                        f"{obj_id}【{info.get('real_name', info.get('base_class'))}】此前在 {loc}，当前不可见，推断为被盒盖或遮挡物遮住，位置记忆保留。",
                        frame,
                        None,
                        unique_key=("OCCLUDED", obj_id)
                    )

            # 桌面物品短暂消失：只做内部防抖，不打印，不进大模型
            else:
                if missing_frames >= TEMP_LOST_AFTER_FRAMES and state not in {"TEMP_LOST", "STALE_TRACK"}:
                    info["visible"] = False
                    info["state"] = "TEMP_LOST"

                if missing_frames >= STALE_TRACK_AFTER_FRAMES and state != "STALE_TRACK":
                    info["visible"] = False
                    info["state"] = "STALE_TRACK"

        # ======================================
        # 4. 画面渲染：只画方框 + 类别名
        # ======================================
        for det in detections:
            base_name = det["name"]
            box = det["box"]

            if base_name in BOX_CLASSES:
                draw_detection_box(frame, box, base_name, BOX_COLOR, 2)

            elif base_name in ITEM_CLASSES:
                draw_detection_box(frame, box, base_name, ITEM_COLOR, 2)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        cv2.putText(
            frame,
            f"Proc FPS: {fps:.1f}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            FPS_COLOR,
            3
        )

        out.write(frame)
        end_frame = frame.copy()

        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            avg_fps = frame_count / elapsed if elapsed > 0 else 0
            print(
                f"📌 已处理 {frame_count} 帧，"
                f"当前处理FPS: {fps:.1f}，平均处理FPS: {avg_fps:.1f}"
            )

    cap.release()
    out.release()

    total_time = time.time() - start_time
    avg_fps = frame_count / total_time if total_time > 0 else 0

    print("\n" + "=" * 50)
    print(f"✅ 视频处理完成，结果已保存为: {OUTPUT_PATH}")
    print(f"📊 总帧数: {frame_count}")
    print(f"📊 平均处理 FPS: {avg_fps:.2f}")
    print("=" * 50)

    # ======================================
    # 5. 等待 VLM 物品名识别完成
    # ======================================
    print("\n⏳ 正在等待后台 VLM 物品识别任务完成...")
    api_queue.join()
    api_queue.put(None)

    refresh_event_real_names(event_log, object_memory)

    # ======================================
    # 6. 故事板全局分析
    # ======================================
    desk_visible_text = sanitize_text(build_desk_visible_text(object_memory))
    state_text = sanitize_text(build_state_text(object_memory))
    box_content_text = sanitize_text(build_box_content_text(object_memory, event_log, seen_box_classes))
    box_history_text = sanitize_text(build_box_history_text(event_log, object_memory))
    core_event_text = sanitize_text(build_event_text(event_log))

    print("\n📦 【上传任务汇总】")
    print(f"   - 开头全局图: {1 if start_frame is not None else 0} 张")
    print(f"   - 关键动作局部图: {len(event_frames)} 张（只含 PUT_IN / TAKE_OUT，不含 OCCLUDED / REAPPEAR）")
    print(f"   - 结尾全局图: {1 if end_frame is not None else 0} 张")

    print("\n🧠 正在调用 VLM 分析开头/结尾全局图...")
    storyboard_summary = analyze_video_storyboard(
        start_frame=start_frame,
        event_frames=[],
        end_frame=end_frame,
        state_text=state_text,
        event_text=core_event_text
    )

    storyboard_summary = sanitize_text(storyboard_summary)
    if not storyboard_summary:
        storyboard_summary_for_llm = "本次开头/结尾全局图摘要未成功返回。"
    else:
        storyboard_summary_for_llm = storyboard_summary

    print("\n📝 [开头/结尾全局图摘要]")
    print(storyboard_summary_for_llm)

    if event_frames:
        print("\n🧠 正在调用 VLM 分析 PUT_IN / TAKE_OUT 关键动作局部图...")
        action_summary = analyze_action_keyframes(
            event_frames=event_frames,
            event_text=core_event_text
        )
        action_summary = sanitize_text(action_summary)
    else:
        action_summary = "本次没有需要上传给 VLM 的 PUT_IN / TAKE_OUT 关键动作局部图。"

    if not action_summary:
        action_summary_for_llm = "本次关键动作局部图摘要未成功返回。"
    else:
        action_summary_for_llm = action_summary

    print("\n📝 [VLM 关键动作局部图补充]")
    print(action_summary_for_llm)

    # ======================================
    # 7. 保存 JSON
    # ======================================
    save_json_files(object_memory, event_log)

    # ======================================
    # 8. 生成最终传给 DeepSeek 的记忆文本
    # ======================================
    final_memory_text = f"""
【当前桌面可见物品】
{desk_visible_text}

【当前盒内物品】
{box_content_text}

【当前物品位置事实】
{state_text}

【盒子历史放入记录】
{box_history_text}

【核心事件】
{core_event_text}

【开头/结尾全局图摘要】
{storyboard_summary_for_llm}

【VLM关键动作局部图补充】
{action_summary_for_llm}

【规则】
- 回答桌面上有什么时，优先读取【当前桌面可见物品】。
- 回答盒子“现在/目前/最后/当前有什么”时，优先读取【当前盒内物品】，只回答最终状态，不主动展开历史。
- 回答“放入过什么/之前有什么/刚才发生了什么/历史/取出过什么”时，读取【盒子历史放入记录】和【核心事件】，要说明曾经放入以及是否已经取出。
- 回答某物品在哪里时，读取【当前物品位置事实】；如果历史中有 TAKE_OUT，以取出后的最终位置为准。
- 询问桌面整体布局、盒子数量、相对位置时，才参考【开头/结尾全局图摘要】。
- 【VLM关键动作局部图补充】只用于补充动作画面描述，不能覆盖【当前物品位置事实】、【当前盒内物品】和【核心事件】。
- 如果开头/结尾全局图摘要未成功返回，不要说“没有盒子”，只能说“不确定”。
- 禁止输出 obj_id、英文类别名和内部状态名。
- 回答尽量自然，不要像查 JSON，不要寒暄，不要写分析过程。
"""

    final_memory_text = sanitize_text(final_memory_text)

    print("\n" + "=" * 50)
    print("📚 [最终注入 DeepSeek 的桌面记忆]")
    print(final_memory_text)
    print("=" * 50)

    print("\n🤖 进入智能桌面问答模式。输入 q / exit / 退出 结束。")

    while True:
        query = sanitize_text(input("\n🧑‍💻 你：").strip())

        if query.lower() in ["q", "exit", "退出"]:
            print("👋 已退出智能桌面问答模式。")
            break

        if not query:
            continue

        print("🧠 正在思考...")

        response = chat_with_deepseek(
            current_memory_text=sanitize_text(final_memory_text),
            user_query=sanitize_text(query)
        )

        print(f"\n🤖 {response}")


if __name__ == "__main__":
    main()
