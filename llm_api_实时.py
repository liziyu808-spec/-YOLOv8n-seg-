import os
import cv2
import base64
import dashscope
from dashscope import MultiModalConversation
from dotenv import load_dotenv


# ==========================================
# 1. 环境配置
# ==========================================
load_dotenv(".env")

api_key = os.getenv("DASHSCOPE_API_KEY")
if not api_key:
    print("⚠️ 警告: 未在 .env 中找到 DASHSCOPE_API_KEY，通义千问可能无法调用。")

dashscope.api_key = api_key


# ==========================================
# 2. 图像编码工具
# ==========================================
def resize_frame_for_upload(frame, max_width=960):
    if frame is None:
        return None

    h, w = frame.shape[:2]

    if w <= max_width:
        return frame

    scale = max_width / w
    new_w = int(w * scale)
    new_h = int(h * scale)

    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def frame_to_data_url(frame, quality=80):
    if frame is None:
        return None

    frame = resize_frame_for_upload(frame)

    success, buffer = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )

    if not success:
        return None

    img_b64 = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{img_b64}"


# ==========================================
# 3. 单物品细粒度识别
# ==========================================
def get_vlm_identity(img_array, base_label):
    """
    用 VLM 识别 YOLO 截图里的具体物品名称。
    YOLO 负责粗类别，如 book / drink / snack。
    VLM 负责具体名称，如 高等数学 / 百事可乐 / 威化饼干。
    """
    img_url = frame_to_data_url(img_array, quality=85)

    if not img_url:
        return base_label

    prompt = f"""
这是一张从视频中截取的【{base_label}】特写图。
请只输出物品的具体名称。

要求：
1. 不要解释。
2. 不要加标点。
3. 不超过 8 个字。
4. 如果无法识别具体名称，就输出：{base_label}

例如：高等数学、材料力学、百事可乐、威化饼干、耳机、笔。
"""

    try:
        res = MultiModalConversation.call(
            model="qwen-vl-plus",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"image": img_url},
                        {"text": prompt}
                    ]
                }
            ]
        )

        result_text = res.output.choices[0].message.content[0]["text"].strip()

        if not result_text:
            return base_label

        return result_text

    except Exception as e:
        print(f"\n❌ VLM 具体物品识别异常: {e}")
        return base_label


# ==========================================
# 4. 故事板全局分析
# ==========================================
def analyze_video_storyboard(
    start_frame,
    event_frames,
    end_frame,
    state_text="",
    event_text=""
):
    """
    上传：
    - 开头全局图
    - 核心事件关键帧
    - 结尾全局图

    目标：
    让 VLM 补充桌面整体布局、可见物品、相对位置。
    注意：
    VLM 不负责覆盖程序状态机结果。
    """

    content = []

    prompt = f"""
你是一个视觉桌面状态分析助手。
你将看到一个桌面收纳过程的故事板图片序列，包括：
1. 开头全局图
2. 若干核心动作事件关键帧
3. 结尾全局图

下面是程序结构化主记忆：
{state_text}

下面是程序记录到的核心历史事件：
{event_text}

请注意：
1. 你主要负责补充桌面全局布局、可见物品、物体之间相对位置、盒子之间位置关系。
2. 物品是否被放入盒子，必须以 PUT_IN 事件为主要依据。
3. 物品是否被盒盖遮挡但仍在盒中，必须以 OCCLUDED 事件和 IN_BOX_OCCLUDED 状态为主要依据。
4. 物品是否被取出，必须以 TAKE_OUT 事件为主要依据。
5. 如果某物品有 TAKE_OUT 事件，应认为它已经从盒子中取出，当前位置以程序主记忆为准。
6. 你不能擅自改写程序中的 obj_id。比如核心事件里是 obj_017 被放入 box_blue，你不能写成 obj_023 被放入 box_blue。
7. 如果桌面上还有一个同类别物品可见，例如桌面上还有一支 pen，可见的 pen 不能自动等同于盒中那支 pen。
8. 如果程序主记忆与图片观察冲突，请写入“不确定项”，不要直接覆盖程序主记忆。
9. 你不能根据未列出的历史轨迹推断物品丢失。
10. 对不确定的信息必须写“不确定”，不要编造。

输出格式请严格按照：

【全局桌面布局】
...

【当前可靠物品位置】
- 物品：
  类别：
  当前状态：
  位置：
  是否可见：
  依据：

【核心动作理解】
...

【物体间相对位置关系】
...

【不确定项】
...
"""

    content.append({"text": prompt})

    if start_frame is not None:
        start_url = frame_to_data_url(start_frame, quality=80)
        if start_url:
            content.append({"text": "图片1：视频开头全局桌面状态。"})
            content.append({"image": start_url})

    for idx, event in enumerate(event_frames, start=1):
        img = event.get("img")
        desc = event.get("desc", "")

        img_url = frame_to_data_url(img, quality=80)

        if img_url:
            content.append({"text": f"事件关键帧{idx}：{desc}"})
            content.append({"image": img_url})

    if end_frame is not None:
        end_url = frame_to_data_url(end_frame, quality=80)
        if end_url:
            content.append({"text": "最后一张图片：视频结尾全局桌面状态。"})
            content.append({"image": end_url})

    try:
        res = MultiModalConversation.call(
            model="qwen-vl-plus",
            messages=[
                {
                    "role": "user",
                    "content": content
                }
            ]
        )

        result_text = res.output.choices[0].message.content[0]["text"].strip()

        if not result_text:
            return "VLM 没有返回有效的全局桌面总结。"

        return result_text

    except Exception as e:
        print(f"\n❌ VLM 故事板全局分析异常: {e}")
        return f"VLM 故事板分析失败。错误信息：{e}"
