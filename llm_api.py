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
def resize_frame_for_upload(frame, max_width=640):
    if frame is None:
        return None

    h, w = frame.shape[:2]

    if w <= max_width:
        return frame

    scale = max_width / w
    new_w = int(w * scale)
    new_h = int(h * scale)

    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def frame_to_data_url(frame, quality=65):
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
    只在 PUT_IN 关键截图上调用，避免逐帧上传。

    V3.10 修改：
    - 提示 VLM 尽量识别颜色、品牌、包装文字、书名等细节。
    - 例如 pen -> 红色笔 / 黑色笔；snack -> 乐事薯片 / 薯片。
    """
    img_url = frame_to_data_url(img_array, quality=78)

    if not img_url:
        return base_label

    prompt = f"""
这是一张从桌面视频中截取的【{base_label}】物品特写图。
请尽量识别该物品的具体名称，并优先补充可见的颜色、品牌、包装文字、书名或物品类型。

识别规则：
1. 如果是 pen，请优先输出颜色 + 笔，例如：红色笔、黑色笔、黄色笔。
2. 如果是 snack，请优先识别品牌、包装文字或具体零食名称，例如：乐事薯片、上好佳、薯片、饼干。
3. 如果是 drink，请优先识别品牌或饮料类型，例如：百事可乐、矿泉水、咖啡、奶茶。
4. 如果是 book，请优先识别封面文字或书名；看不清就输出：书。
5. 如果是 card，请优先识别卡片颜色、图案或类型；看不清就输出：卡片。
6. 如果是 earphones，请优先识别颜色或类型，例如：黑色耳机、白色耳机、有线耳机。

输出要求：
- 只输出一个简短名称。
- 不要解释。
- 不要加标点。
- 不要输出“可能是”“看起来像”。
- 尽量控制在 12 个字以内。
- 如果完全识别不出，就输出：{base_label}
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

        # 简单清理，避免 VLM 输出多余标点或解释
        for ch in ["。", ".", "，", ",", "：", ":", "；", ";", "\n", "\r"]:
            result_text = result_text.replace(ch, "")

        result_text = result_text.strip()

        if not result_text:
            return base_label

        return result_text[:12]

    except Exception as e:
        print(f"\n❌ VLM 具体物品识别异常: {e}")
        return base_label


# ==========================================
# 4. 开头/结尾全局图分析
# ==========================================
def analyze_video_storyboard(
    start_frame,
    event_frames,
    end_frame,
    state_text="",
    event_text=""
):
    """
    V3.6 Core Natural：
    全局布局只看开头图和结尾图，不再把事件关键帧混进去。

    原因：
    1. 事件帧主要服务于 PUT_IN/TAKE_OUT 证据，容易让 VLM 把过程帧当成最终布局。
    2. 用户问桌面整体、盒子数量、相对位置时，开头/结尾全局图更直接。
    3. 只上传 2 张全局图，速度更快，失败率更低。

    V3.10 修改：
    - 增加对颜色、品牌、包装文字、书名等可见细节的提示。
    """

    content = []

    prompt = f"""
你是桌面全局视觉摘要助手。你只需要根据【开头全局图】和【结尾全局图】做简短摘要。

重点观察：
1. 桌面上大致有哪些盒子和可见物品。
2. 盒子的大致数量、颜色和左右位置关系。
3. 结尾图中桌面可见物品的大致布局。
4. 如果能看清物品颜色、品牌、包装文字、书名或明显外观特征，也请简短写出。
   例如：红色笔、黑色耳机、乐事薯片、百事可乐、蓝色卡片。
5. 如果看不清，不要猜，不要强行编造品牌或颜色。

注意：
1. 这只是视觉补充，不能覆盖程序主记忆。
2. 不要编造看不清的物品。
3. 不要输出 obj_id。
4. 不要解释过程。
5. 不要输出英文类别名，尽量使用自然中文。

程序主记忆仅供你避免明显冲突：
{state_text}

核心事件仅供参考：
{event_text}

请用下面格式输出，尽量简短：
【全局布局】
一句话说明桌面、盒子数量/颜色/位置、主要可见物品。

【结尾可见物品】
用自然中文列出结尾图中可见的主要物品；能看清颜色、品牌、包装文字或书名时可简短补充；看不清就少写。

【不确定】
没有就写无。
"""

    content.append({"text": prompt})

    if start_frame is not None:
        start_url = frame_to_data_url(start_frame, quality=65)
        if start_url:
            content.append({"text": "开头全局图"})
            content.append({"image": start_url})

    if end_frame is not None:
        end_url = frame_to_data_url(end_frame, quality=65)
        if end_url:
            content.append({"text": "结尾全局图"})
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
            return ""

        return result_text

    except Exception as e:
        print(f"\n❌ VLM 开头/结尾全局图分析异常: {e}")
        return ""


# ==========================================
# 5. 关键动作局部关系图分析
# ==========================================
def analyze_action_keyframes(event_frames, event_text=""):
    """
    V3.7 Core Multimodal：
    只分析 PUT_IN / TAKE_OUT 的局部关系图。

    输入图不是整张全局图，也不是纯物品特写，
    而是“物品 + 相关盒子 + 少量桌面背景”的局部关系截图。
    用于体现 VLM 对关键动作画面的补充理解。

    V3.10 修改：
    - 让 VLM 在动作图中尽量补充物品颜色、品牌、包装文字等细节。
    """
    if not event_frames:
        return ""

    content = []

    prompt = f"""
你是桌面关键动作视觉补充助手。
你将看到若干张局部关系图，每张图都包含：一个物品、相关盒子、少量桌面背景。
这些图只对应 PUT_IN 或 TAKE_OUT，不包含 OCCLUDED 和 REAPPEAR。

程序核心事件如下，仅供你对齐事件，不要改写事件结论：
{event_text}

你的任务：
1. 简短描述每张图中物品和盒子的关系。
2. 尽量识别物品的具体外观信息，例如颜色、品牌、包装文字、书名或物品类型。
3. 如果是笔，请尽量说明颜色，例如红色笔、黑色笔、黄色笔。
4. 如果是零食，请尽量说明品牌、包装文字或具体零食名称，例如乐事薯片、上好佳、薯片、饼干。
5. 如果是饮料，请尽量说明品牌或类型，例如百事可乐、矿泉水、咖啡、奶茶。
6. 如果是卡片，请尽量说明颜色或卡片类型。
7. 如果是耳机，请尽量说明颜色或类型，例如黑色耳机、白色耳机、有线耳机。
8. PUT_IN 图：描述物品位于某个盒子内部或盒口附近，画面与放入动作一致。
9. TAKE_OUT 图：描述物品已经位于盒子外或桌面上，画面与取出动作一致。
10. 不要输出 obj_id。
11. 不要推翻程序事件；如果颜色、品牌、包装文字或书名看不清，就直接写“不确定”。
12. 输出要短，不要长篇解释。

输出格式：
【关键动作图补充】
- 图1：...
- 图2：...
"""

    content.append({"text": prompt})

    for idx, event in enumerate(event_frames, start=1):
        img = event.get("img")
        desc = event.get("desc", "")
        event_type = event.get("event_type", "")
        img_url = frame_to_data_url(img, quality=68)

        if img_url:
            content.append({"text": f"关键动作图{idx}：{event_type}。程序说明：{desc}"})
            content.append({"image": img_url})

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
            return ""

        return result_text

    except Exception as e:
        print(f"\n❌ VLM 关键动作图分析异常: {e}")
        return ""