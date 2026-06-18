import copy
import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request


def _proxy_env_exists():
    proxy_names = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]
    return any(bool(os.getenv(name)) for name in proxy_names)


def _collect_exception_text(exc):
    parts = [str(exc), repr(exc)]

    cause = getattr(exc, "__cause__", None)
    context = getattr(exc, "__context__", None)

    if cause is not None:
        parts.append(str(cause))
        parts.append(repr(cause))

    if context is not None:
        parts.append(str(context))
        parts.append(repr(context))

    return " | ".join(part for part in parts if part)


def diagnose_web_ask_error(exc=None):
    if not os.getenv("DEEPSEEK_API_KEY"):
        return "DeepSeek API Key 未配置，请检查 .env 中的 DEEPSEEK_API_KEY。"

    error_text = _collect_exception_text(exc) if exc is not None else ""
    lower_text = error_text.lower()

    proxy_keywords = [
        "proxyerror",
        "proxy",
        "127.0.0.1",
        "connection refused",
        "refused",
    ]
    if any(keyword in lower_text for keyword in proxy_keywords):
        return (
            "DeepSeek 连接失败：当前 Python 请求正在走本机代理，但代理端口不可用。"
            "请关闭 HTTP_PROXY/HTTPS_PROXY/ALL_PROXY，或打开对应代理软件。"
        )

    if "connection error" in lower_text and _proxy_env_exists():
        return (
            "DeepSeek 连接失败：当前 Python 请求正在走本机代理，但代理端口不可用。"
            "请关闭 HTTP_PROXY/HTTPS_PROXY/ALL_PROXY，或打开对应代理软件。"
        )

    if "timeout" in lower_text or "timed out" in lower_text:
        return "DeepSeek 请求超时，请检查网络或稍后重试。"

    if error_text:
        return f"DeepSeek 调用失败：{error_text}"

    return "DeepSeek 调用失败：未知错误。"


def start_web_dashboard(
    runtime_state,
    build_realtime_memory_text,
    chat_with_deepseek,
    sanitize_text,
    host="127.0.0.1",
    port=7860,
    input_mode="realsense",
    device="cpu",
    torch_cuda_available=False,
    torch_device_name="NO CUDA",
    core_event_types=None,
):
    app = Flask(__name__)
    core_event_types = set(core_event_types or [])

    def make_blank_frame(camera_status="running"):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (245, 248, 255)
        message = "Waiting for realtime frame..."
        if camera_status in {"temporary_lost", "reconnecting", "failed"}:
            message = "Waiting for camera recovery..."
        cv2.putText(
            frame,
            message,
            (70, 235),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (40, 90, 160),
            2,
        )
        return frame

    def get_latest_frame():
        with runtime_state.lock:
            frame = runtime_state.latest_annotated_frame
            if frame is None:
                return None
            return frame.copy()

    def get_camera_status():
        with runtime_state.lock:
            return getattr(runtime_state, "camera_status", "running")

    def generate_frames():
        while runtime_state.is_running():
            frame = get_latest_frame()
            if frame is None:
                frame = make_blank_frame(get_camera_status())

            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                time.sleep(0.05)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )
            time.sleep(0.03)

    def build_state_payload():
        with runtime_state.lock:
            object_memory = copy.deepcopy(runtime_state.object_memory)
            event_log = copy.deepcopy(runtime_state.event_log)
            fps = runtime_state.fps
            avg_fps = runtime_state.avg_fps
            frame_count = runtime_state.frame_count
            running = runtime_state.running
            camera_status = getattr(runtime_state, "camera_status", "running")
            last_camera_error = getattr(runtime_state, "last_camera_error", "")

        valid_objects = []
        for obj_id, info in object_memory.items():
            state = info.get("state", "UNKNOWN")
            if state not in {"ON_DESK_VISIBLE", "IN_BOX_VISIBLE", "IN_BOX_OCCLUDED"}:
                continue

            location = info.get("location", "未知")
            valid_objects.append({
                "object_id": obj_id,
                "class_name": info.get("base_class", "unknown"),
                "state": state,
                "current_box": None if location == "桌面" else location,
                "location": location,
                "last_seen_time": info.get("last_seen_time"),
                "specific_name": info.get("real_name", info.get("base_class", "unknown")),
                "visible": bool(info.get("visible", False)),
            })

        core_events = [
            event for event in event_log
            if event.get("event_type") in core_event_types
        ][-10:]

        return {
            "running": bool(running),
            "input_mode": input_mode,
            "device": device,
            "cuda_available": bool(torch_cuda_available),
            "gpu_name": torch_device_name,
            "fps": fps,
            "avg_fps": avg_fps,
            "frame_count": frame_count,
            "camera_status": camera_status,
            "last_camera_error": last_camera_error,
            "valid_object_count": len(valid_objects),
            "objects": valid_objects,
            "recent_events": core_events,
        }

    @app.get("/")
    def index():
        return """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AMTC 智能桌面状态记忆系统</title>
  <style>
    :root {
      --blue: #1d4ed8;
      --blue-dark: #0f3d73;
      --line: #d8e6ff;
      --bg: #eef5ff;
      --text: #1f2937;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Microsoft YaHei UI", "Segoe UI", Arial, sans-serif;
      background: linear-gradient(180deg, #f7fbff 0%, #eaf3ff 100%);
      color: var(--text);
    }
    header {
      height: 72px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 24px;
      background: #ffffff;
      border-bottom: 1px solid var(--line);
      box-shadow: 0 4px 18px rgba(29, 78, 216, 0.08);
    }
    h1 {
      margin: 0;
      color: var(--blue-dark);
      font-size: 22px;
      letter-spacing: 0;
    }
    .top-metrics {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      justify-content: flex-end;
      font-size: 13px;
    }
    .pill {
      border: 1px solid var(--line);
      background: #f8fbff;
      border-radius: 6px;
      padding: 7px 10px;
      white-space: nowrap;
    }
    main {
      display: grid;
      grid-template-columns: minmax(460px, 1.35fr) minmax(360px, 0.9fr);
      gap: 18px;
      padding: 18px;
      height: calc(100vh - 72px);
    }
    .panel {
      background: rgba(255, 255, 255, 0.92);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 8px 28px rgba(15, 61, 115, 0.08);
      overflow: hidden;
    }
    .video-panel {
      display: flex;
      flex-direction: column;
      min-height: 0;
    }
    .section-title {
      padding: 12px 14px;
      border-bottom: 1px solid var(--line);
      color: var(--blue-dark);
      font-weight: 700;
      background: #f9fcff;
    }
    .video-wrap {
      flex: 1;
      min-height: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #0b1220;
    }
    #video-feed {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }
    .side {
      display: grid;
      grid-template-rows: 0.9fr 0.9fr 1.1fr;
      gap: 18px;
      min-height: 0;
    }
    .list {
      padding: 12px 14px;
      overflow: auto;
      height: calc(100% - 45px);
      font-size: 14px;
      line-height: 1.55;
    }
    .item, .event {
      border-bottom: 1px solid #edf4ff;
      padding: 8px 0;
    }
    .item:last-child, .event:last-child { border-bottom: 0; }
    .muted { color: #64748b; }
    .chat-panel {
      display: flex;
      flex-direction: column;
      min-height: 0;
    }
    #chat-log {
      flex: 1;
      padding: 12px 14px;
      overflow: auto;
      font-size: 14px;
      line-height: 1.55;
      background: #ffffff;
    }
    .chat-input {
      display: flex;
      gap: 8px;
      padding: 10px;
      border-top: 1px solid var(--line);
      background: #f9fcff;
    }
    #question {
      flex: 1;
      border: 1px solid #b8d1ff;
      border-radius: 6px;
      padding: 10px;
      font-size: 14px;
      outline: none;
    }
    #question:focus {
      border-color: var(--blue);
      box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.12);
    }
    button {
      border: 0;
      border-radius: 6px;
      padding: 0 16px;
      background: var(--blue);
      color: #ffffff;
      font-weight: 700;
      cursor: pointer;
    }
    button:disabled {
      background: #93b4f6;
      cursor: wait;
    }
    @media (max-width: 980px) {
      header { height: auto; padding: 14px; align-items: flex-start; gap: 12px; flex-direction: column; }
      main { grid-template-columns: 1fr; height: auto; }
      .video-wrap { min-height: 360px; }
      .side { grid-template-rows: auto; }
      .panel { min-height: 260px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>AMTC 智能桌面状态记忆系统</h1>
    <div class="top-metrics">
      <div class="pill">GPU：<span id="gpu">--</span></div>
      <div class="pill">输入源：<span id="input-mode">--</span></div>
      <div class="pill">摄像头：<span id="camera-status">--</span></div>
      <div class="pill">FPS：<span id="fps">--</span></div>
      <div class="pill">状态：<span id="running">--</span></div>
    </div>
  </header>
  <main>
    <section class="panel video-panel">
      <div class="section-title">实时检测画面</div>
      <div class="video-wrap">
        <img id="video-feed" src="/video_feed" alt="Realtime video feed">
      </div>
    </section>
    <section class="side">
      <div class="panel">
        <div class="section-title">当前桌面状态</div>
        <div id="objects" class="list muted">正在加载状态...</div>
      </div>
      <div class="panel">
        <div class="section-title">最近核心事件</div>
        <div id="events" class="list muted">暂无事件</div>
      </div>
      <div class="panel chat-panel">
        <div class="section-title">智能问答</div>
        <div id="chat-log"><div class="muted">请输入问题，例如：现在桌面上有什么？</div></div>
        <div class="chat-input">
          <input id="question" placeholder="输入问题，按 Enter 发送">
          <button id="send">发送</button>
        </div>
      </div>
    </section>
  </main>
  <script>
    const objectsEl = document.getElementById("objects");
    const eventsEl = document.getElementById("events");
    const chatLog = document.getElementById("chat-log");
    const questionInput = document.getElementById("question");
    const sendButton = document.getElementById("send");

    function escapeHtml(text) {
      return String(text ?? "").replace(/[&<>"']/g, s => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;"
      }[s]));
    }

    function appendChat(role, text) {
      const div = document.createElement("div");
      div.style.margin = "8px 0";
      div.innerHTML = `<b>${escapeHtml(role)}：</b>${escapeHtml(text)}`;
      chatLog.appendChild(div);
      chatLog.scrollTop = chatLog.scrollHeight;
    }

    async function refreshState() {
      try {
        const res = await fetch("/api/state");
        const data = await res.json();
        document.getElementById("gpu").textContent = data.cuda_available ? data.gpu_name : "CPU";
        document.getElementById("input-mode").textContent = data.input_mode;
        const cameraStatusMap = {
          running: "运行中",
          temporary_lost: "临时丢帧",
          reconnecting: "重连中",
          failed: "等待恢复"
        };
        document.getElementById("camera-status").textContent = cameraStatusMap[data.camera_status] || data.camera_status || "--";
        document.getElementById("fps").textContent = `${Number(data.fps || 0).toFixed(1)} / avg ${Number(data.avg_fps || 0).toFixed(1)}`;
        document.getElementById("running").textContent = data.running ? "运行中" : "已停止";

        if (!data.objects || data.objects.length === 0) {
          objectsEl.className = "list muted";
          objectsEl.textContent = "当前没有形成可靠桌面记忆。";
        } else {
          objectsEl.className = "list";
          objectsEl.innerHTML = data.objects.map(item => `
            <div class="item">
              <b>${escapeHtml(item.object_id)}</b> ${escapeHtml(item.specific_name)}
              <br><span class="muted">类别：</span>${escapeHtml(item.class_name)}
              <br><span class="muted">状态：</span>${escapeHtml(item.state)}
              <br><span class="muted">位置：</span>${escapeHtml(item.location)}
            </div>
          `).join("");
        }

        if (!data.recent_events || data.recent_events.length === 0) {
          eventsEl.className = "list muted";
          eventsEl.textContent = "暂无核心事件。";
        } else {
          eventsEl.className = "list";
          eventsEl.innerHTML = data.recent_events.slice().reverse().map(event => `
            <div class="event">
              <b>${escapeHtml(event.event_type)}</b> ${escapeHtml(event.object_id)}
              <br><span class="muted">${escapeHtml(event.time || "")}</span>
              <br>${escapeHtml(event.desc || "")}
            </div>
          `).join("");
        }
      } catch (err) {
        document.getElementById("running").textContent = "连接中断";
      }
    }

    async function askQuestion() {
      const question = questionInput.value.trim();
      if (!question) return;

      questionInput.value = "";
      sendButton.disabled = true;
      appendChat("用户", question);
      appendChat("助手", "正在思考...");

      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({question})
        });
        const data = await res.json();
        appendChat("助手", data.answer || data.error || "没有返回有效回答。");
      } catch (err) {
        appendChat("助手", "请求失败：" + err);
      } finally {
        sendButton.disabled = false;
        questionInput.focus();
      }
    }

    sendButton.addEventListener("click", askQuestion);
    questionInput.addEventListener("keydown", event => {
      if (event.key === "Enter") askQuestion();
    });
    refreshState();
    setInterval(refreshState, 1000);
  </script>
</body>
</html>
        """

    @app.get("/video_feed")
    def video_feed():
        return Response(
            generate_frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/state")
    def api_state():
        return jsonify(build_state_payload())

    @app.post("/api/ask")
    def api_ask():
        data = request.get_json(silent=True) or {}
        question = sanitize_text(data.get("question", "")).strip()
        if not question:
            return jsonify({"error": "问题不能为空。"}), 400

        try:
            with runtime_state.lock:
                object_memory_snapshot = copy.deepcopy(runtime_state.object_memory)
                event_log_snapshot = copy.deepcopy(runtime_state.event_log)
                storyboard_summary = runtime_state.storyboard_summary

            memory_text = build_realtime_memory_text(
                object_memory_snapshot,
                event_log_snapshot,
                storyboard_summary=storyboard_summary,
            )

            answer = chat_with_deepseek(
                current_memory_text=memory_text,
                user_query=question,
            )
            return jsonify({"answer": sanitize_text(answer)})

        except Exception as e:
            message = diagnose_web_ask_error(e)
            return jsonify({"answer": message, "error": message}), 200

    def run_server():
        import logging
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        app.run(host=host, port=port, threaded=True, use_reloader=False)

    thread = threading.Thread(target=run_server, daemon=True, name="AMTCWebDashboard")
    thread.start()
    return thread
