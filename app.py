# 720p HLS两秒分片 + AI预分析20秒 + 前端结果预取30秒 + 播放追上缓冲边界时自动暂停

from fastapi import FastAPI, UploadFile, File, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import cv2
import torch
import numpy as np
import uuid
import os
import json
import time
import subprocess
import threading
import queue
import mimetypes
from collections import deque
from ultralytics import YOLO
from torchvision import transforms
from train_attr_model import get_model
from config import (
    YOLO_MODEL_PATH, ATTR_MODEL_SAVE_PATH, CONF_THRESHOLD,
    YOLO_CLASSES, CLASS_NAMES, IMG_SIZE, NORM_MEAN, NORM_STD,
    ANALYSIS_FPS, ATTR_BATCH_SIZE, DETECTION_BATCH_SIZE,
    PLAYBACK_LEAD_SECONDS, PREVIEW_HEIGHT, PREVIEW_FPS,
    PREVIEW_BITRATE, PREVIEW_MAXRATE, HLS_SEGMENT_SECONDS
)


app = FastAPI()
mimetypes.add_type("application/vnd.apple.mpegurl", ".m3u8")
mimetypes.add_type("video/mp2t", ".ts")

# ================= 模型初始化 =================
print("加载模型...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
yolo_model = YOLO(YOLO_MODEL_PATH)
attr_model = get_model().to(device)
attr_model.load_state_dict(torch.load(ATTR_MODEL_SAVE_PATH, map_location=device))
attr_model.eval()
use_cuda_amp = device.type == "cuda"

attr_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD)
])

# ================= 属性解析 =================
def parse_attributes_batch(img_crops):
    """一次处理同一帧的多个人像，避免大量 batch=1 的 GPU 调用。"""
    if not img_crops:
        return []

    parsed = []
    for start in range(0, len(img_crops), ATTR_BATCH_SIZE):
        batch_crops = img_crops[start:start + ATTR_BATCH_SIZE]
        img_tensor = torch.stack([attr_transform(crop) for crop in batch_crops]).to(
            device, non_blocking=use_cuda_amp
        )
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_cuda_amp
        ):
            bin_out, multi_out = attr_model(img_tensor)
        probs = torch.cat([
            torch.sigmoid(bin_out[:, 0:1]),
            torch.softmax(multi_out[:, :3], dim=1),
            torch.softmax(multi_out[:, 3:], dim=1),
            torch.sigmoid(bin_out[:, 1:2])
        ], dim=1).float().cpu().numpy()

        for prob in probs:
            parsed.append({
                "gender": "female" if prob[0] > 0.5 else "male",
                "age": ["old", "adult", "minor"][np.argmax(prob[1:4])],
                "direction": ["front", "side", "back"][np.argmax(prob[4:7])],
                "backpack": "yes" if prob[7] > 0.5 else "no"
            })
    return parsed

# ================= 文件存储 =================
UPLOAD_DIR = "uploads"
META_FILE = os.path.join(UPLOAD_DIR, "meta.json")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

# ================= 元信息与结果存储 =================
videos_meta = {}      # {video_id: {"name","status"}}
results_store = {}    # {video_id: [record,...]}
video_status = {}     # {video_id: {"status","transcode_pct","infer_pct",...}}


def load_meta():
    global videos_meta
    if os.path.exists(META_FILE):
        try:
            with open(META_FILE, "r", encoding="utf-8") as f:
                videos_meta = json.load(f)
            changed = False
            # 分析队列保存在内存中，服务重启后不能假装任务仍在继续。
            for meta in videos_meta.values():
                if meta.get("status") in {"uploading", "transcoding", "queued", "analyzing"}:
                    meta["status"] = "interrupted"
                    changed = True
            if changed:
                with open(META_FILE, "w", encoding="utf-8") as f:
                    json.dump(videos_meta, f, ensure_ascii=False)
        except Exception:
            videos_meta = {}


def save_meta():
    try:
        with open(META_FILE, "w", encoding="utf-8") as f:
            json.dump(videos_meta, f, ensure_ascii=False)
    except Exception:
        pass


def result_path(video_id):
    return os.path.join(UPLOAD_DIR, f"{video_id}_result.json")


def result_jsonl_path(video_id):
    return os.path.join(UPLOAD_DIR, f"{video_id}_result.jsonl")


def ensure_loaded(video_id):
    if video_id in results_store:
        return
    p = result_path(video_id)
    jsonl = result_jsonl_path(video_id)
    if os.path.exists(jsonl):
        try:
            with open(jsonl, "r", encoding="utf-8") as f:
                results_store[video_id] = [json.loads(line) for line in f if line.strip()]
        except Exception:
            results_store[video_id] = []
    elif os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                results_store[video_id] = json.load(f)
        except Exception:
            results_store[video_id] = []
    else:
        results_store[video_id] = []


load_meta()

# ================= GPU 编码能力缓存 =================
_nvenc_ok = None


def check_nvenc():
    global _nvenc_ok
    if _nvenc_ok is None:
        try:
            r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                               capture_output=True, text=True, timeout=15)
            _nvenc_ok = "h264_nvenc" in r.stdout
        except Exception:
            _nvenc_ok = False
    return _nvenc_ok


# ================= 探测编码 / 时长 =================
def probe_codec(file_path, stream_type="v"):
    try:
        r = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", f"{stream_type}:0",
            "-show_entries", "stream=codec_name", "-of", "csv=p=0",
            file_path
        ], capture_output=True, text=True, timeout=15)
        return r.stdout.strip().lower()
    except Exception:
        return ""


def get_duration(file_path):
    try:
        r = subprocess.run([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "csv=p=0", file_path
        ], capture_output=True, text=True, timeout=15)
        return float(r.stdout.strip())
    except Exception:
        return 0.0


# ================= 运行 ffmpeg 并实时更新转码进度 =================
def run_ffmpeg_with_progress(cmd, video_id, duration):
    full = cmd[:1] + ["-progress", "pipe:1", "-nostats"] + cmd[1:]
    proc = subprocess.Popen(full, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace")
    recent_output = deque(maxlen=80)
    for line in proc.stdout:
        recent_output.append(line.rstrip())
        if line.startswith("out_time_us="):   # 微秒字段（out_time_ms 命名有历史 bug）
            try:
                us = int(line.split("=", 1)[1])
                if duration > 0:
                    video_status[video_id]["transcode_pct"] = min(99, int(us / 1_000_000 / duration * 100))
            except ValueError:
                pass
    rc = proc.wait()
    if rc != 0:
        print("ffmpeg error:\n" + "\n".join(recent_output))
    return rc


# ================= 生成 720p 预览 MP4 与 HLS =================
def transcode_video(video_id, raw_path, video_path):
    try:
        duration = get_duration(raw_path)
        gop = max(1, PREVIEW_FPS * HLS_SEGMENT_SECONDS)
        common = [
            "-vf", f"scale=-2:{PREVIEW_HEIGHT},fps={PREVIEW_FPS}",
            "-b:v", PREVIEW_BITRATE, "-maxrate", PREVIEW_MAXRATE,
            "-bufsize", "2400k", "-g", str(gop), "-keyint_min", str(gop),
            "-force_key_frames", f"expr:gte(t,n_forced*{HLS_SEGMENT_SECONDS})",
            "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
            "-y", video_path
        ]
        if check_nvenc():
            cmd = ["ffmpeg", "-i", raw_path, "-c:v", "h264_nvenc", "-preset", "p4"] + common
        else:
            cmd = ["ffmpeg", "-i", raw_path, "-c:v", "libx264", "-preset", "veryfast"] + common
        rc = run_ffmpeg_with_progress(cmd, video_id, duration)
        if rc != 0 and check_nvenc():
            cmd = ["ffmpeg", "-i", raw_path, "-c:v", "libx264", "-preset", "veryfast"] + common
            rc = run_ffmpeg_with_progress(cmd, video_id, duration)

        if rc != 0:
            if os.path.exists(video_path):
                os.remove(video_path)
            video_status[video_id] = {"status": "error", "message": "视频转码失败，请查看服务器终端中的 ffmpeg 错误"}
            videos_meta.get(video_id, {}).update({"status": "error"})
            save_meta()
            return False

        hls_dir = os.path.join(UPLOAD_DIR, f"{video_id}_hls")
        os.makedirs(hls_dir, exist_ok=True)
        playlist_path = os.path.join(hls_dir, "index.m3u8")
        segment_pattern = os.path.join(hls_dir, "segment_%04d.ts")
        video_status[video_id].update({"status": "packaging", "transcode_pct": 100})
        hls_cmd = [
            "ffmpeg", "-i", video_path, "-map", "0:v:0", "-c", "copy",
            "-f", "hls", "-hls_time", str(HLS_SEGMENT_SECONDS),
            "-hls_playlist_type", "vod", "-hls_flags", "independent_segments",
            "-hls_segment_filename", segment_pattern, "-y", playlist_path
        ]
        hls_result = subprocess.run(hls_cmd, capture_output=True, text=True, timeout=300)
        if hls_result.returncode != 0 or not os.path.exists(playlist_path):
            print("hls error:\n" + hls_result.stderr[-8000:])
            video_status[video_id] = {"status": "error", "message": "HLS 分片生成失败"}
            videos_meta.get(video_id, {}).update({"status": "error"})
            save_meta()
            return False

        if os.path.exists(raw_path):
            os.remove(raw_path)
        videos_meta.get(video_id, {}).update({
            "hls_url": f"/uploads/{video_id}_hls/index.m3u8",
            "video_url": f"/uploads/{video_id}.mp4"
        })
        save_meta()
        return True
    except Exception as e:
        print(f"transcode error: {e}")
        video_status[video_id] = {"status": "error", "message": str(e)}
        videos_meta.get(video_id, {}).update({"status": "error"})
        save_meta()
        return False


# ================= 后台推理（固定采样、批量属性、增量落盘） =================
def infer_worker(video_id, video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("无法打开转码后的视频")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_ms = get_duration(video_path) * 1000
    if duration_ms <= 0 and frame_count > 0:
        duration_ms = frame_count / fps * 1000
    duration_ms = duration_ms or 1
    step = max(1, round(fps / max(1, ANALYSIS_FPS)))
    results_store[video_id] = []
    frame_id = 0
    reached_end = False
    jsonl_path = result_jsonl_path(video_id)

    try:
        with open(jsonl_path, "w", encoding="utf-8", buffering=1024 * 1024) as result_file:
            records_since_flush = 0
            batch_number = 0
            while cap.isOpened():
                batch_started_at = time.perf_counter()
                batch_frames = []
                batch_meta = []
                for _ in range(DETECTION_BATCH_SIZE):
                    if not cap.grab():
                        reached_end = True
                        break
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise RuntimeError(f"视频第 {frame_id} 帧解码失败")
                    timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
                    batch_frames.append(frame)
                    batch_meta.append((timestamp_ms, frame_id))

                    skipped_to_end = False
                    for _ in range(step - 1):
                        if not cap.grab():
                            skipped_to_end = True
                            reached_end = True
                            break
                    frame_id += step
                    if skipped_to_end:
                        break

                if not batch_frames:
                    break

                # 一次将多张采样帧送入 YOLO，充分利用 4090D。
                batch_results = yolo_model.predict(
                    batch_frames, classes=YOLO_CLASSES, conf=CONF_THRESHOLD,
                    verbose=False, device=device,
                    batch=len(batch_frames)
                )
                batch_targets = []
                all_crops = []
                crop_owners = []

                for frame_index, (frame, result) in enumerate(zip(batch_frames, batch_results)):
                    current_targets = []
                    h, w = frame.shape[:2]
                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        cls_name = CLASS_NAMES.get(class_id, str(class_id))
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        td = {
                            "class": cls_name,
                            "confidence": round(float(box.conf[0]), 3),
                            "bbox": [x1, y1, x2, y2], "attributes": {}
                        }
                        current_targets.append(td)
                        if cls_name != "person":
                            continue
                        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                        if cx2 <= cx1 or cy2 <= cy1:
                            td["attributes"] = {
                                "gender": "unknown", "age": "unknown",
                                "direction": "unknown", "backpack": "unknown"
                            }
                            continue
                        all_crops.append(cv2.cvtColor(frame[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB))
                        crop_owners.append(td)
                    batch_targets.append(current_targets)

                # 再将这一批帧中的全部行人统一进行属性识别。
                for td, attrs in zip(crop_owners, parse_attributes_batch(all_crops)):
                    td["attributes"] = attrs

                for (timestamp_ms, sampled_frame_id), current_targets in zip(batch_meta, batch_targets):
                    record = {
                        "timestamp_ms": timestamp_ms,
                        "frame_id": sampled_frame_id,
                        "targets": current_targets
                    }
                    results_store[video_id].append(record)
                    result_file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    records_since_flush += 1

                if records_since_flush >= max(1, ANALYSIS_FPS * 2):
                    result_file.flush()
                    records_since_flush = 0

                latest_ms = batch_meta[-1][0]
                batch_number += 1
                batch_elapsed = time.perf_counter() - batch_started_at
                video_status[video_id] = {
                    "status": "analyzing", "phase": "infer", "transcode_pct": 100,
                    "analyzed_ms": latest_ms, "duration_ms": int(duration_ms),
                    "playback_ready": latest_ms >= PLAYBACK_LEAD_SECONDS * 1000,
                    "last_update_at": time.time(),
                    "last_batch_seconds": round(batch_elapsed, 3),
                    "infer_pct": min(99, int(latest_ms / duration_ms * 100))
                }
                if batch_number == 1 or batch_number % 10 == 0:
                    print(
                        f"infer progress [{video_id}]: {latest_ms / 1000:.1f}s / "
                        f"{duration_ms / 1000:.1f}s, batch {batch_elapsed:.2f}s"
                    )
                # 推理运行在线程中；短暂让出执行权，保证状态和结果接口及时响应。
                time.sleep(0.01)
    finally:
        cap.release()

    if not reached_end:
        raise RuntimeError("视频分析未正常到达结尾")


def finish_infer_job(video_id, video_path):
    started_at = time.perf_counter()
    try:
        video_status[video_id] = {
            "status": "analyzing", "phase": "infer", "transcode_pct": 100,
            "infer_pct": 0, "analyzed_ms": 0
        }
        infer_worker(video_id, video_path)
        elapsed = time.perf_counter() - started_at
        record_count = len(results_store.get(video_id, []))
        print(f"infer complete [{video_id}]: {record_count} records, {elapsed:.1f}s")
        duration_ms = int(get_duration(video_path) * 1000)
        video_status[video_id] = {
            "status": "ready", "transcode_pct": 100, "infer_pct": 100,
            "analyzed_ms": duration_ms, "duration_ms": duration_ms,
            "playback_ready": True
        }
        videos_meta.get(video_id, {}).update({"status": "ready"})
    except Exception as e:
        print(f"infer error [{video_id}]: {e}")
        video_status[video_id] = {
            "status": "error", "transcode_pct": 100,
            "message": f"视频分析失败：{e}"
        }
        videos_meta.get(video_id, {}).update({"status": "error"})
    finally:
        save_meta()


# 一张 GPU 只运行一个分析任务；新视频在队列中等待，避免显存和模型状态互相争抢。
infer_queue = queue.Queue()


def infer_queue_worker():
    while True:
        video_id, video_path = infer_queue.get()
        try:
            finish_infer_job(video_id, video_path)
        finally:
            infer_queue.task_done()


threading.Thread(target=infer_queue_worker, daemon=True, name="gpu-infer-worker").start()


# ================= 完整后台流水线 =================
def pipeline(video_id, raw_path, video_path):
    if not transcode_video(video_id, raw_path, video_path):
        return
    if not os.path.exists(video_path):
        video_status[video_id] = {"status": "error", "message": "转码输出文件不存在"}
        return
    video_status[video_id].update({
        "status": "queued", "phase": "infer", "transcode_pct": 100,
        "infer_pct": 0, "queue_size": infer_queue.qsize()
    })
    videos_meta.get(video_id, {}).update({"status": "queued"})
    save_meta()
    infer_queue.put((video_id, video_path))


# ================= 路由 =================
@app.get("/", response_class=HTMLResponse)
async def index():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    video_id = str(uuid.uuid4())
    raw_path = os.path.join(UPLOAD_DIR, f"{video_id}_raw")
    video_path = os.path.join(UPLOAD_DIR, f"{video_id}.mp4")

    # 分块落盘，避免 100 MB 以上视频一次性进入 Python 内存。
    with open(raw_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)
    await file.close()

    videos_meta[video_id] = {"name": file.filename or "video", "status": "transcoding"}
    save_meta()
    video_status[video_id] = {"status": "transcoding", "transcode_pct": 0, "infer_pct": 0}

    threading.Thread(target=pipeline, args=(video_id, raw_path, video_path), daemon=True).start()
    return {"video_id": video_id}


@app.get("/videos")
async def list_videos():
    out = []
    for vid, meta in videos_meta.items():
        if os.path.exists(os.path.join(UPLOAD_DIR, f"{vid}.mp4")):
            out.append({"video_id": vid, "name": meta.get("name", ""), "status": meta.get("status", "unknown")})
    return out


@app.get("/status/{video_id}")
async def get_status(video_id: str, response: Response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    media = {
        "hls_url": f"/uploads/{video_id}_hls/index.m3u8",
        "video_url": f"/uploads/{video_id}.mp4"
    }
    if video_id in video_status:
        return {**video_status[video_id], **media, "server_time": time.time()}
    meta = videos_meta.get(video_id)
    if meta:
        status = meta.get("status", "unknown")
        if status == "interrupted":
            return {"status": "error", "message": "服务曾重启，该分析任务已中断，请重新上传视频"}
        if status == "ready":
            ensure_loaded(video_id)
            recs = results_store.get(video_id, [])
            analyzed_ms = recs[-1]["timestamp_ms"] if recs else 0
            return {
                "status": "ready", "transcode_pct": 100, "infer_pct": 100,
                "analyzed_ms": analyzed_ms, "duration_ms": analyzed_ms,
                "playback_ready": True, **media
            }
        return {"status": status, "transcode_pct": 100 if status == "ready" else 0,
                "infer_pct": 100 if status == "ready" else 0, **media}
    return {"status": "not_found"}


@app.get("/result/{video_id}")
async def get_result(video_id: str, from_ms: int = 0, to_ms: int = 0, limit: int = 500):
    ensure_loaded(video_id)
    recs = results_store.get(video_id, [])
    low, high = 0, len(recs)
    while low < high:
        middle = (low + high) // 2
        if recs[middle]["timestamp_ms"] < from_ms:
            low = middle + 1
        else:
            high = middle
    start = low
    end = min(len(recs), start + max(1, min(limit, 5000)))
    if to_ms > from_ms:
        low, high = start, len(recs)
        while low < high:
            middle = (low + high) // 2
            if recs[middle]["timestamp_ms"] <= to_ms:
                low = middle + 1
            else:
                high = middle
        end = min(end, low)
    status = video_status.get(video_id, {})
    analyzed_ms = status.get("analyzed_ms", recs[-1]["timestamp_ms"] if recs else 0)
    return {
        "records": recs[start:end],
        "analyzed_ms": analyzed_ms,
        "complete": status.get("status") == "ready"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
