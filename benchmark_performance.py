"""测试当前行人检测与属性识别流水线的工程性能。

只测试当前工程实际采用的流程：视频采样、YOLO多帧批量检测、
多人属性批量推理，以及CUDA环境下的自动混合精度。

示例：
    python benchmark_performance.py --video "行人检测视频01.flv" --duration 30 --repeats 3
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import torch
from torchvision import transforms
from ultralytics import YOLO

from config import (
    ANALYSIS_FPS, ATTR_BATCH_SIZE, ATTR_MODEL_SAVE_PATH, CONF_THRESHOLD,
    DETECTION_BATCH_SIZE, IMG_SIZE, NORM_MEAN, NORM_STD,
    YOLO_CLASSES, YOLO_MODEL_PATH,
)
from train_attr_model import get_model


@dataclass
class RunMetrics:
    repeat: int
    elapsed_seconds: float
    tested_video_seconds: float
    sampled_frames: int
    detected_targets: int
    detected_persons: int
    sampled_fps: float
    source_equivalent_fps: float
    realtime_factor: float
    milliseconds_per_sampled_frame: float
    decode_seconds: float
    detection_seconds: float
    crop_seconds: float
    attribute_seconds: float
    other_seconds: float
    detection_share_percent: float
    attribute_share_percent: float
    torch_peak_allocated_mb: float | None
    torch_peak_reserved_mb: float | None
    nvidia_smi_start_used_mb: float | None
    nvidia_smi_peak_used_mb: float | None
    nvidia_smi_peak_delta_mb: float | None


class NvidiaMemoryMonitor:
    """低频采样整张GPU显存；nvidia-smi不可用时自动跳过。"""

    def __init__(self, gpu_index: int = 0, interval: float = 0.2) -> None:
        self.gpu_index = gpu_index
        self.interval = interval
        self.start_mb: float | None = None
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _read_mb(self) -> float | None:
        try:
            result = subprocess.run(
                ["nvidia-smi", f"--id={self.gpu_index}",
                 "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3, check=False,
            )
            if result.returncode != 0:
                return None
            return float(result.stdout.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            value = self._read_mb()
            if value is not None:
                self.peak_mb = value if self.peak_mb is None else max(self.peak_mb, value)

    def start(self) -> None:
        self.start_mb = self._read_mb()
        self.peak_mb = self.start_mb
        if self.start_mb is not None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        value = self._read_mb()
        if value is not None:
            self.peak_mb = value if self.peak_mb is None else max(self.peak_mb, value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="测试当前模型与视频分析流水线的性能")
    parser.add_argument("--video", required=True, help="固定测试视频路径")
    parser.add_argument("--duration", type=float, default=30.0, help="测试时长，默认30秒")
    parser.add_argument("--start", type=float, default=0.0, help="测试起点，默认0秒")
    parser.add_argument("--analysis-fps", type=float, default=float(ANALYSIS_FPS),
                        help=f"每秒采样帧数，默认{ANALYSIS_FPS}")
    parser.add_argument("--detection-batch", type=int, default=DETECTION_BATCH_SIZE,
                        help=f"YOLO批大小，默认{DETECTION_BATCH_SIZE}")
    parser.add_argument("--attr-batch", type=int, default=ATTR_BATCH_SIZE,
                        help=f"属性批大小，默认{ATTR_BATCH_SIZE}")
    parser.add_argument("--repeats", type=int, default=3, help="重复次数，默认3次")
    parser.add_argument("--output-dir", default="benchmark_output", help="输出目录")
    return parser.parse_args()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def prepare_memory_measurement(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        synchronize(device)


def read_sample_batch(cap: cv2.VideoCapture, step: int, maximum: int,
                      completed: int, batch_size: int) -> list[Any]:
    frames = []
    while len(frames) < batch_size and completed + len(frames) < maximum:
        if not cap.grab():
            break
        ok, frame = cap.retrieve()
        if not ok:
            break
        frames.append(frame)
        for _ in range(step - 1):
            if not cap.grab():
                break
    return frames


def collect_people(frame: Any, result: Any) -> tuple[list[Any], int]:
    crops = []
    height, width = frame.shape[:2]
    for box in result.boxes:
        if int(box.cls[0]) != 0:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if x2 > x1 and y2 > y1:
            crops.append(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
    return crops, len(result.boxes)


def run_attribute_batches(crops: list[Any], attr_model: torch.nn.Module,
                          transform: Any, device: torch.device, batch_size: int) -> None:
    for start in range(0, len(crops), batch_size):
        batch_crops = crops[start:start + batch_size]
        tensor = torch.stack([transform(crop) for crop in batch_crops]).to(
            device, non_blocking=device.type == "cuda")
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            attr_model(tensor)


def warm_up(video_path: str, yolo_model: YOLO, attr_model: torch.nn.Module,
            transform: Any, device: torch.device, attr_batch: int) -> None:
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("无法读取测试视频用于模型预热")
    print("模型预热中...")
    results = yolo_model.predict([frame, frame], classes=YOLO_CLASSES,
                                 conf=CONF_THRESHOLD, verbose=False,
                                 device=device, batch=2)
    crops, _ = collect_people(frame, results[0])
    if crops:
        run_attribute_batches(crops[:attr_batch], attr_model, transform, device, attr_batch)
    synchronize(device)


def benchmark_once(repeat: int, video_path: str, start_seconds: float,
                   duration_seconds: float, analysis_fps: float,
                   detection_batch: int, attr_batch: int, yolo_model: YOLO,
                   attr_model: torch.nn.Module, transform: Any,
                   device: torch.device) -> RunMetrics:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    source_duration = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / source_fps
    if start_seconds >= source_duration:
        cap.release()
        raise ValueError("--start超过视频总时长")
    actual_duration = min(duration_seconds, source_duration - start_seconds)
    step = max(1, round(source_fps / analysis_fps))
    maximum_frames = max(1, int(actual_duration * source_fps / step))
    cap.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000)

    prepare_memory_measurement(device)
    monitor = NvidiaMemoryMonitor(device.index or 0) if device.type == "cuda" else None
    if monitor:
        monitor.start()

    sampled_frames = detected_targets = detected_persons = 0
    decode_seconds = detection_seconds = crop_seconds = attribute_seconds = 0.0
    synchronize(device)
    started = time.perf_counter()
    try:
        while sampled_frames < maximum_frames:
            section = time.perf_counter()
            frames = read_sample_batch(cap, step, maximum_frames,
                                       sampled_frames, detection_batch)
            decode_seconds += time.perf_counter() - section
            if not frames:
                break

            synchronize(device)
            section = time.perf_counter()
            results = yolo_model.predict(frames, classes=YOLO_CLASSES,
                                         conf=CONF_THRESHOLD, verbose=False,
                                         device=device, batch=len(frames))
            synchronize(device)
            detection_seconds += time.perf_counter() - section

            section = time.perf_counter()
            all_crops = []
            for frame, result in zip(frames, results):
                crops, count = collect_people(frame, result)
                all_crops.extend(crops)
                detected_targets += count
            detected_persons += len(all_crops)
            crop_seconds += time.perf_counter() - section

            synchronize(device)
            section = time.perf_counter()
            if all_crops:
                run_attribute_batches(all_crops, attr_model, transform, device, attr_batch)
            synchronize(device)
            attribute_seconds += time.perf_counter() - section
            sampled_frames += len(frames)
    finally:
        synchronize(device)
        elapsed = time.perf_counter() - started
        cap.release()
        if monitor:
            monitor.stop()

    if sampled_frames == 0:
        raise RuntimeError("未成功读取任何采样帧")
    torch_allocated = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
    torch_reserved = torch.cuda.max_memory_reserved(device) / 1024**2 if device.type == "cuda" else None
    effective_seconds = min(actual_duration, sampled_frames * step / source_fps)
    measured = decode_seconds + detection_seconds + crop_seconds + attribute_seconds
    other_seconds = max(0.0, elapsed - measured)
    start_mb = monitor.start_mb if monitor else None
    peak_mb = monitor.peak_mb if monitor else None

    return RunMetrics(
        repeat=repeat, elapsed_seconds=round(elapsed, 4),
        tested_video_seconds=round(effective_seconds, 4), sampled_frames=sampled_frames,
        detected_targets=detected_targets, detected_persons=detected_persons,
        sampled_fps=round(sampled_frames / elapsed, 4),
        source_equivalent_fps=round(effective_seconds * source_fps / elapsed, 4),
        realtime_factor=round(effective_seconds / elapsed, 4),
        milliseconds_per_sampled_frame=round(elapsed * 1000 / sampled_frames, 4),
        decode_seconds=round(decode_seconds, 4),
        detection_seconds=round(detection_seconds, 4), crop_seconds=round(crop_seconds, 4),
        attribute_seconds=round(attribute_seconds, 4), other_seconds=round(other_seconds, 4),
        detection_share_percent=round(detection_seconds / elapsed * 100, 2),
        attribute_share_percent=round(attribute_seconds / elapsed * 100, 2),
        torch_peak_allocated_mb=round(torch_allocated, 2) if torch_allocated is not None else None,
        torch_peak_reserved_mb=round(torch_reserved, 2) if torch_reserved is not None else None,
        nvidia_smi_start_used_mb=round(start_mb, 2) if start_mb is not None else None,
        nvidia_smi_peak_used_mb=round(peak_mb, 2) if peak_mb is not None else None,
        nvidia_smi_peak_delta_mb=round(peak_mb - start_mb, 2)
        if peak_mb is not None and start_mb is not None else None,
    )


def summarize(runs: list[RunMetrics]) -> dict[str, Any]:
    fields = [field for field in RunMetrics.__dataclass_fields__
              if field not in {"repeat", "tested_video_seconds"}]
    summary: dict[str, Any] = {"runs": len(runs),
                               "tested_video_seconds": runs[0].tested_video_seconds}
    for field in fields:
        values = [getattr(run, field) for run in runs if getattr(run, field) is not None]
        summary[field] = {
            "mean": round(statistics.mean(values), 4) if values else None,
            "min": round(min(values), 4) if values else None,
            "max": round(max(values), 4) if values else None,
            "stdev": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        }
    return summary


def mean(summary: dict[str, Any], field: str) -> float | None:
    return summary.get(field, {}).get("mean")


def fmt(value: Any) -> str:
    return "N/A" if value is None else f"{float(value):.2f}"


def build_markdown(data: dict[str, Any]) -> str:
    env, test, summary = data["environment"], data["test_config"], data["summary"]
    lines = [
        "# 行人检测与属性识别工程性能测试报告", "", "## 测试环境", "",
        f"- 测试设备：{env['gpu_name']}", f"- CUDA：{env['cuda_version']}",
        f"- PyTorch：{env['torch_version']}", f"- Python：{env['python_version']}",
        f"- 操作系统：{env['platform']}", f"- 测试视频：`{test['video']}`",
        f"- 视频规格：{test['width']} × {test['height']}，{test['source_fps']:.2f} FPS",
        f"- 固定片段：{test['start_seconds']:.2f}s ～ {test['start_seconds'] + test['duration_seconds']:.2f}s",
        f"- 分析采样率：{test['analysis_fps']:.2f} FPS",
        f"- 检测批大小：{test['detection_batch']}；属性批大小：{test['attr_batch']}",
        f"- 重复测试：{test['repeats']}次", "", "## 当前模型性能", "",
        "| 指标 | 平均值 | 最小值 | 最大值 |", "|---|---:|---:|---:|",
    ]
    table = [
        ("固定片段分析耗时（s）", "elapsed_seconds"),
        ("采样帧处理速度（FPS）", "sampled_fps"),
        ("原视频等效处理速度（FPS）", "source_equivalent_fps"),
        ("相对实时倍速", "realtime_factor"),
        ("单采样帧平均耗时（ms）", "milliseconds_per_sampled_frame"),
        ("检测行人数", "detected_persons"),
        ("PyTorch峰值分配显存（MB）", "torch_peak_allocated_mb"),
        ("PyTorch峰值保留显存（MB）", "torch_peak_reserved_mb"),
        ("nvidia-smi整卡显存峰值（MB）", "nvidia_smi_peak_used_mb"),
    ]
    for label, field in table:
        item = summary[field]
        lines.append(f"| {label} | {fmt(item['mean'])} | {fmt(item['min'])} | {fmt(item['max'])} |")
    lines += [
        "", "## 平均耗时构成", "",
        f"- 视频解码：{fmt(mean(summary, 'decode_seconds'))}s",
        f"- YOLO检测：{fmt(mean(summary, 'detection_seconds'))}s，占总耗时{fmt(mean(summary, 'detection_share_percent'))}%",
        f"- 行人裁剪：{fmt(mean(summary, 'crop_seconds'))}s",
        f"- 属性识别：{fmt(mean(summary, 'attribute_seconds'))}s，占总耗时{fmt(mean(summary, 'attribute_share_percent'))}%",
        f"- 其他开销：{fmt(mean(summary, 'other_seconds'))}s", "", "## 测试口径", "",
        "- 只测试当前工程实际使用的批量检测与批量属性识别流程。",
        "- 模型加载和预热不计入正式耗时。",
        "- 正式耗时包含视频解码、YOLO检测、行人裁剪和属性识别。",
        "- 相对实时倍速=视频片段时长/分析耗时；大于1表示快于实时。",
        "- PyTorch峰值只统计当前进程；nvidia-smi峰值包含同GPU其他进程。",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    if min(args.duration, args.analysis_fps, args.detection_batch,
           args.attr_batch, args.repeats) <= 0:
        raise ValueError("时长、采样率、批大小和重复次数必须大于0")
    video_path = str(Path(args.video).expanduser().resolve())
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"测试视频不存在：{video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开测试视频：{video_path}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    video_duration = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / source_fps
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    actual_duration = min(args.duration, video_duration - args.start)
    if actual_duration <= 0:
        raise ValueError("测试时间范围不在视频时长内")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU（无CUDA）"
    print(f"设备：{gpu_name}\n视频：{video_path}\n固定片段：{args.start:.1f}s～{args.start + actual_duration:.1f}s")
    print("加载模型...")
    yolo_model = YOLO(YOLO_MODEL_PATH)
    attr_model = get_model().to(device)
    attr_model.load_state_dict(torch.load(ATTR_MODEL_SAVE_PATH, map_location=device))
    attr_model.eval()
    transform = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(), transforms.Normalize(NORM_MEAN, NORM_STD),
    ])
    warm_up(video_path, yolo_model, attr_model, transform, device, args.attr_batch)

    runs = []
    for repeat in range(1, args.repeats + 1):
        print(f"\n开始测试（第{repeat}/{args.repeats}次）")
        metrics = benchmark_once(repeat, video_path, args.start, actual_duration,
                                 args.analysis_fps, args.detection_batch, args.attr_batch,
                                 yolo_model, attr_model, transform, device)
        runs.append(metrics)
        print(f"完成：{metrics.elapsed_seconds:.2f}s，{metrics.sampled_fps:.2f}采样FPS，"
              f"{metrics.realtime_factor:.2f}×实时，峰值显存{fmt(metrics.torch_peak_allocated_mb)}MB")

    summary = summarize(runs)
    data = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": {"gpu_name": gpu_name, "cuda_available": torch.cuda.is_available(),
                        "cuda_version": torch.version.cuda or "N/A", "torch_version": torch.__version__,
                        "python_version": platform.python_version(), "platform": platform.platform()},
        "test_config": {"video": video_path, "video_total_seconds": round(video_duration, 4),
                        "width": width, "height": height, "source_fps": round(source_fps, 4),
                        "start_seconds": args.start, "duration_seconds": actual_duration,
                        "analysis_fps": args.analysis_fps, "detection_batch": args.detection_batch,
                        "attr_batch": args.attr_batch, "confidence_threshold": CONF_THRESHOLD,
                        "yolo_model": YOLO_MODEL_PATH, "attribute_model": ATTR_MODEL_SAVE_PATH,
                        "repeats": args.repeats},
        "runs": [asdict(run) for run in runs], "summary": summary,
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path, report_path = output / "benchmark_results.json", output / "benchmark_report.md"
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(build_markdown(data), encoding="utf-8")
    print(f"\n测试完成\nJSON：{json_path.resolve()}\n报告：{report_path.resolve()}")
    print(f"平均耗时{fmt(mean(summary, 'elapsed_seconds'))}s，平均实时速度{fmt(mean(summary, 'realtime_factor'))}×")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n测试已取消", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"\n测试失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
