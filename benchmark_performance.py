"""行人检测与属性识别工程性能测试。

在同一视频片段、同一采样频率下对比：
1. 优化前：YOLO 逐帧推理，属性模型逐人推理（batch=1，FP32）。
2. 优化后：YOLO 多帧批处理，属性模型多人批处理（CUDA 下自动混合精度）。

示例：
    python benchmark_performance.py --video "行人检测视频01.flv" --duration 30

输出：
    benchmark_results.json  完整原始数据，便于二次绘图
    benchmark_report.md     可直接放入项目报告的表格与测试口径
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
    ANALYSIS_FPS,
    ATTR_BATCH_SIZE,
    ATTR_MODEL_SAVE_PATH,
    CONF_THRESHOLD,
    DETECTION_BATCH_SIZE,
    IMG_SIZE,
    NORM_MEAN,
    NORM_STD,
    YOLO_CLASSES,
    YOLO_MODEL_PATH,
)
from train_attr_model import get_model


@dataclass
class RunMetrics:
    mode: str
    repeat: int
    elapsed_seconds: float
    tested_video_seconds: float
    sampled_frames: int
    person_crops: int
    sampled_fps: float
    source_equivalent_fps: float
    realtime_factor: float
    milliseconds_per_sampled_frame: float
    torch_peak_allocated_mb: float | None
    torch_peak_reserved_mb: float | None
    nvidia_smi_start_used_mb: float | None
    nvidia_smi_peak_used_mb: float | None
    nvidia_smi_peak_delta_mb: float | None


class NvidiaMemoryMonitor:
    """使用 nvidia-smi 采样整张 GPU 的显存占用；不可用时自动跳过。"""

    def __init__(self, gpu_index: int = 0, interval: float = 0.2) -> None:
        self.gpu_index = gpu_index
        self.interval = interval
        self.start_mb: float | None = None
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _read_mb(self) -> float | None:
        try:
            command = [
                "nvidia-smi",
                f"--id={self.gpu_index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ]
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=3, check=False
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
    parser = argparse.ArgumentParser(description="测试行人检测和属性识别工程性能")
    parser.add_argument("--video", required=True, help="固定测试视频路径")
    parser.add_argument(
        "--duration", type=float, default=30.0, help="测试片段时长（秒，默认30）"
    )
    parser.add_argument(
        "--start", type=float, default=0.0, help="测试片段起始时间（秒，默认0）"
    )
    parser.add_argument(
        "--analysis-fps",
        type=float,
        default=float(ANALYSIS_FPS),
        help=f"每秒采样分析帧数（默认配置值 {ANALYSIS_FPS}）",
    )
    parser.add_argument(
        "--detection-batch",
        type=int,
        default=DETECTION_BATCH_SIZE,
        help=f"优化后YOLO批大小（默认 {DETECTION_BATCH_SIZE}）",
    )
    parser.add_argument(
        "--attr-batch",
        type=int,
        default=ATTR_BATCH_SIZE,
        help=f"优化后属性模型批大小（默认 {ATTR_BATCH_SIZE}）",
    )
    parser.add_argument(
        "--repeats", type=int, default=1, help="每种模式重复次数（默认1）"
    )
    parser.add_argument(
        "--modes",
        choices=("both", "baseline", "optimized"),
        default="both",
        help="测试模式（默认both）",
    )
    parser.add_argument(
        "--output-dir", default="benchmark_output", help="结果输出目录"
    )
    return parser.parse_args()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def prepare_memory_measurement(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        synchronize(device)


def crop_people(frame: Any, result: Any) -> list[Any]:
    crops = []
    height, width = frame.shape[:2]
    for box in result.boxes:
        if int(box.cls[0]) != 0:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 > x1 and y2 > y1:
            crops.append(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
    return crops


def read_sample_batch(
    cap: cv2.VideoCapture,
    step: int,
    max_frames: int,
    already_read: int,
    batch_size: int,
) -> list[Any]:
    frames = []
    while len(frames) < batch_size and already_read + len(frames) < max_frames:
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


def run_attribute_baseline(
    crops: list[Any], attr_model: torch.nn.Module, transform: Any, device: torch.device
) -> None:
    for crop in crops:
        tensor = transform(crop).unsqueeze(0).to(device)
        with torch.inference_mode():
            attr_model(tensor)


def run_attribute_optimized(
    crops: list[Any],
    attr_model: torch.nn.Module,
    transform: Any,
    device: torch.device,
    batch_size: int,
) -> None:
    for start in range(0, len(crops), batch_size):
        batch_crops = crops[start : start + batch_size]
        tensor = torch.stack([transform(crop) for crop in batch_crops]).to(
            device, non_blocking=device.type == "cuda"
        )
        with torch.inference_mode(), torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            attr_model(tensor)


def warm_up(
    video_path: str,
    yolo_model: YOLO,
    attr_model: torch.nn.Module,
    transform: Any,
    device: torch.device,
) -> None:
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("无法读取测试视频用于模型预热")
    print("模型预热中...")
    results = yolo_model.predict(
        [frame, frame],
        classes=YOLO_CLASSES,
        conf=CONF_THRESHOLD,
        verbose=False,
        device=device,
        batch=2,
    )
    crops = crop_people(frame, results[0])[: min(4, ATTR_BATCH_SIZE)]
    if crops:
        run_attribute_optimized(crops, attr_model, transform, device, ATTR_BATCH_SIZE)
    synchronize(device)


def benchmark_once(
    mode: str,
    repeat: int,
    video_path: str,
    start_seconds: float,
    duration_seconds: float,
    analysis_fps: float,
    detection_batch: int,
    attr_batch: int,
    yolo_model: YOLO,
    attr_model: torch.nn.Module,
    transform: Any,
    device: torch.device,
) -> RunMetrics:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    source_duration = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / source_fps
    if start_seconds >= source_duration:
        cap.release()
        raise ValueError("--start 超过视频总时长")
    actual_duration = min(duration_seconds, source_duration - start_seconds)
    step = max(1, round(source_fps / analysis_fps))
    max_sampled_frames = max(1, int(actual_duration * source_fps / step))
    cap.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000)

    prepare_memory_measurement(device)
    monitor = NvidiaMemoryMonitor(device.index or 0) if device.type == "cuda" else None
    if monitor:
        monitor.start()

    sampled_frames = 0
    person_crops = 0
    synchronize(device)
    started = time.perf_counter()
    try:
        while sampled_frames < max_sampled_frames:
            batch_size = 1 if mode == "baseline" else detection_batch
            frames = read_sample_batch(
                cap, step, max_sampled_frames, sampled_frames, batch_size
            )
            if not frames:
                break

            if mode == "baseline":
                # 优化前：每张采样帧单独调用YOLO，每个人单独调用属性模型。
                for frame in frames:
                    result = yolo_model.predict(
                        frame,
                        classes=YOLO_CLASSES,
                        conf=CONF_THRESHOLD,
                        verbose=False,
                        device=device,
                    )[0]
                    crops = crop_people(frame, result)
                    person_crops += len(crops)
                    run_attribute_baseline(crops, attr_model, transform, device)
            else:
                # 优化后：多帧一次检测，再将多帧中的所有行人统一批量识别。
                results = yolo_model.predict(
                    frames,
                    classes=YOLO_CLASSES,
                    conf=CONF_THRESHOLD,
                    verbose=False,
                    device=device,
                    batch=len(frames),
                )
                all_crops = []
                for frame, result in zip(frames, results):
                    all_crops.extend(crop_people(frame, result))
                person_crops += len(all_crops)
                run_attribute_optimized(
                    all_crops, attr_model, transform, device, attr_batch
                )
            sampled_frames += len(frames)
    finally:
        synchronize(device)
        elapsed = time.perf_counter() - started
        cap.release()
        if monitor:
            monitor.stop()

    torch_allocated = None
    torch_reserved = None
    if device.type == "cuda":
        torch_allocated = torch.cuda.max_memory_allocated(device) / 1024**2
        torch_reserved = torch.cuda.max_memory_reserved(device) / 1024**2

    effective_video_seconds = min(
        actual_duration, sampled_frames * step / source_fps
    )
    nvidia_start = monitor.start_mb if monitor else None
    nvidia_peak = monitor.peak_mb if monitor else None
    return RunMetrics(
        mode=mode,
        repeat=repeat,
        elapsed_seconds=round(elapsed, 4),
        tested_video_seconds=round(effective_video_seconds, 4),
        sampled_frames=sampled_frames,
        person_crops=person_crops,
        sampled_fps=round(sampled_frames / elapsed, 4),
        source_equivalent_fps=round(
            effective_video_seconds * source_fps / elapsed, 4
        ),
        realtime_factor=round(effective_video_seconds / elapsed, 4),
        milliseconds_per_sampled_frame=round(
            elapsed * 1000 / sampled_frames, 4
        ),
        torch_peak_allocated_mb=(
            round(torch_allocated, 2) if torch_allocated is not None else None
        ),
        torch_peak_reserved_mb=(
            round(torch_reserved, 2) if torch_reserved is not None else None
        ),
        nvidia_smi_start_used_mb=(
            round(nvidia_start, 2) if nvidia_start is not None else None
        ),
        nvidia_smi_peak_used_mb=(
            round(nvidia_peak, 2) if nvidia_peak is not None else None
        ),
        nvidia_smi_peak_delta_mb=(
            round(nvidia_peak - nvidia_start, 2)
            if nvidia_peak is not None and nvidia_start is not None
            else None
        ),
    )


def average_metrics(runs: list[RunMetrics], mode: str) -> dict[str, Any]:
    selected = [run for run in runs if run.mode == mode]
    if not selected:
        return {}
    numeric_fields = (
        "elapsed_seconds",
        "sampled_fps",
        "source_equivalent_fps",
        "realtime_factor",
        "milliseconds_per_sampled_frame",
        "torch_peak_allocated_mb",
        "torch_peak_reserved_mb",
        "nvidia_smi_start_used_mb",
        "nvidia_smi_peak_used_mb",
        "nvidia_smi_peak_delta_mb",
    )
    summary: dict[str, Any] = {
        "mode": mode,
        "runs": len(selected),
        "tested_video_seconds": selected[0].tested_video_seconds,
        "sampled_frames": selected[0].sampled_frames,
        "person_crops": round(statistics.mean(x.person_crops for x in selected), 2),
    }
    for field in numeric_fields:
        values = [getattr(run, field) for run in selected]
        values = [value for value in values if value is not None]
        summary[field] = round(statistics.mean(values), 4) if values else None
    return summary


def format_value(value: Any, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def build_markdown(data: dict[str, Any]) -> str:
    environment = data["environment"]
    test = data["test_config"]
    baseline = data["summary"].get("baseline", {})
    optimized = data["summary"].get("optimized", {})
    speedup = data["comparison"].get("speedup")
    elapsed_reduction = data["comparison"].get("elapsed_reduction_percent")

    lines = [
        "# 行人检测与属性识别工程性能测试报告",
        "",
        "## 测试环境",
        "",
        f"- 测试显卡：{environment['gpu_name']}",
        f"- CUDA：{environment['cuda_version']}",
        f"- PyTorch：{environment['torch_version']}",
        f"- Python：{environment['python_version']}",
        f"- 操作系统：{environment['platform']}",
        f"- 测试视频：`{test['video']}`",
        f"- 视频分辨率：{test['width']} × {test['height']}",
        f"- 视频原始帧率：{test['source_fps']:.2f} FPS",
        f"- 固定测试片段：{test['start_seconds']:.2f}s ～ "
        f"{test['start_seconds'] + test['duration_seconds']:.2f}s",
        f"- 分析采样率：{test['analysis_fps']:.2f} FPS",
        "",
        "## 优化前后对比",
        "",
        "| 指标 | 优化前 | 优化后 |",
        "|---|---:|---:|",
        f"| 固定片段分析耗时 | {format_value(baseline.get('elapsed_seconds'))} s | {format_value(optimized.get('elapsed_seconds'))} s |",
        f"| 采样帧处理速度 | {format_value(baseline.get('sampled_fps'))} FPS | {format_value(optimized.get('sampled_fps'))} FPS |",
        f"| 原视频等效处理速度 | {format_value(baseline.get('source_equivalent_fps'))} FPS | {format_value(optimized.get('source_equivalent_fps'))} FPS |",
        f"| 相对实时倍速 | {format_value(baseline.get('realtime_factor'))}× | {format_value(optimized.get('realtime_factor'))}× |",
        f"| PyTorch峰值分配显存 | {format_value(baseline.get('torch_peak_allocated_mb'))} MB | {format_value(optimized.get('torch_peak_allocated_mb'))} MB |",
        f"| nvidia-smi整卡显存峰值 | {format_value(baseline.get('nvidia_smi_peak_used_mb'))} MB | {format_value(optimized.get('nvidia_smi_peak_used_mb'))} MB |",
        "",
        "## 优化效果",
        "",
        f"- 处理速度提升：{format_value(speedup)}×",
        f"- 分析耗时降低：{format_value(elapsed_reduction)}%",
        "",
        "## 测试口径说明",
        "",
        "- 两种模式使用完全相同的视频片段、起点、置信度阈值和采样频率。",
        "- 正式计时不包含模型加载和模型预热。",
        "- 正式计时包含视频解码、YOLO检测、行人裁剪和属性识别。",
        "- 优化前采用逐帧检测和逐人属性识别；优化后采用多帧检测批处理和多人属性批处理。",
        "- `采样帧处理速度`表示实际送入模型的帧数/秒；`原视频等效处理速度`按测试片段覆盖的原始帧数折算。",
        "- `相对实时倍速 = 测试视频时长 / 分析耗时`，大于1表示快于实时。",
        "- PyTorch峰值仅统计当前进程张量分配；nvidia-smi峰值包含该GPU上的其他进程。",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    if args.duration <= 0 or args.analysis_fps <= 0:
        raise ValueError("--duration 和 --analysis-fps 必须大于0")
    if args.detection_batch <= 0 or args.attr_batch <= 0 or args.repeats <= 0:
        raise ValueError("批大小和重复次数必须大于0")

    video_path = str(Path(args.video).expanduser().resolve())
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"测试视频不存在：{video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开测试视频：{video_path}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    video_duration = frame_count / source_fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    actual_duration = min(args.duration, video_duration - args.start)
    if actual_duration <= 0:
        raise ValueError("测试时间范围不在视频时长内")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU（未检测到CUDA显卡）"
    )
    print(f"设备：{gpu_name}")
    print(f"视频：{video_path}")
    print(f"测试片段：{args.start:.1f}s ～ {args.start + actual_duration:.1f}s")
    print("加载模型...")

    yolo_model = YOLO(YOLO_MODEL_PATH)
    attr_model = get_model().to(device)
    attr_model.load_state_dict(torch.load(ATTR_MODEL_SAVE_PATH, map_location=device))
    attr_model.eval()
    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ]
    )
    warm_up(video_path, yolo_model, attr_model, transform, device)

    modes = (
        ["baseline", "optimized"]
        if args.modes == "both"
        else [args.modes]
    )
    runs: list[RunMetrics] = []
    for mode in modes:
        display_name = "优化前" if mode == "baseline" else "优化后"
        for repeat in range(1, args.repeats + 1):
            print(f"\n开始测试：{display_name}（第 {repeat}/{args.repeats} 次）")
            metrics = benchmark_once(
                mode=mode,
                repeat=repeat,
                video_path=video_path,
                start_seconds=args.start,
                duration_seconds=actual_duration,
                analysis_fps=args.analysis_fps,
                detection_batch=args.detection_batch,
                attr_batch=args.attr_batch,
                yolo_model=yolo_model,
                attr_model=attr_model,
                transform=transform,
                device=device,
            )
            runs.append(metrics)
            print(
                f"完成：{metrics.elapsed_seconds:.2f}s，"
                f"{metrics.sampled_fps:.2f}采样FPS，"
                f"{metrics.realtime_factor:.2f}×实时，"
                f"PyTorch峰值显存={format_value(metrics.torch_peak_allocated_mb)} MB"
            )

    summary = {mode: average_metrics(runs, mode) for mode in modes}
    comparison: dict[str, float | None] = {
        "speedup": None,
        "elapsed_reduction_percent": None,
    }
    if summary.get("baseline") and summary.get("optimized"):
        before = summary["baseline"]["elapsed_seconds"]
        after = summary["optimized"]["elapsed_seconds"]
        comparison["speedup"] = round(before / after, 4)
        comparison["elapsed_reduction_percent"] = round(
            (before - after) / before * 100, 4
        )

    data: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": {
            "gpu_name": gpu_name,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda or "N/A",
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "test_config": {
            "video": video_path,
            "video_total_seconds": round(video_duration, 4),
            "width": width,
            "height": height,
            "source_fps": round(source_fps, 4),
            "start_seconds": args.start,
            "duration_seconds": actual_duration,
            "analysis_fps": args.analysis_fps,
            "detection_batch": args.detection_batch,
            "attr_batch": args.attr_batch,
            "confidence_threshold": CONF_THRESHOLD,
            "yolo_model": YOLO_MODEL_PATH,
            "attribute_model": ATTR_MODEL_SAVE_PATH,
            "repeats": args.repeats,
        },
        "runs": [asdict(run) for run in runs],
        "summary": summary,
        "comparison": comparison,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_results.json"
    report_path = output_dir / "benchmark_report.md"
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(build_markdown(data), encoding="utf-8")

    print("\n测试完成")
    print(f"JSON结果：{json_path.resolve()}")
    print(f"Markdown报告：{report_path.resolve()}")
    if comparison["speedup"] is not None:
        print(
            f"优化后速度提升 {comparison['speedup']:.2f}×，"
            f"耗时降低 {comparison['elapsed_reduction_percent']:.2f}%"
        )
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
