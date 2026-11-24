"""性能基准 —— 用实测数据回答"压力大不大"（对话原话：opencv 压力大不大）。

测项：
  1. 检测器单帧耗时 @ 720p / 1080p / 1440p / 2160p（含降采样路径）
  2. JPEG 编码耗时（代理侧）/ 解码耗时（服务端侧）
  3. 端到端单帧预算（解码+检测+决策占位）
  4. 内存占用（进程 RSS 增量近似）

用法：
  .venv/Scripts/python scripts/benchmark.py            # 全部测项
  .venv/Scripts/python scripts/benchmark.py --runs 100 # 提高采样次数
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from autogame.config import VisionConfig, load_config  # noqa: E402
from autogame.sim.scene import SimWorld  # noqa: E402
from autogame.vision.detector import Detector  # noqa: E402


def bench(fn, runs: int, warmup: int = 5) -> dict:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "runs": runs,
        "mean_ms": round(statistics.mean(times), 3),
        "p95_ms": round(sorted(times)[int(len(times) * 0.95) - 1], 3),
        "min_ms": round(min(times), 3),
        "max_ms": round(max(times), 3),
        "fps_eq": round(1000 / statistics.mean(times), 1),
    }


def make_frame(w: int, h: int) -> np.ndarray:
    """生成带光柱/A框的基准帧（以 720p sim 世界为基底，按需放大）。"""
    world = SimWorld(width=1280, height=720, seed=1234)
    world.pillars.clear()
    from autogame.sim.scene import SimPillar

    world.pillars.append(SimPillar(160, 40, "gold"))
    world.pillars.append(SimPillar(-90, -60, "pink"))
    frame = world.render()
    if (w, h) != (1280, 720):
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
    return frame


def replay_rates(rates: list[int], slots: int, profile: str | None,
                 samples_dir: Path | None = None) -> None:
    """模拟游戏 PC 定时送入 JPEG；板端过载时取最新帧，分别统计丢帧和超期。"""
    from autogame.vision.imgio import imread_any
    from autogame.vision.pipeline import VisionPipeline

    cfg = load_config(ROOT / "config.yaml", profile=profile)
    frames = []
    sizes = set()
    directory = samples_dir if samples_dir is not None else ROOT / "assets/samples"
    if not directory.is_dir():
        raise ValueError(f"截图目录不存在：{directory}")
    pattern = "*" if samples_dir is not None else "real_*"
    for path in sorted(directory.glob(pattern)):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        image = imread_any(path)
        if image is None:
            raise ValueError(f"无法读取样本 {path}")
        if samples_dir is None:
            image = cv2.resize(image, (1280, 720))
        height, width = image.shape[:2]
        sizes.add((width, height))
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, cfg.capture.jpeg_quality])
        if not ok:
            raise RuntimeError(f"样本 JPEG 编码失败 {path}")
        frames.append(jpeg)
    if not frames:
        raise ValueError(f"{directory} 中没有可回放的 PNG 或 JPEG 截图")
    dimensions = ", ".join(f"{w}x{h}" for w, h in sorted(sizes))
    print(f"{platform.machine()}  OpenCV {cv2.__version__}  profile={profile or '默认'}  "
          f"{len(frames)} 张截图  {dimensions}  JPEG 质量 {cfg.capture.jpeg_quality}")
    for fps in rates:
        pipeline = VisionPipeline(cfg.vision)
        for jpeg in frames:
            pipeline.process(cv2.imdecode(jpeg, cv2.IMREAD_COLOR))
        start = time.perf_counter()
        slot = late = 0
        latency = []
        while slot < slots:
            delay = start + slot / fps - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            latest = int((time.perf_counter() - start) * fps)
            slot = min(slots - 1, max(slot, latest))
            jpeg = frames[slot % len(frames)]
            pipeline.process(cv2.imdecode(jpeg, cv2.IMREAD_COLOR))
            elapsed = time.perf_counter() - (start + slot / fps)
            latency.append(elapsed * 1000)
            late += elapsed > 1 / fps
            slot += 1
        print(f"{fps:2} FPS  已处理 {len(latency)}/{slots}  跳帧 {slots - len(latency)}  "
              f"超期 {late}  到帧至识别完成 P95 {np.percentile(latency, 95):.1f} ms")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--replay-fps", type=int, nargs="+", choices=range(1, 31),
                        metavar="FPS", help="用 720p 游戏截图测板端 JPEG 解码与识别")
    parser.add_argument("--profile", help="回放使用的游戏配置")
    parser.add_argument("--samples-dir", type=Path,
                        help="使用此目录的 PNG/JPEG 原尺寸截图，配合 --replay-fps")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs 必须为正数")
    if args.replay_fps:
        try:
            replay_rates(args.replay_fps, args.runs, args.profile, args.samples_dir)
        except ValueError as exc:
            parser.error(str(exc))
        return
    if args.profile or args.samples_dir is not None:
        parser.error("--profile 和 --samples-dir 配合 --replay-fps 使用")
    runs = args.runs

    # 用**部署配置**（含 A框模板/场景门）测，否则数字比现场好看：
    # 模板匹配是新增的真实成本，不能只测"没有模板的默认值"。
    try:
        cfg = load_config(str(Path(__file__).resolve().parent.parent / "config.yaml")).vision
        print(" 配置: config.yaml（含 A框模板/场景门）")
    except Exception as e:  # noqa: BLE001
        print(f" 配置: 默认值（config.yaml 加载失败: {e}）")
        cfg = VisionConfig()
    results: dict[str, dict] = {}

    print("=" * 70)
    print(" autogame 性能基准  (CPU:", os.cpu_count(), "cores )")
    print("=" * 70)

    # 1) 检测器单帧耗时（各分辨率）
    for (w, h) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)]:
        frame = make_frame(w, h)
        det = Detector(cfg)
        r = bench(lambda: det.process(frame), runs)
        results[f"detector_{w}x{h}"] = r
        print(f"检测器 @{w}x{h:<9} 平均 {r['mean_ms']:>7.2f} ms  p95 {r['p95_ms']:>7.2f} ms"
              f"  ≈{r['fps_eq']} fps")

    # 2) JPEG 编码（代理侧，2560x1440 实战常见）
    frame = make_frame(2560, 1440)
    for q in (60, 80, 90):
        r = bench(lambda q=q: cv2.imencode(".jpg", frame,
                                           [int(cv2.IMWRITE_JPEG_QUALITY), q]), runs)
        results[f"jpeg_encode_q{q}_1440p"] = r
        print(f"JPEG编码 q{q} @1440p     平均 {r['mean_ms']:>7.2f} ms"
              f"  ≈{r['fps_eq']} fps")

    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    jpeg = buf.tobytes()
    print(f"JPEG 体积 @1440p q80: {len(jpeg) / 1024:.0f} KB/帧"
          f" → 2fps 带宽 ≈ {len(jpeg) * 2 / 1024:.0f} KB/s")

    # 3) JPEG 解码（服务端侧）
    r = bench(lambda: cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), runs)
    results["jpeg_decode_1440p"] = r
    print(f"JPEG解码 @1440p          平均 {r['mean_ms']:>7.2f} ms  ≈{r['fps_eq']} fps")

    # 4) 端到端单帧预算（服务端：解码+检测，决策 <1ms）
    det = Detector(cfg)

    def e2e():
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        det.process(img)

    r = bench(e2e, runs)
    results["e2e_decode_detect_1440p"] = r
    print(f"端到端(解码+检测) @1440p 平均 {r['mean_ms']:>7.2f} ms"
          f"  → 1Hz 决策下 CPU 占用 ≈ {r['mean_ms'] / 1000 * 100:.1f}% 单核")

    # 5) 内存增量（处理 100 帧后的近似驻留）
    import tracemalloc

    tracemalloc.start()
    frame = make_frame(1920, 1080)
    det = Detector(cfg)
    for _ in range(100):
        det.process(frame)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results["memory_100frames_1080p"] = {
        "current_mb": round(current / 1024 / 1024, 2),
        "peak_mb": round(peak / 1024 / 1024, 2),
    }
    print(f"内存(100帧@1080p)        驻留 {current / 1024 / 1024:.1f} MB"
          f"  峰值 {peak / 1024 / 1024:.1f} MB")

    out = ROOT / "benchmark_result.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()
