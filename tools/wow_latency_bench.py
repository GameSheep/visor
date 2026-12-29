"""Offline PC loop benchmark. Use python -m tools.wow_latency_bench.

Feed repeatable BGRA frames at a fixed virtual cadence. Measure actual host
wall/CPU time separately. No desktop pixels, hardware input or real sleeps.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from scripts import wow_bot as runner
from tests.test_wow_leveler import _encode_bits as bits, _paint_row
from tests.test_wow_repair_camp import camp
from tests.test_wow_visual_generalization import BIOME_SKINS, _render_corridor_scene
from visor.agent.capture import MsseCapture
from visor.games.status_lamps import encode_compact_v3_rows


def frames():
    _, _, template = camp()
    scenes = [_render_corridor_scene(skin, layout, h=960) for skin, layout in
              zip(BIOME_SKINS, ("open_road", "wall_left_gap_right", "dead_end", "wall_right_gap_left"))]
    for i in range(24):
        image = scenes[i // 6].copy()
        image[:240, -245:] = template[:240, -245:]
        image[:240, :550] = (42, 55, 45)
        combat = 6 <= i < 12
        flags = [False] * 29
        flags[0] = flags[11] = True
        flags[1] = flags[12] = flags[25] = combat
        flags[15] = bool(i % 2)
        flags[17] = flags[24] = i in (20, 21)
        stats = bits(4, 6) + bits(30, 7) + bits(85, 7) + bits(3, 6) + [False] * 10
        stats[26], stats[27], stats[28] = i == 14, i == 15, combat
        rows = [
            flags, bits(32560, 16) + bits(1468+i, 12) + bits(2795, 12),
            bits(95, 7) + bits(65, 7) + bits(3, 5), stats,
            bits(173, 8) + bits(12, 4), bits(198, 16),
            bits(165, 8) + bits(8, 8), bits(212, 46),
            bits(176, 8) + bits(5, 6) + bits(2, 4) + [False] * 6,
            bits(178, 32), bits(179, 8) + bits(3, 6) + bits(9, 7) + [False, True, False],
            bits(181, 16), bits(182, 8) + bits(i, 8) + bits(0, 16), bits(183, 32),
        ]
        if combat:
            image[310:320, 590:698] = (12, 15, 219)
        if i % 2:
            for y, row in zip((3, 12), encode_compact_v3_rows(rows)):
                image[y:y+6, 598:1012] = np.repeat(np.uint8(row), 6, axis=0)
        else:
            for n, row in enumerate(rows):
                _paint_row(image, 20 + n * 15, row)
        yield cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)


def replay(images, folder, debug=True):
    bot, _, _ = camp()
    desktop = SimpleNamespace(physical_pixels=lambda: None, foreground_exe=lambda: "WoW.exe",
                              user=SimpleNamespace(GetAsyncKeyState=lambda _: 0))
    capture = object.__new__(MsseCapture)
    capture._bbox = {}
    capture._sct = SimpleNamespace(grab=lambda _: images[index])
    decode = runner.decode_lamp_frame
    samples, commands, states = [], [], []
    index = -1

    def active():
        nonlocal index
        index += 1
        return index < len(images)

    def grab():
        t = time.perf_counter()
        frame = capture.grab()
        end = time.perf_counter()
        samples.append(dict(start=t, grabbed=end, capture_ms=(end-t)*1000))
        return frame

    def read(*args, **kwargs):
        start = time.perf_counter()
        snap = decode(*args, **kwargs)
        samples[-1]["decode_ms"] = (time.perf_counter()-start)*1000
        assert snap and snap.v2_ready and snap.quest_key == 9
        assert (snap.combat, snap.player_dead, snap.player_ghost) == (6 <= index < 12, index == 14, index == 15)
        return snap

    def send(cmd):
        dispatched = time.perf_counter()
        samples[-1].setdefault("to_input_ms", (dispatched-samples[-1]["start"])*1000)
        samples[-1].setdefault("after_capture_ms", (dispatched-samples[-1]["grabbed"])*1000)
        commands.append([index, cmd.model_dump(exclude_defaults=True)])
        return True

    game = SimpleNamespace(active=active, output=SimpleNamespace(action_gate=None, execute=send),
                           capture=SimpleNamespace(grab=grab), emit=send, region=(0, 0, 1280, 960),
                           stop_report=None, stop_reason="F12", close=lambda: True)
    log = runner._JsonlLog(folder / "log.jsonl")
    recorder = runner._DebugFrameRecorder(folder / "frames" if debug else None)
    args = runner.build_parser().parse_args(["--mode", "quest"])
    clock = SimpleNamespace(monotonic=lambda: 100.0+index*.25, sleep=lambda _: None)
    try:
        with (patch("visor.executor.windows_local.Desktop", lambda: desktop),
              patch("visor.games.foreground.ForegroundGame", lambda *_: game),
              patch.object(runner, "_dump_strip", lambda *_: None),
              patch.object(runner, "decode_lamp_frame", read),
              patch.object(runner, "time", clock), redirect_stdout(io.StringIO())):
            wall, cpu = time.perf_counter(), time.process_time()
            status = runner._run_pc(args, bot, log, recorder)
            cpu, wall = time.process_time()-cpu, time.perf_counter()-wall
            assert status == 0 and len(samples) == len(images)
    finally:
        log.close()
    for line in (folder / "log.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        if row["event"] == "step":
            states.append(row["state"])
    assert len(states) == len(images) and commands
    return samples, cpu, wall, dict(states=states, commands=commands)


def measure(rounds, debug):
    images = list(frames())
    samples, cpu, wall, traces = [], 0., 0., []
    for run in range(rounds+1):
        random.seed(1)
        with tempfile.TemporaryDirectory() as folder:
            rows, cost, elapsed, trace = replay(images, Path(folder), debug)
        if run:
            samples.extend(rows)
            cpu += cost
            wall += elapsed
            traces.append(trace)
    metrics = {}
    for key in ("capture_ms", "decode_ms", "after_capture_ms", "to_input_ms"):
        values = [s[key] for s in samples if key in s]
        metrics[key] = dict(n=len(values), **{
            f"p{p}": round(float(np.percentile(values, p)), 3) for p in (50, 95, 99)})
    return dict(threads=cv2.getNumThreads(), frames=len(samples), debug=debug,
                cpu_ms_per_frame=round(cpu*1000/len(samples), 3),
                wall_ms_per_frame=round(wall*1000/len(samples), 3), **metrics, traces=traces,
                samples=[{k: round(v, 6) for k, v in s.items() if k.endswith("_ms")} for s in samples])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, help="0 keeps the OpenCV environment default")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--no-debug", action="store_true")
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    threads = opts.threads
    if threads is None:
        threads = getattr(runner.build_parser().parse_args([]), "opencv_threads", 0)
    if threads < 0:
        parser.error("threads must be non-negative")
    if threads:
        cv2.setNumThreads(threads)
    if opts.rounds < 1:
        parser.error("rounds must be positive")
    result = measure(opts.rounds, not opts.no_debug)
    if opts.out:
        opts.out.write_text(json.dumps(result, indent=2), encoding="utf8")
    result.pop("traces")
    result.pop("samples")
    print(json.dumps(result))
