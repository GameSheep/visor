"""Collect + download leveling-phase WoW videos from Bilibili for vision regression testing.

Usage:
    python -X utf8 tools/wow_fetch_leveling_videos.py search --out logs/online_videos/catalog_candidates.json
    python -X utf8 tools/wow_fetch_leveling_videos.py download --need 86 --dest logs/online_videos/leveling_batch4
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request

UA_POOL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
]

# Vanilla / classic-era leveling keywords (Chinese Bilibili ecosystem)
KEYWORDS = [
    "魔兽世界 怀旧服 升级 实况",
    "魔兽世界 怀旧服 练级 实况",
    "魔兽世界 怀旧服 任务 实况",
    "魔兽世界 怀旧服 1-60 升级",
    "魔兽世界 经典旧世 升级",
    "魔兽世界 经典旧世 练级",
    "魔兽世界 60级 升级 实况",
    "魔兽世界 60年代 练级",
    "魔兽世界 1.12 升级",
    "魔兽世界 怀旧服 打怪 升级",
    "魔兽世界 怀旧服 刷怪 练级",
    "魔兽世界 乌龟服 升级",
    "魔兽世界 乌龟服 练级",
    "魔兽世界 硬核 升级 实况",
    "魔兽世界 怀旧服 战士 升级",
    "魔兽世界 怀旧服 法师 升级",
    "魔兽世界 怀旧服 猎人 升级",
    "魔兽世界 怀旧服 盗贼 升级",
    "魔兽世界 怀旧服 牧师 升级",
    "魔兽世界 怀旧服 术士 升级",
    "魔兽世界 怀旧服 萨满 升级",
    "魔兽世界 怀旧服 德鲁伊 升级",
    "魔兽世界 怀旧服 圣骑士 升级",
    "魔兽世界 怀旧服 联盟 升级 实况",
    "魔兽世界 怀旧服 部落 升级 实况",
    "魔兽世界 怀旧服 新手 升级",
    "魔兽世界 怀旧服 任务流程",
    "魔兽世界 怀旧服 艾尔文森林",
    "魔兽世界 怀旧服 西部荒野",
    "魔兽世界 怀旧服 赤脊山",
    "魔兽世界 怀旧服 暮色森林",
    "魔兽世界 怀旧服 湿地",
    "魔兽世界 怀旧服 洛克莫丹",
    "魔兽世界 怀旧服 丹莫罗",
    "魔兽世界 怀旧服 黑海岸",
    "魔兽世界 怀旧服 灰谷",
    "魔兽世界 怀旧服 石爪山",
    "魔兽世界 怀旧服 贫瘠之地",
    "魔兽世界 怀旧服 杜隆塔尔",
    "魔兽世界 怀旧服 莫高雷",
    "魔兽世界 怀旧服 银松森林",
    "魔兽世界 怀旧服 提瑞斯法",
    "魔兽世界 怀旧服 希尔斯布莱德",
    "魔兽世界 怀旧服 阿拉希高地",
    "魔兽世界 怀旧服 荆棘谷",
    "魔兽世界 怀旧服 凄凉之地",
    "魔兽世界 怀旧服 荒芜之地",
    "魔兽世界 怀旧服 尘泥沼泽",
    "魔兽世界 怀旧服 千针石林",
    "魔兽世界 怀旧服 塔纳利斯",
    "魔兽世界 怀旧服 菲拉斯",
    "魔兽世界 怀旧服 辛特兰",
    "魔兽世界 怀旧服 灼热峡谷",
    "魔兽世界 怀旧服 安戈洛",
    "魔兽世界 怀旧服 费伍德",
    "魔兽世界 怀旧服 冬泉谷",
    "魔兽世界 怀旧服 东瘟疫之地",
    "魔兽世界 怀旧服 西瘟疫之地",
    "魔兽世界 怀旧服 燃烧平原",
    "魔兽世界 经典旧世 任务 升级 视频",
    "魔兽世界 60版本 升级 录像",
]


def _parse_duration(s: str | int | float) -> int:
    if isinstance(s, (int, float)):
        return int(s)
    s = str(s or "").strip()
    if not s:
        return 0
    parts = s.split(":")
    total = 0
    for p in parts:
        try:
            total = total * 60 + int(p)
        except ValueError:
            return 0
    return total


class BiliClient:
    def __init__(self) -> None:
        self.ua = random.choice(UA_POOL)
        self.cj = http.cookiejar.CookieJar()
        self.op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cj))
        self._warm()

    def _warm(self) -> None:
        try:
            self.op.open(
                urllib.request.Request("https://www.bilibili.com/", headers={"User-Agent": self.ua}),
                timeout=15,
            ).read(200)
        except Exception:
            pass

    def search(self, keyword: str, page: int = 1, retries: int = 4) -> list[dict]:
        for attempt in range(retries):
            q = urllib.parse.quote(keyword)
            url = (
                "https://api.bilibili.com/x/web-interface/search/type?"
                f"search_type=video&keyword={q}&page={page}"
            )
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": self.ua,
                        "Referer": "https://search.bilibili.com/",
                        "Accept": "application/json, text/plain, */*",
                    },
                )
                with self.op.open(req, timeout=20) as r:
                    data = json.loads(r.read().decode("utf-8"))
                if data.get("code") == 0:
                    return data.get("data", {}).get("result") or []
                print(f"    search code={data.get('code')} msg={data.get('message')}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"    search retry {attempt+1}/{retries}: {type(e).__name__}: {e}", flush=True)
            time.sleep(4.0 + attempt * 4.0 + random.random() * 2.0)
            if attempt == 2:
                self.ua = random.choice(UA_POOL)
                self.cj = http.cookiejar.CookieJar()
                self.op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cj))
                self._warm()
        return []


def cmd_search(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict] = {}
    if out_path.is_file():
        for it in json.loads(out_path.read_text(encoding="utf-8")).get("items", []):
            existing[it["bvid"]] = it

    client = BiliClient()
    keywords = KEYWORDS
    if args.keywords:
        keywords = [k.strip() for k in args.keywords.split("|") if k.strip()]
    max_pages = max(1, args.pages)
    for ki, kw in enumerate(keywords):
        if args.max_keywords and ki >= args.max_keywords:
            break
        for page in range(1, max_pages + 1):
            res = client.search(kw, page=page)
            new_cnt = 0
            for it in res:
                bvid = it.get("bvid") or ""
                if not bvid or not bvid.startswith("BV"):
                    continue
                title = re.sub(r"<[^>]+>", "", it.get("title", "") or "")
                dur = _parse_duration(it.get("duration", "0"))
                rec = {
                    "bvid": bvid,
                    "title": title,
                    "author": it.get("author", ""),
                    "duration_s": dur,
                    "play": it.get("play", 0),
                    "pubdate": it.get("pubdate", 0),
                    "desc": re.sub(r"<[^>]+>", "", it.get("description", "") or "")[:180],
                    "keyword": kw if bvid not in existing else existing[bvid].get("keyword", kw),
                    "url": f"https://www.bilibili.com/video/{bvid}",
                }
                if bvid not in existing:
                    existing[bvid] = rec
                    new_cnt += 1
                else:
                    # Upgrade metadata if newer record has more info
                    if not existing[bvid].get("duration_s") and dur:
                        existing[bvid]["duration_s"] = dur
                    if not existing[bvid].get("title") and title:
                        existing[bvid]["title"] = title
            print(
                f"[{ki+1}/{len(keywords)}] {kw} p{page}: {len(res)} results, +{new_cnt} new (total {len(existing)})",
                flush=True,
            )
            if not res:
                break
            time.sleep(args.interval + random.random() * 1.5)

    items = sorted(existing.values(), key=lambda r: (-int(r.get("play") or 0), -int(r.get("duration_s") or 0)))
    out_path.write_text(
        json.dumps({"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "count": len(items), "items": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {len(items)} candidates -> {out_path}", flush=True)
    return 0


def _slugify(text: str, maxlen: int = 28) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", text).strip("_")
    return text[:maxlen] or "video"


def _is_leveling_relevant(it: dict) -> tuple[bool, str]:
    title = (it.get("title") or "") + " " + (it.get("desc") or "")
    dur = int(it.get("duration_s") or 0)
    if dur < 90:
        return False, "too_short"
    # Must look like WoW (avoid unrelated games that happen to mention 升级)
    if not re.search(r"魔兽|wow|world of warcraft|艾泽拉斯|怀旧服|经典旧世|乌龟服", title, re.I):
        return False, "not_wow"
    # Exclude explicitly unrelated expansions / other games / news / guides without gameplay
    bad = [
        "魔兽争霸", "炉石", "暗黑", "无尽", "无限", "plus探索", "探索赛季", "TBC", "燃烧的远征",
        "WLK", "巫妖王", "大地的裂变", "熊猫人之谜", "军团再临", "争霸艾泽拉斯", "暗影国度", "巨龙时代",
        "地心之战", "11.0", "12.0", "正式服", "私服广告", "广告", "直播回放", "M+", "大秘境", "团本",
        "PvP", "竞技场", "攻略", "教学", "指南", "配装", "天赋推荐", "插件", "WA", "宏",
    ]
    for b in bad:
        if b.lower() in title.lower():
            return False, f"exclude:{b}"
    # Require leveling signal
    if not re.search(r"升级|练级|任务|1-60|1-20|1-30|1-40|1-50|1-10|新手|刷怪|野外|打怪|开荒|满级|升级路|升级流程|实况|录像|录制", title):
        return False, "no_level_signal"
    return True, "ok"


def cmd_download(args: argparse.Namespace) -> int:
    cat_path = Path(args.catalog)
    data = json.loads(cat_path.read_text(encoding="utf-8"))
    items: list[dict] = data.get("items", [])
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    state_path = Path(args.state)
    state: dict = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {"done": {}, "failed": {}}
    done: dict = state.setdefault("done", {})
    failed: dict = state.setdefault("failed", {})

    ytdlp = str(Path(".venv/Scripts/yt-dlp.exe").resolve())
    need = int(args.need)
    max_attempts = int(args.max_attempts)

    # Rank candidates: already have enough? else iterate
    candidates = []
    for it in items:
        bvid = it["bvid"]
        if bvid in done:
            continue
        if bvid in failed and not args.retry_failed:
            continue
        if it.get("manual_exclude"):
            continue
        ok, reason = _is_leveling_relevant(it)
        if not ok:
            continue
        candidates.append(it)

    # Prefer curated gameplay-likelihood rank_score when provided, else capped popularity
    candidates.sort(
        key=lambda r: (
            -float(r["rank_score"]) if r.get("rank_score") is not None else -min(int(r.get("play") or 0), 500000),
            int(r.get("duration_s") or 0),
        )
    )
    if args.shuffle:
        random.Random(args.seed).shuffle(candidates)

    # Load existing stems to avoid duplicate titles/sources
    existing_stems = {p.stem for p in dest.glob("*.mp4")}
    added_here = 0
    total_done = len([p for p in dest.glob("*.mp4")])

    # Optional sharding for parallel download workers (disjoint candidate sets)
    if args.shard_count > 1:
        shard_n = max(1, int(args.shard_count))
        shard_i = int(args.shard_index) % shard_n
        # deterministic split after ranking/shuffle
        ordered_idx = [i for i in range(len(candidates))]
        # apply shard over global catalog order instead of post-filter order for balance
        bvid_to_rank = {it["bvid"]: i for i, it in enumerate(items)}
        candidates = [it for it in candidates if (bvid_to_rank.get(it["bvid"], 0) % shard_n) == shard_i]

    for it in candidates:
        if added_here >= need:
            break
        bvid = it["bvid"]
        slug = f"lv_{bvid}"
        out_tpl = str(dest / f"{slug}.%(ext)s")
        target = dest / f"{slug}.mp4"
        if target.is_file() and target.stat().st_size > 500_000:
            # Verify existing file is a complete playable video (guard against interrupted past downloads)
            ok_existing = False
            try:
                p = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "stream=width,height:format=duration", "-of", "json", str(target)],
                    capture_output=True, text=True, timeout=20,
                )
                if p.returncode == 0:
                    meta = json.loads(p.stdout or "{}")
                    ex_dur = float((meta.get("format") or {}).get("duration") or 0)
                    ok_existing = ex_dur >= args.min_duration
            except Exception:
                ok_existing = False
            if ok_existing:
                done[bvid] = slug
                continue
            print(f"    removing invalid/truncated existing file {target.name}", flush=True)
            try:
                target.unlink()
            except OSError:
                pass
        print(f">>> [{total_done+1}] downloading {bvid} ({it.get('duration_s')}s, play={it.get('play')}): {it.get('title','')[:70]}", flush=True)
        cmd = [
            ytdlp,
            "--no-warnings",
            "--no-playlist",
            "-f", "bv*[height<=720]+ba/b[height<=720]/best[height<=720]/best",
            "--download-sections", args.section,
            "--force-keyframes-at-cuts",
            "--merge-output-format", "mp4",
            "--socket-timeout", "20",
            "--retries", "2",
            "-o", out_tpl,
            it["url"],
        ]
        t0 = time.time()
        env = os.environ.copy()
        import shutil

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            ff_dir = str(Path(ffmpeg_bin).parent)
            env["PATH"] = ff_dir + os.pathsep + env.get("PATH", "")
        # Ensure .venv/Scripts and ffmpeg dir are visible to yt-dlp child processes
        if ffmpeg_bin:
            cmd = cmd[:1] + ["--ffmpeg-location", str(Path(ffmpeg_bin).parent)] + cmd[1:]
        rc = -1
        out_s = err_s = ""
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            try:
                out_s, err_s = proc.communicate(timeout=args.timeout)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = -9
                # Kill entire process tree (yt-dlp + child ffmpeg) so no orphan keeps writing
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=20,
                )
                try:
                    out_s, err_s = proc.communicate(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                for f in dest.glob(f"{slug}.*"):
                    try:
                        f.unlink()
                    except OSError:
                        pass
        except Exception as e:  # noqa: BLE001
            rc = -2
            err_s = f"{type(e).__name__}: {e}"
        proc = type("P", (), {"stdout": out_s, "stderr": err_s})()
        dt = time.time() - t0
        if rc == 0 and target.is_file() and target.stat().st_size > 400_000:
            # verify duration & size with ffprobe
            dur = 0.0
            w = h = 0
            try:
                p = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "stream=width,height:format=duration", "-of", "json", str(target)],
                    capture_output=True, text=True, timeout=30,
                )
                if p.returncode == 0:
                    meta = json.loads(p.stdout)
                    dur = float(meta.get("format", {}).get("duration") or 0)
                    st = (meta.get("streams") or [{}])[0]
                    w, h = int(st.get("width") or 0), int(st.get("height") or 0)
            except Exception:
                pass
            if dur < args.min_duration or w < 640 or h < 360:
                print(f"    SKIP bad media dur={dur:.1f} {w}x{h}; removing", flush=True)
                try:
                    target.unlink()
                except OSError:
                    pass
                failed[bvid] = {"reason": f"bad_media dur={dur:.1f} {w}x{h}", "title": it.get("title")}
                continue
            done[bvid] = {
                "slug": slug,
                "bvid": bvid,
                "title": it.get("title", ""),
                "author": it.get("author", ""),
                "source_duration_s": it.get("duration_s"),
                "play": it.get("play"),
                "url": it.get("url"),
                "duration_s": round(dur, 2),
                "width": w,
                "height": h,
                "size_mb": round(target.stat().st_size / 1e6, 2),
                "section": args.section,
                "keyword": it.get("keyword", ""),
            }
            added_here += 1
            total_done = len(list(dest.glob("*.mp4")))
            print(f"    OK {slug}.mp4 {w}x{h} {dur:.1f}s {target.stat().st_size/1e6:.1f}MB in {dt:.0f}s (batch done={total_done})", flush=True)
        else:
            tail = ""
            if proc is not None:
                tail = ((proc.stderr or "") + " " + (proc.stdout or ""))[-400:].replace("\n", " ").replace("\r", " ")
            else:
                tail = "timeout"
            print(f"    FAIL rc={rc} ({dt:.0f}s): {tail[:200]}", flush=True)
            failed[bvid] = {"reason": f"rc={rc} {tail[:180]}", "title": it.get("title")}
            # cleanup partial files
            for f in dest.glob(f"{slug}.*"):
                try:
                    f.unlink()
                except OSError:
                    pass
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(args.download_interval + random.random())
    print(f"\nDONE batch: {len(list(dest.glob('*.mp4')))} mp4 in {dest}; catalog done={len(done)} failed={len(failed)}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("search")
    ps.add_argument("--out", default="logs/online_videos/catalog_candidates.json")
    ps.add_argument("--keywords", default="", help="override keywords separated by |")
    ps.add_argument("--pages", type=int, default=2)
    ps.add_argument("--max-keywords", type=int, default=0)
    ps.add_argument("--interval", type=float, default=2.5)
    ps.set_defaults(func=cmd_search)

    pd = sub.add_parser("download")
    pd.add_argument("--catalog", default="logs/online_videos/catalog_candidates.json")
    pd.add_argument("--dest", default="logs/online_videos/leveling_batch4")
    pd.add_argument("--state", default="logs/online_videos/leveling_batch4_catalog.json")
    pd.add_argument("--need", type=int, default=5)
    pd.add_argument("--max-attempts", type=int, default=200)
    pd.add_argument("--section", default="*25-120")
    pd.add_argument("--timeout", type=int, default=200)
    pd.add_argument("--min-duration", type=float, default=60.0)
    pd.add_argument("--retry-failed", action="store_true")
    pd.add_argument("--shuffle", action="store_true")
    pd.add_argument("--seed", type=int, default=20261218)
    pd.add_argument("--download-interval", type=float, default=1.5)
    pd.add_argument("--shard-count", type=int, default=1)
    pd.add_argument("--shard-index", type=int, default=0)
    pd.set_defaults(func=cmd_download)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
