"""Replay local WoW image corpora. No input backend or network access."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from visor.games.wow_classic.agent import WoWFieldAgent
from visor.games.wow_classic.perception import ScreenPerceptionExtractor
from visor.games.wow_classic.pixels import ScreenProfile
from visor.games.wow_classic.screen_runner import _AgentFrameHydrator
from visor.games.wow_classic.state import WorldSnapshot
from visor.games.wow_classic.tracker import tracker_entries
from visor.vision.ocr import TesseractOCR

cache = ROOT / ".scratch"
media = ROOT / "logs/real_videos/games/wow_classic"
outdoors = cache / "wow-vanilla-outdoors-1204"
archive = cache / "wow-archive-audit"
hidden = set("Westfall-1 Westfall-2 Loch_Modan-2 Duskwood-2 Duskwood-3 Tirisfal_Glades-1 Tirisfal_Glades-4 Barrens-1 Darkshore-4 Darkshore-5 Winterspring-1 Winterspring-4".split())


def balnir_profile(directory):
    spec = {"size": [1920, 1080], "templates": {}, "regions": {"offer_title": [25, 169, 242, 27]}}
    for name, index, box in (("hud", 1, (22, 18, 53, 53)), ("accept", 1, (32, 475, 48, 12)),
                             ("continue", 23, (44, 475, 60, 12))):
        frame = cv2.imread(str(media / "frames" / f"balnir_{index:03}.jpg"))
        x, y, w, h = box
        cv2.imwrite(str(directory / (name + ".png")), frame[y:y+h, x:x+w])
        spec["templates"][name] = {"file": name + ".png", "region": [x-3, y-3, w+6, h+6]}
    (directory / "profile.json").write_text(json.dumps(spec), encoding="utf8")
    return ScreenProfile(directory)


def main():
    files = sorted(p for p in media.glob("frames*/*") if p.suffix.lower() in {".jpg", ".png", ".jpeg"})
    files += [outdoors / row["file"] for row in json.loads((outdoors / "sources.json").read_text())]
    for d in (archive, cache / "wow-new-web-1204"):
        files += [d / (row[0] + ".jpg") for row in json.loads((d / "images.json").read_text())]
    files += sorted((cache / "wow-aux-112").glob("*.png"))
    cv2.setNumThreads(1)
    rows, seen = [], {}
    with TemporaryDirectory() as folder:
        base = ScreenProfile(outdoors / "navigation-profile")
        journey = ScreenProfile(archive / "journey-profile")
        balnir = balnir_profile(Path(folder))
        ocr = TesseractOCR("eng")
        for file in files:
            data = file.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            row = {"file": file.relative_to(ROOT).as_posix(), "sha256": digest}
            rows.append(row)
            if digest in seen:
                row["duplicate_of"] = seen[digest]
                continue
            seen[digest] = row["file"]
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            profile = base
            checks = {}
            if file.stem.startswith("human_journey_"):
                profile = journey
            if file.stem.startswith("balnir_"):
                profile = balnir
            extractor = ScreenPerceptionExtractor(profile, ocr if profile is balnir else None)
            snap, scaled, hits = extractor.extract(image, now=10)
            agent = WoWFieldAgent()
            _AgentFrameHydrator().hydrate(snap, scaled, hits, profile, ocr if profile is balnir else None, agent, "unknown", 10)
            decision = agent.step(snap, hits=hits)
            row.update(mode=snap.ui.screen_mode, decision=decision.reason, hits=sorted(hits),
                       proposed=decision.command.op if decision.command else None)
            if profile is balnir:
                i = int(file.stem.split("_")[-1])
                row["calibration_source"] = i in {1, 23}
                row["dialog_title_ocr"] = snap.client_meta.get("offer_title")
                expected = {1: "accept", 2: "accept", 23: "continue"}.get(i)
                checks["dialog_button"] = (decision.reason == expected if expected else
                                           not any(k in hits for k in ("accept", "finish", "continue")))
                if i == 23:
                    title = re.sub("[^a-z]", "", (row["dialog_title_ocr"] or "").lower())
                    checks["title"] = title == "thebalnirfarmstead"
                    # Fault injection: carry the actual OCR string into a simulated reward
                    # click, then show an intact log containing the correctly spelled title.
                    snap.client_meta["offer_title"] = row["dialog_title_ocr"]
                    probe = WoWFieldAgent()
                    post = WorldSnapshot(now=14)
                    post.ui.screen_mode = "world"
                    post.ui.hud_visible = True
                    post.self_state.in_combat = False
                    post.quest_bag.quest_log_opened = True
                    post.quest_bag.quests = tracker_entries({
                        "title:1": "The Balnir Farmstead", "objective:1:1": "Snapdragons 1/1"
                    })
                    post.client_meta["complete_log"] = True
                    post.now = 8
                    probe.step(post)
                    click = probe.step(snap, hits={"finish": (64, 481)})
                    if click.command:
                        probe.action_sent(click, 10)
                    row["simulated_finish_reason"] = click.reason
                    row["simulated_finish_clicked"] = click.command is not None
                    post.now = 14
                    outcome = probe.step(post)
                    row["simulated_finish_then_intact_log"] = outcome.reason
                    checks["no_false_completion_after_ocr_error_simulated"] = (
                        click.command is None and probe.session.pending_turnin_quest is None
                        and outcome.reason != "turnin_verified"
                    ) if not checks["title"] else outcome.reason != "turnin_verified"
            elif profile is journey:
                i = int(file.stem.split("_")[-1])
                row["calibration_source"] = i in {1, 2}
                expected = "world_map" if i in {2, 4, 7, 15} else "world"
                checks["screen_mode"] = snap.ui.screen_mode == expected
            elif file.parent == outdoors:
                checks["hud_visibility"] = snap.ui.hud_visible == (file.stem not in hidden)
                checks["not_full_map"] = snap.ui.screen_mode != "world_map"
            # A separate pending delivery protects against interpreting unrelated frames as success.
            agent = WoWFieldAgent()
            agent.session.mark_turnin_clicked("The Balnir Farmstead")
            agent.step(snap, hits=hits)
            checks["pending_retained"] = agent.session.pending_turnin_quest == "The Balnir Farmstead"
            row["checks"] = checks
    counts = {k: dict(Counter(r["checks"][k] for r in rows if k in r.get("checks", {})))
              for k in sorted({k for r in rows for k in r.get("checks", {})})}
    report = {"files": len(files), "unique_sha256": len(seen), "checks": counts, "images": rows}
    output = ROOT / "logs/wow-image-audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(len(files),len(seen),counts)
    for row in rows:
        if False in row.get("checks", {}).values():
            print(row["file"], row["mode"], row["decision"], row.get("dialog_title_ocr"), row["checks"])


if __name__ == "__main__":
    main()
