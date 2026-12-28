"""Tests for the lazy-loading WoW visual & decision review workbench."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
import threading
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from tests.test_wow_leveler import _make_v2_frame
from tests.test_wow_visual_generalization import _render_corridor_scene
from tools.wow_review_workbench import build_dataset, make_handler


@pytest.fixture
def review_root(tmp_path):
    """Isolate review data from local session logs and existing user feedback."""
    logs = tmp_path / "logs"
    frames = logs / "real_videos" / "games" / "wow_classic" / "frames"
    frames.mkdir(parents=True)
    pair = _render_corridor_scene("elwynn_forest", "open_road")
    for suffix in ("after", "before"):
        assert cv2.imwrite(str(logs / f"wow-awakening-complete-{suffix}.png"), pair)
        pair[10:20, 10:20] = 0
    wall = _render_corridor_scene("barrens_desert", "dead_end")
    assert cv2.imwrite(str(logs / "wow-chapel-wall.png"), wall)
    for i, layout in enumerate(("wall_left_gap_right", "open_road")):
        frame = _render_corridor_scene("dun_morogh_snow", layout)
        assert cv2.imwrite(str(frames / f"{i}.jpg"), frame)
    turnin = logs / "wow-turnin-shots" / "session"
    turnin.mkdir(parents=True)
    shot = _render_corridor_scene("elwynn_forest", "wall_right_gap_left", h=960)
    shot[:40] = _make_v2_frame(x=30.2, y=67.2)[:40]
    assert cv2.imwrite(str(turnin / "road-01-30.20-67.20.png"), shot)
    return tmp_path


def test_review_workbench_pagination_lazy_images_and_atomic_feedback(tmp_path, review_root):
    fb_path = tmp_path / "wow-review-feedback.json"
    ds = build_dataset(review_root, feedback_path=fb_path, max_raw=8)
    assert len(ds.items) >= 1

    # 1. Paginated list returns lightweight metadata only (no base64/binary image data)
    page1 = ds.query_list(category="all", page=1, page_size=3)
    assert page1["page"] == 1
    assert len(page1["items"]) <= 3
    assert len(json.dumps(page1, ensure_ascii=False)) < 12000
    for row in page1["items"]:
        assert "image_abs" not in row
        assert "base64" not in json.dumps(row)

    first_id = page1["items"][0]["id"]

    # 2. Lazy image rendering: raw JPEG, overlay JPEG, minimap PNG
    raw_jpg = ds.get_image_bytes(first_id, view="raw", max_w=640)
    ov_jpg = ds.get_image_bytes(first_id, view="overlay", max_w=640)
    mini_png = ds.get_image_bytes(first_id, view="minimap")
    assert raw_jpg is not None and raw_jpg[:2] == b"\xff\xd8"
    assert ov_jpg is not None and ov_jpg[:2] == b"\xff\xd8"
    assert mini_png is not None and mini_png[:4] == b"\x89PNG"
    decoded = cv2.imdecode(np.frombuffer(raw_jpg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape[1] <= 640

    # 3. Atomic feedback persistence, status filtering, reload & Markdown export
    saved = ds.save_feedback(
        first_id,
        {
            "status": "fix",
            "tags": ["这里不应避障", "命令方向不对"],
            "comment": "右前方是开阔草坡，应该向右偏 30 度绕开",
            "expected_action": "RIGHT 30deg",
        },
    )
    assert saved["status"] == "fix" and fb_path.is_file()
    persisted = json.loads(fb_path.read_text(encoding="utf-8"))
    assert persisted["counts"]["fix"] == 1
    assert persisted["items"][first_id]["comment"] == "右前方是开阔草坡，应该向右偏 30 度绕开"

    only_fix = ds.query_list(category="all", status="fix", page=1, page_size=10)
    assert [x["id"] for x in only_fix["items"]] == [first_id]

    md = ds.export_markdown()
    assert first_id in md and "这里不应避障" in md and "RIGHT 30deg" in md

    # Reload into fresh dataset preserves saved feedback
    ds2 = build_dataset(review_root, feedback_path=fb_path, max_raw=8)
    assert ds2.get_item(first_id)["review"]["status"] == "fix"


def test_review_workbench_http_endpoints(tmp_path, review_root):
    fb_path = tmp_path / "feedback.json"
    ds = build_dataset(review_root, feedback_path=fb_path, max_raw=4)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ds))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urlopen(f"{base}/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert r.status == 200 and "WoW 逐帧审核台" in html

        with urlopen(f"{base}/api/meta", timeout=5) as r:
            meta = json.loads(r.read().decode("utf-8"))
            assert meta["reviews"]["total"] == len(ds.items)

        with urlopen(f"{base}/api/list?category=all&page=1&page_size=2", timeout=5) as r:
            lst = json.loads(r.read().decode("utf-8"))
            assert len(lst["items"]) == min(2, len(ds.items))
            item_id = lst["items"][0]["id"]

        with urlopen(f"{base}/api/item/{item_id}", timeout=5) as r:
            detail = json.loads(r.read().decode("utf-8"))
            assert detail["id"] == item_id and "old_decision" in detail and "new_decision" in detail

        with urlopen(f"{base}/api/image/{item_id}?view=overlay&w=640", timeout=5) as r:
            assert r.status == 200 and r.headers["Content-Type"] == "image/jpeg"
            assert r.read()[:2] == b"\xff\xd8"

        req = Request(
            f"{base}/api/review/{item_id}",
            data=json.dumps({"status": "approve", "comment": "判定正确"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=5) as r:
            post_res = json.loads(r.read().decode("utf-8"))
            assert post_res["ok"] and post_res["meta"]["reviews"]["approve"] == 1

        with urlopen(f"{base}/api/export?format=md", timeout=5) as r:
            assert "判定正确" in r.read().decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()


def test_review_workbench_ingests_historical_logs_and_biomes_lazily(tmp_path, review_root):
    fb_path = tmp_path / "feedback_multi.json"
    ds = build_dataset(review_root, feedback_path=fb_path, max_raw=6)
    cats = ds.summary_counts()["categories"]
    assert cats["logs_history"] >= 2
    assert cats["video_biomes"] >= 2

    # Historical & biome items start un-analyzed (zero eager image decoding)
    hist_list = ds.query_list(category="logs_history", page=1, page_size=5)["items"]
    assert hist_list
    hid = hist_list[0]["id"]
    assert ds.by_id[hid]["_deep_done"] is False

    # Accessing item triggers lazy OpenCV analysis & overlay/minimap rendering
    detail = ds.get_item(hid)
    assert detail is not None
    assert ds.by_id[hid]["_deep_done"] is True
    assert detail["new_vision"]["cv_scan"]["valid"] is True
    assert detail["new_decision"]["available"] is True

    ov = ds.get_image_bytes(hid, view="overlay", max_w=640)
    assert ov is not None and ov[:2] == b"\xff\xd8"

    # Turn-in shot with VisorField lamps runs live CleanBot dry-run cleanly
    ti_items = [x for x in ds.items if x["source"] == "turnin_shots"]
    assert ti_items
    tdetail = ds.get_item(ti_items[0]["id"])
    assert tdetail is not None and tdetail["new_vision"]["cv_scan"]["valid"] is True
    assert tdetail["new_decision"]["available"] is True

    # Multi-biome video frame lazy analysis
    vb_list = ds.query_list(category="video_biomes", page=1, page_size=5)["items"]
    assert vb_list
    vid = vb_list[0]["id"]
    vdetail = ds.get_item(vid)
    assert vdetail is not None and vdetail["new_vision"]["cv_scan"]["valid"] is True
    vov = ds.get_image_bytes(vid, view="overlay", max_w=640)
    assert vov is not None and vov[:2] == b"\xff\xd8"


def test_review_workbench_perceptual_dedup_folds_pairs_and_protects_reviewed(tmp_path, review_root):
    fb_path = tmp_path / "feedback_dedup.json"
    cache_path = tmp_path / "sig_cache.npz"

    # Without dedup, awakening-complete-after (lh_001) & -before (lh_002) both appear
    ds_raw = build_dataset(review_root, feedback_path=fb_path, max_raw=6, dedup=False)
    raw_hist_ids = [x["id"] for x in ds_raw.items if x["source"] == "logs_history"]
    assert "lh_001" in raw_hist_ids and "lh_002" in raw_hist_ids

    # With dedup enabled, near-identical -before/-after pairs are folded cleanly
    ds_dedup = build_dataset(review_root, feedback_path=fb_path, max_raw=6, dedup=True, sig_cache_path=cache_path)
    assert ds_dedup.dedup_stats is not None
    assert ds_dedup.dedup_stats["dropped_total"] >= 1
    assert len(ds_dedup.items) < len(ds_raw.items)
    # Specifically, lh_002 (awakening-complete-before) should fold into lh_001 (awakening-complete-after)
    assert "lh_001" in ds_dedup.by_id and "lh_002" not in ds_dedup.by_id

    # If user already reviewed lh_002, dedup MUST preserve lh_002 and keep its exact ID
    ds_raw.save_feedback("lh_002", {"status": "fix", "comment": "保留已审核记录"})
    ds_prot = build_dataset(review_root, feedback_path=fb_path, max_raw=6, dedup=True, sig_cache_path=cache_path)
    assert "lh_002" in ds_prot.by_id
    assert ds_prot.get_item("lh_002")["review"]["comment"] == "保留已审核记录"


