"""Calibrated recognition on ordinary client pixels; coordinates are at reference size."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from visor.protocol import Command

from .vision import candidates, locate_classic_hud


class ScreenProfile:
    def __init__(
        self,
        directory,
        *,
        allow_empty: bool = False,
        default_size: tuple[int, int] = (800, 450),
    ):
        self.root = Path(directory)
        spec_path = self.root / "profile.json"
        if spec_path.exists():
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
        elif allow_empty:
            spec = {
                "size": [int(default_size[0]), int(default_size[1])],
                "ui_style": "custom",
                "regions": {},
                "templates": {},
                "bar_styles": {},
                "field": {},
            }
        else:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
        self._spec = spec
        self.field_config = spec.get("field", {})
        self.ui_style = str(spec.get("ui_style", "stock") or "stock")
        self.bar_styles = dict(spec.get("bar_styles", {}) or {})
        self.size = tuple(spec["size"])
        self.regions = dict(spec.get("regions", {}) or {})
        self.templates = {}
        for name, entry in (spec.get("templates") or {}).items():
            image = cv2.imdecode(
                np.fromfile(self.root / entry["file"], dtype=np.uint8),
                cv2.IMREAD_GRAYSCALE,
            )
            if image is None or image.std() < 6:
                raise ValueError(f"模板缺少可辨识图案：{name}")
            self.templates[name] = (image, entry["region"])
        if not allow_empty and "hud" not in self.templates:
            raise ValueError("需要角色头像或游戏 HUD 的校准模板")
        self._rebuild_hud_scales()

    def _rebuild_hud_scales(self) -> None:
        self.hud_scales = {
            name: [cv2.resize(template, None, fx=k, fy=k) for k in (0.95, 1.05)]
            for name, (template, _) in self.templates.items()
            if (name == "hud" or name.startswith("hud:")) and min(template.shape) >= 12
        }

    def has_hud(self) -> bool:
        return "hud" in self.templates or any(
            name.startswith("hud:") for name in self.templates
        )

    def merge_compiled_layout(
        self, frame_bgr, layout, *, save: bool = True
    ) -> dict[str, int]:
        """Merge a VLM-compiled UI layout into live templates/regions/bar_styles and persist."""
        if not self.templates and not self.regions:
            fh, fw = frame_bgr.shape[:2]
            self.size = (800, max(1, round(800 * fh / max(1, fw))))
            self._spec["size"] = list(self.size)

        scaled = cv2.resize(frame_bgr, self.size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
        self.root.mkdir(parents=True, exist_ok=True)
        added_templates = 0
        added_regions = 0

        def _save_template(name: str, box: tuple[int, int, int, int]) -> bool:
            x, y, w, h = (int(v) for v in box)
            x = max(0, min(self.size[0] - 1, x))
            y = max(0, min(self.size[1] - 1, y))
            w = min(self.size[0] - x, w)
            h = min(self.size[1] - y, h)
            if w < 6 or h < 6:
                return False
            crop_gray = gray[y : y + h, x : x + w]
            if crop_gray.size == 0 or float(crop_gray.std()) < 6.0:
                return False
            crop_bgr = scaled[y : y + h, x : x + w]
            filename = (
                hashlib.sha256(name.encode("utf-8")).hexdigest()[:20]
                if ":" in name
                else name
            ) + ".png"
            if save:
                cv2.imencode(".png", crop_bgr)[1].tofile(self.root / filename)
            left, top = max(0, x - 10), max(0, y - 10)
            search = [
                left,
                top,
                min(self.size[0], x + w + 10) - left,
                min(self.size[1], y + h + 10) - top,
            ]
            self.templates[name] = (crop_gray.copy(), search)
            self._spec.setdefault("templates", {})[name] = {
                "file": filename,
                "region": search,
            }
            return True

        if layout.hud_anchor is not None:
            hud_name = "hud"
            if "hud" in self.templates:
                tag = hashlib.sha256(
                    f"{layout.ui_style}:{layout.hud_anchor}".encode()
                ).hexdigest()[:8]
                hud_name = f"hud:{tag}"
            if _save_template(hud_name, layout.hud_anchor):
                added_templates += 1

        for name, box in layout.controls.items():
            if _save_template(name, box):
                added_templates += 1

        for name, box in layout.regions.items():
            self.regions[name] = list(box)
            self._spec.setdefault("regions", {})[name] = list(box)
            added_regions += 1

        if layout.bar_styles:
            self.bar_styles.update(layout.bar_styles)
            self._spec.setdefault("bar_styles", {}).update(layout.bar_styles)

        if layout.ui_style:
            self.ui_style = layout.ui_style
            self._spec["ui_style"] = layout.ui_style

        self._rebuild_hud_scales()
        if save:
            dest = self.root / "profile.json"
            temp = dest.with_suffix(".tmp")
            temp.write_text(
                json.dumps(self._spec, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            temp.replace(dest)
        return {"templates": added_templates, "regions": added_regions}

    def observe(self, frame):
        scaled = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
        hits = {}
        for name, (template, region) in self.templates.items():
            x, y, w, h = region
            crop = gray[y : y + h, x : x + w]
            scores = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
            if score < 0.92:
                for variant in self.hud_scales.get(name, ()):
                    if (
                        variant.shape[0] > crop.shape[0]
                        or variant.shape[1] > crop.shape[1]
                    ):
                        continue
                    _, other, _, pos = cv2.minMaxLoc(
                        cv2.matchTemplate(crop, variant, cv2.TM_CCOEFF_NORMED)
                    )
                    if other > score:
                        template, score, (dx, dy) = variant, other, pos
            if score >= 0.92:
                hits[name] = (
                    x + dx + template.shape[1] // 2,
                    y + dy + template.shape[0] // 2,
                )
        if "hud" not in hits:
            alternate = next(
                (point for name, point in hits.items() if name.startswith("hud:")), None
            )
            if alternate:
                hits["hud"] = alternate
        # The secondary anchor is a calibrated piece of minimap chrome. Require
        # independent registration of the player frame before trusting its ROIs.
        if "hud" not in hits and "hud_support" in hits and "player_hp" in self.regions and self.ui_style == "stock":
            bar = locate_classic_hud(scaled)
            px, py, _, _ = self.regions["player_hp"]
            if bar and abs(bar[0] - px) <= 2 and abs(bar[1] - py) <= 2:
                x, y, w, h = self.templates["hud"][1]
                hits["hud"] = (x + w // 2, y + h // 2)
        return scaled, hits


def calibrate(path, screenshot, *, cue=None, region=None):
    """Pick cues from an actual screenshot. Each screenshot can contribute more cues."""
    frame = cv2.imdecode(np.fromfile(screenshot, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("截图无法读取")
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "profile.json"
    spec = (
        json.loads(dest.read_text(encoding="utf-8"))
        if dest.exists()
        else {
            "size": [800, round(800 * frame.shape[0] / frame.shape[1])],
            "regions": {},
            "templates": {},
        }
    )
    frame = cv2.resize(frame, tuple(spec["size"]), interpolation=cv2.INTER_AREA)
    print("框选后 Enter 确认，Esc 跳过该项。第二次运行可从其他截图补录。", flush=True)
    try:
        for name in ([cue or region] if cue or region else [
            "hud",
            "combat",
            "loot",
            "loot_cursor",
            "accept",
            "continue",
            "finish",
            "reward_choice",
            "food_needed",
            "drink_needed",
            "danger",
            "chat_input",
            "release_spirit",
            "resurrect_now",
            "spirit_healer",
            "vendor_sell",
            "repair_all",
            "world_map",
            "loading",
            "disconnected",
            "target_name",
            "target_level",
            "target_hp",
            "target_cast_bar",
            "player_hp",
            "player_resource",
            "breath_bar",
            "cast_bar",
            "action_bar",
            "quest_text",
            "error_text",
            "zone_text",
        ]):
            x, y, w, h = map(int, cv2.selectROI(name, frame, False, False))
            cv2.destroyWindow(name)
            if not w or not h:
                continue
            if name == region or name in {
                "target_name",
                "target_level",
                "target_hp",
                "target_cast_bar",
                "player_hp",
                "player_resource",
                "breath_bar",
                "cast_bar",
                "action_bar",
                "quest_text",
                "error_text",
                "zone_text",
            }:
                spec["regions"][name] = [x, y, w, h]
            else:
                crop = frame[y : y + h, x : x + w]
                if cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() < 6:
                    raise ValueError(f"{name} 需要包含有区分度的图案")
                filename = (hashlib.sha256(name.encode()).hexdigest()[:20] if cue else name) + ".png"
                cv2.imencode(".png", crop)[1].tofile(root / filename)
                left, top = max(0, x - 10), max(0, y - 10)
                spec["templates"][name] = {
                    "file": filename,
                    "region": [
                        left,
                        top,
                        min(frame.shape[1], x + w + 10) - left,
                        min(frame.shape[0], y + h + 10) - top,
                    ],
                }
                if name in (
                    "loot_cursor",
                    "skin_cursor",
                    "quest_cursor",
                    "ore_node",
                    "herb_node",
                    "bobber",
                    "bobber_splash",
                    "map_player",
                ) or name.startswith(
                    (
                        "toward:",
                        "escort:",
                        "npc:",
                        "board:",
                        "dock_exit:",
                        "toward_object:",
                    )
                ):
                    spec["templates"][name]["region"] = [0,0,*spec["size"]]
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        temp.replace(dest)
    finally:
        cv2.destroyAllWindows()


class PixelPolicy:
    def __init__(self):
        self.selected = None
        self.last_enemy = None
        self.was_fighting = False
        self.rest_until = 0
        self.next_action = 0
        self.repeated = 0
        self.last_step = None
        self.scan = 0

    def decide(self, frame, hits, target_name, wanted, now):
        if "hud" not in hits or "danger" in hits:
            self.selected = None
            self.last_enemy = None
            self.was_fighting = False
            return "等待可靠游戏画面或处理危险", None
        if now < self.next_action:
            return "等待反馈", None

        def issue(label, cmd, delay):
            signature = (label, cmd.x, cmd.y)
            self.repeated = self.repeated + 1 if signature == self.last_step else 1
            self.last_step = signature
            self.next_action = now + delay
            if self.repeated > 5:
                return "同一动作无新证据，停止", None
            return label, cmd

        if "combat" in hits:
            self.was_fighting = True
            self.rest_until = 0
            if not target_name or target_name not in wanted:
                return "交战目标未确认", None
            return issue("单体技能", Command(op="key_tap", key="3"), 1.8)
        if self.was_fighting:
            self.was_fighting = False
            self.selected = None
        for name in ("loot", "reward_choice", "finish", "continue", "accept"):
            if name in hits:
                x, y = hits[name]
                return issue(name, Command(op="mouse_click", x=x, y=y), 0.9)
        if now < self.rest_until:
            return "等待恢复", None
        for name, key in (("food_needed", "5"), ("drink_needed", "6")):
            if name in hits:
                self.rest_until = now + 15
                return issue(name, Command(op="key_tap", key=key), 1)
        objects = candidates(frame)
        enemies = [(x, y) for kind, x, y in objects if kind == "enemy"]
        if self.selected and target_name in wanted and target_name:
            x, y = self.selected
            if (x, y) in enemies and len(enemies) == 1:
                self.last_enemy = self.selected
                self.selected = None
                return issue(
                    "接近并攻击已确认任务怪",
                    Command(op="mouse_click", button="right", x=x, y=y),
                    2,
                )
        self.selected = None
        if len(enemies) == 1 and wanted:
            self.selected = enemies[0]
            return issue(
                "选中候选并读取目标框",
                Command(op="mouse_click", x=enemies[0][0], y=enemies[0][1]),
                0.8,
            )
        if not enemies:
            for kind, x, y in objects:
                if kind == "quest":
                    return issue(
                        "与任务标记下的 NPC 交互",
                        Command(op="mouse_click", button="right", x=x, y=y),
                        1.5,
                    )
        return "观察或等待任务线索", None
