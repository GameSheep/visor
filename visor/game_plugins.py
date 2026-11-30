"""Built-in SerpentAI-style GamePlugins covering all three latency tiers:

1. `TurnBasedCardPlugin` (TURN_BASED): Slay the Spire / Hearthstone / Star Rail style —
   semantic card/block/end_turn macro actions driven by LLM + Open Game Agent Markdown memory.
2. `StrategyRTSPlugin` (STRATEGY_SLOW): OpenRA / Clash Royale style —
   economy, unit production, lane deployment, tactical attack/retreat exposed as MCP tools +
   Royale-RL curriculum stages & ReturnConditionedLinearPolicy.
3. `RealtimeARPGPlugin` (REALTIME_ACTION): Torchlight / Diablo / Action RPG style —
   15Hz local safety reflex (instant low-HP potion/dodge) + fast RL/rule combat loop.
"""
from __future__ import annotations

from typing import Any, Callable

from .game_runtime import (
    CurriculumManager,
    CurriculumStage,
    GameLatencyTier,
    GamePlugin,
    SemanticAction,
    SemanticActionRegistry,
)


class TurnBasedCardPlugin(GamePlugin):
    """Turn-based card / roguelike / RPG plugin (LLM + Markdown Memory + Semantic Actions)."""

    game_id = "turn_based_card"
    display_name = "回合制/卡牌通用插件（杀戮尖塔 / 炉石 / 星穹铁道）"
    window_keywords = ("slaythespire", "hearthstone", "starrail", "星穹铁道", "杀戮尖塔", "炉石")
    latency_tier = GameLatencyTier.TURN_BASED

    def __init__(self, *, action_executor: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None) -> None:
        super().__init__()
        self._exec = action_executor or (lambda name, args: {"ok": True, "action": name, "args": args})

    def register_actions(self, registry: SemanticActionRegistry) -> None:
        super().register_actions(registry)
        registry.register(
            SemanticAction(
                name="play_card",
                description="打出指定槽位的手牌并指向目标（1..5）",
                input_schema={
                    "type": "object",
                    "properties": {
                        "slot": {"type": "integer", "minimum": 1, "maximum": 10},
                        "target": {"type": "string", "default": "enemy_1"},
                    },
                    "required": ["slot"],
                },
                handler=lambda slot=1, target="enemy_1": self._exec("play_card", {"slot": int(slot), "target": str(target)}),
            )
        )
        registry.register(
            SemanticAction(
                name="defend_or_block",
                description="优先打出防御/护甲/治疗技能以保血线",
                handler=lambda: self._exec("defend_or_block", {}),
            )
        )
        registry.register(
            SemanticAction(
                name="end_turn",
                description="结束当前回合进入敌方行动阶段",
                handler=lambda: self._exec("end_turn", {}),
            )
        )

    def rule_policy(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        hp = state.get("hp_ratio")
        if isinstance(hp, (int, float)) and hp < 0.45:
            return "defend_or_block", {}
        return "play_card", {"slot": 1, "target": "enemy_1"}


class StrategyRTSPlugin(GamePlugin):
    """OpenRA-RL + Royale-RL style strategy/RTS/card-arena plugin with 3-stage curriculum."""

    game_id = "strategy_rts"
    display_name = "即时策略/对战手游通用插件（OpenRA / 皇室战争）"
    window_keywords = ("openra", "redalert", "royale", "clash", "星际", "帝国")
    latency_tier = GameLatencyTier.STRATEGY_SLOW

    def __init__(self, *, action_executor: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None) -> None:
        super().__init__()
        self._exec = action_executor or (lambda name, args: {"ok": True, "action": name, "args": args})

    def default_curriculum(self) -> CurriculumManager:
        return CurriculumManager(
            [
                CurriculumStage(
                    name="stage1_economy_placement",
                    description="阶段1：基础资源采集与安全落点",
                    allowed_actions=("gather_resources", "deploy_unit", "noop"),
                    advance_win_rate=0.70,
                    min_episodes=5,
                ),
                CurriculumStage(
                    name="stage2_tactical_combat",
                    description="阶段2：兵种协同、推进与撤退保兵",
                    allowed_actions=("gather_resources", "deploy_unit", "attack_move", "retreat_and_regroup", "noop"),
                    advance_win_rate=0.75,
                    demote_win_rate=0.25,
                    min_episodes=6,
                ),
                CurriculumStage(
                    name="stage3_full_macro",
                    description="阶段3：完整宏策略与时机压制",
                    allowed_actions=(),
                    advance_win_rate=0.85,
                    demote_win_rate=0.30,
                    min_episodes=8,
                ),
            ]
        )

    def register_actions(self, registry: SemanticActionRegistry) -> None:
        super().register_actions(registry)
        registry.register(
            SemanticAction(
                name="gather_resources",
                description="调度采集单位扩充经济或积攒圣水/矿产",
                cooldown_s=0.1,
                category="economy",
                handler=lambda: self._exec("gather_resources", {}),
            )
        )
        registry.register(
            SemanticAction(
                name="deploy_unit",
                description="在指定战线（left/center/right）部署单位或卡牌",
                input_schema={
                    "type": "object",
                    "properties": {
                        "unit": {"type": "string", "default": "basic_troop"},
                        "lane": {"type": "string", "enum": ["left", "center", "right"], "default": "left"},
                    },
                },
                cooldown_s=0.1,
                category="combat",
                handler=lambda unit="basic_troop", lane="left": self._exec("deploy_unit", {"unit": str(unit), "lane": str(lane)}),
            )
        )
        registry.register(
            SemanticAction(
                name="attack_move",
                description="集结主力向目标防线发起协同进攻",
                input_schema={"type": "object", "properties": {"lane": {"type": "string", "default": "center"}}},
                cooldown_s=0.1,
                category="combat",
                handler=lambda lane="center": self._exec("attack_move", {"lane": str(lane)}),
            )
        )
        registry.register(
            SemanticAction(
                name="retreat_and_regroup",
                description="残血撤回基地补给并重整阵型",
                cooldown_s=0.2,
                category="combat",
                handler=lambda: self._exec("retreat_and_regroup", {}),
            )
        )

    def rule_policy(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        hp = state.get("hp_ratio")
        if isinstance(hp, (int, float)) and hp < 0.35:
            return "retreat_and_regroup", {}
        return "deploy_unit", {"unit": "basic_troop", "lane": "left"}


class RealtimeARPGPlugin(GamePlugin):
    """High-FPS ARPG/Action plugin with <5ms emergency-heal/dodge reflex + skill-combo macro actions."""

    game_id = "realtime_arpg"
    display_name = "高频动作/ARPG通用插件（火炬之光 / 暗黑 / 原神）"
    window_keywords = ("torchlight", "diablo", "pathofexile", "genshin", "yuanshen", "b1-win64", "黑神话", "火炬之光")
    latency_tier = GameLatencyTier.REALTIME_ACTION

    def __init__(
        self,
        *,
        hp_potion_threshold: float = 0.30,
        action_executor: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        self.hp_potion_threshold = float(hp_potion_threshold)
        self._exec = action_executor or (lambda name, args: {"ok": True, "action": name, "args": args})

    def register_actions(self, registry: SemanticActionRegistry) -> None:
        super().register_actions(registry)
        registry.register(
            SemanticAction(
                name="emergency_heal",
                description="低血量紧急喝血瓶并短暂位移脱离危险区",
                cooldown_s=0.25,
                category="reflex",
                handler=lambda: self._exec("emergency_heal", {}),
            )
        )
        registry.register(
            SemanticAction(
                name="dodge_roll",
                description="向安全方向翻滚/闪避规避高伤技能",
                input_schema={"type": "object", "properties": {"direction": {"type": "string", "default": "back"}}},
                cooldown_s=0.15,
                category="reflex",
                handler=lambda direction="back": self._exec("dodge_roll", {"direction": str(direction)}),
            )
        )
        registry.register(
            SemanticAction(
                name="cast_combo",
                description="释放预设输出技能连招",
                input_schema={"type": "object", "properties": {"combo": {"type": "string", "default": "q,w,e,r"}}},
                cooldown_s=0.15,
                category="combat",
                handler=lambda combo="q,w,e,r": self._exec("cast_combo", {"combo": str(combo)}),
            )
        )
        registry.register(
            SemanticAction(
                name="loot_nearby",
                description="拾取附近掉落物并继续清图",
                cooldown_s=0.2,
                category="utility",
                handler=lambda: self._exec("loot_nearby", {}),
            )
        )

    def reflex_policy(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        hp = state.get("hp_ratio")
        if isinstance(hp, (int, float)) and hp < self.hp_potion_threshold:
            return "emergency_heal", {}
        return None

    def rule_policy(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if state.get("screen_state") in ("loading_or_black", "white_transition", "cutscene_letterbox"):
            return "noop", {}
        hp = state.get("hp_ratio")
        if isinstance(hp, (int, float)) and hp < self.hp_potion_threshold:
            return "emergency_heal", {}
        return "cast_combo", {"combo": "q,w,e,r"}


def create_builtin_plugin(
    kind_or_game: str,
    *,
    action_executor: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> GamePlugin:
    """Factory picking the best built-in GamePlugin by game name or latency tier."""
    low = str(kind_or_game or "").strip().casefold()
    if any(k in low for k in ("turn", "card", "杀戮", "炉石", "星穹", "回合", "slay", "hearthstone")):
        return TurnBasedCardPlugin(action_executor=action_executor)
    if any(k in low for k in ("rts", "strategy", "openra", "红警", "皇室", "royale", "策略")):
        return StrategyRTSPlugin(action_executor=action_executor)
    return RealtimeARPGPlugin(action_executor=action_executor)
