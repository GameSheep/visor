"""Standards-compliant MCP (Model Context Protocol) JSON-RPC 2.0 Server for AsyncGameEnv.

Adapted directly from OpenRA-RL (`openra-rl mcp-server`) and Open Game Agent:
- Exposes any `AsyncGameEnv` (plugin semantic actions + DropOldest latest observation +
  Open Game Agent Markdown memory + Royale-RL offline policy training + curriculum status)
  as standard MCP Tools & Resources.
- Supports BOTH:
  1. `stdio` transport (`python -m autogame.game_mcp_server --plugin strategy_rts`) for
     direct connection from Claude Desktop, Antigravity, or local MCP hosts.
  2. FastAPI HTTP JSON-RPC mount (`mount_mcp_routes(app, server, prefix="/api/game/mcp")`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, TextIO

from .game_plugins import create_builtin_plugin
from .game_rl import ReturnConditionedLinearPolicy
from .game_runtime import (
    AsyncGameEnv,
    GameExperienceEntry,
    GameExperienceStore,
)

MCP_PROTOCOL_VERSION = "2024-11-05"


class GameMCPServer:
    """JSON-RPC 2.0 MCP handler wrapping an `AsyncGameEnv` and optional `ReturnConditionedLinearPolicy`."""

    def __init__(
        self,
        env: AsyncGameEnv,
        *,
        policy: ReturnConditionedLinearPolicy | None = None,
        server_name: str = "autogame-mcp",
        server_version: str = "1.0.0",
    ) -> None:
        self.env = env
        self.policy = policy
        self.server_name = server_name
        self.server_version = server_version

    def _builtin_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "game_observe",
                "description": "读取 DropOldest 通道中的最新游戏画面状态摘要与延迟信息（不积压旧帧）",
                "inputSchema": {
                    "type": "object",
                    "properties": {"fresh": {"type": "boolean", "default": False}},
                },
            },
            {
                "name": "game_recall_memory",
                "description": "从跨局 Markdown 游戏经验库中按文本+视觉相似度召回相关战术经验",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "default": ""},
                        "scene": {"type": "string", "default": ""},
                        "limit": {"type": "integer", "default": 4},
                    },
                },
            },
            {
                "name": "game_record_experience",
                "description": "记录一条跨局游戏经验到可读 Markdown 经验库（并绑定当前视觉状态向量）",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "scene": {"type": "string"},
                        "situation": {"type": "string"},
                        "action_taken": {"type": "string"},
                        "outcome": {"type": "string", "enum": ["win", "loss", "progress", "pitfall"]},
                        "lesson": {"type": "string"},
                        "reward": {"type": "number", "default": 0.0},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["scene", "situation", "action_taken", "outcome", "lesson"],
                },
            },
            {
                "name": "game_set_controller",
                "description": "热切换游戏控制器后端（rule / rl_policy / llm_memory / hybrid）",
                "inputSchema": {
                    "type": "object",
                    "properties": {"mode": {"type": "string", "enum": ["rule", "rl_policy", "llm_memory", "hybrid"]}},
                    "required": ["mode"],
                },
            },
            {
                "name": "game_train_policy",
                "description": "从经验回放池执行离线 Return-Conditioned 序列策略训练并返回收敛指标",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["dt", "td_q"], "default": "dt"},
                        "epochs": {"type": "integer", "default": 20},
                    },
                },
            },
            {
                "name": "game_status",
                "description": "查看游戏插件、延迟档位、回放池容量、丢帧数与课程训练阶段",
                "inputSchema": {"type": "object", "properties": {}},
            },
        ]

    def list_tools(self) -> list[dict[str, Any]]:
        return self._builtin_tools() + self.env.export_mcp_tools()

    def list_resources(self) -> list[dict[str, Any]]:
        return [
            {
                "uri": "game://state/latest",
                "name": "Latest Game State",
                "description": "DropOldest 通道最新游戏状态 JSON",
                "mimeType": "application/json",
            },
            {
                "uri": "game://memory/markdown",
                "name": "Cross-Session Game Memory (Markdown)",
                "description": "Open Game Agent 风格人类可读跨局战术经验文档",
                "mimeType": "text/markdown",
            },
            {
                "uri": "game://curriculum/status",
                "name": "Curriculum & Replay Status",
                "description": "Royale-RL 课程阶段与回放缓冲区指标",
                "mimeType": "application/json",
            },
        ]

    def read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "game://state/latest":
            snap, age_ms = self.env.channel.peek()
            if snap is None:
                snap = self.env.observe(fresh=True)
            compact = {k: v for k, v in snap.items() if k != "visual_vec"}
            compact["age_ms"] = age_ms
            compact["dropped_frames"] = self.env.channel.dropped_count
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(compact, ensure_ascii=False)}

        if uri == "game://memory/markdown":
            if self.env.experience_store is None:
                md = f"# {self.env.plugin.game_id}\n\n（未启用经验库）\n"
            else:
                p = self.env.experience_store.markdown_path(self.env.plugin.game_id)
                md = p.read_text(encoding="utf-8") if p.exists() else f"# 游戏跨局经验库：{self.env.plugin.game_id}\n\n（暂无记录）\n"
            return {"uri": uri, "mimeType": "text/markdown", "text": md}

        if uri == "game://curriculum/status":
            payload = {
                "game_id": self.env.plugin.game_id,
                "latency_tier": self.env.plugin.latency_tier.value,
                "controller_mode": self.env.controller_mode,
                "replay_size": len(self.env.replay_buffer),
                "step_count": self.env.step_count,
                "reflex_triggers": self.env.reflex_triggers,
                "orders_executed": self.env.orders_executed,
                "curriculum": (
                    {
                        "stage": self.env.curriculum.current_stage.name,
                        "stage_index": self.env.curriculum.stage_index,
                        "description": self.env.curriculum.current_stage.description,
                        "history": list(self.env.curriculum.history[-5:]),
                    }
                    if self.env.curriculum is not None
                    else None
                ),
            }
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(payload, ensure_ascii=False)}

        raise KeyError(f"Unknown MCP resource URI: {uri}")

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        if name == "game_observe":
            snap = self.env.observe(fresh=bool(args.get("fresh", False)))
            _, age_ms = self.env.channel.peek()
            compact = {k: v for k, v in snap.items() if k != "visual_vec"}
            compact["age_ms"] = age_ms
            compact["dropped_frames"] = self.env.channel.dropped_count
            return {"ok": True, "state": compact}

        if name == "game_recall_memory":
            if self.env.experience_store is None:
                return {"ok": True, "memory": "未配置跨局经验库"}
            snap, _ = self.env.channel.peek()
            vis = snap.get("visual_vec") if isinstance(snap, dict) else None
            txt = self.env.experience_store.format_for_prompt(
                self.env.plugin.game_id,
                str(args.get("query") or ""),
                scene=str(args.get("scene") or ""),
                visual_vec=vis,
                limit=int(args.get("limit", 4)),
            )
            return {"ok": True, "memory": txt or "未命中相关历史经验"}

        if name == "game_record_experience":
            if self.env.experience_store is None:
                return {"ok": False, "error": "未配置 GameExperienceStore"}
            snap, _ = self.env.channel.peek()
            vis = list(snap.get("visual_vec") or []) if isinstance(snap, dict) else []
            entry = GameExperienceEntry(
                game=self.env.plugin.game_id,
                scene=str(args.get("scene") or "general"),
                situation=str(args.get("situation") or ""),
                action_taken=str(args.get("action_taken") or ""),
                outcome=str(args.get("outcome") or "progress"),
                lesson=str(args.get("lesson") or ""),
                reward=float(args.get("reward", 0.0) or 0.0),
                tags=[str(t) for t in (args.get("tags") or [])],
                visual_vec=vis,
            )
            path = self.env.experience_store.record(entry)
            return {"ok": True, "markdown_path": str(path)}

        if name == "game_set_controller":
            mode = str(args.get("mode") or "hybrid")
            self.env.set_controller_mode(mode)
            return {"ok": True, "controller_mode": self.env.controller_mode}

        if name == "game_train_policy":
            if self.policy is None:
                action_names = [a.name for a in self.env.registry.list_actions()]
                self.policy = ReturnConditionedLinearPolicy(action_names)
                self.env.rl_policy = lambda s: self.policy.select_action(s, target_rtg=1.0)
            epochs = int(args.get("epochs", 20))
            tmode = str(args.get("mode", "dt")).lower()
            metrics = (
                self.policy.train_td_q(self.env.replay_buffer, epochs=epochs)
                if tmode == "td_q"
                else self.policy.train_offline_dt(self.env.replay_buffer, epochs=epochs)
            )
            return {"ok": True, "train_mode": tmode, "metrics": metrics}

        if name == "game_status":
            return {"ok": True, "status": json.loads(self.read_resource("game://curriculum/status")["text"])}

        # Dispatch plugin semantic macro-action via AsyncGameEnv.step() so rewards & replay buffer update!
        next_state, reward, done, info = self.env.step(name, args)
        compact_next = {k: v for k, v in next_state.items() if k != "visual_vec"}
        return {
            "ok": bool(info.get("exec", {}).get("ok", False)),
            "exec": info.get("exec", {}),
            "reward": reward,
            "done": done,
            "next_state": compact_next,
        }

    def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single MCP JSON-RPC 2.0 request dict and return response dict (or None for notifications)."""
        req_id = request.get("id")
        method = str(request.get("method") or "")
        params = request.get("params") if isinstance(request.get("params"), dict) else {}

        if method == "notifications/initialized":
            return None

        def _ok(result: dict[str, Any]) -> dict[str, Any]:
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        def _err(code: int, message: str) -> dict[str, Any]:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

        try:
            if method == "initialize":
                return _ok({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": self.server_name, "version": self.server_version},
                })
            if method == "ping":
                return _ok({})
            if method == "tools/list":
                return _ok({"tools": self.list_tools()})
            if method == "tools/call":
                tool_name = str(params.get("name") or "")
                tool_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
                out = self.call_tool(tool_name, tool_args)
                return _ok({
                    "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                    "isError": not bool(out.get("ok", True)),
                })
            if method == "resources/list":
                return _ok({"resources": self.list_resources()})
            if method == "resources/read":
                uri = str(params.get("uri") or "")
                item = self.read_resource(uri)
                return _ok({"contents": [item]})
            return _err(-32601, f"Method not found: {method}")
        except KeyError as exc:
            return _err(-32602, str(exc))
        except Exception as exc:  # noqa: BLE001
            return _err(-32000, f"{type(exc).__name__}: {exc}")

    def serve_stdio(self, *, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        """Run line-delimited JSON-RPC 2.0 MCP server over stdio."""
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for raw in inp:
            line = raw.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            else:
                resp = self.handle_jsonrpc(req) if isinstance(req, dict) else {
                    "jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}
                }
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()


def mount_mcp_routes(app: Any, server: GameMCPServer, *, prefix: str = "/api/game/mcp") -> None:
    """Mount JSON-RPC 2.0 MCP endpoint + tool/resource inspection routes onto a FastAPI app."""
    from fastapi.responses import JSONResponse

    @app.post(prefix)
    async def _mcp_rpc(body: dict[str, Any]):
        resp = server.handle_jsonrpc(body)
        return JSONResponse(resp if resp is not None else {"jsonrpc": "2.0", "result": {"acknowledged": True}})

    @app.get(f"{prefix}/tools")
    async def _mcp_tools():
        return {"tools": server.list_tools()}

    @app.get(f"{prefix}/resources")
    async def _mcp_resources():
        return {"resources": server.list_resources()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run AutoGame MCP JSON-RPC 2.0 stdio server")
    ap.add_argument("--plugin", default="strategy_rts", help="turn_based | strategy_rts | realtime_arpg | <game_name>")
    ap.add_argument("--memory-dir", default="logs/game_memory", help="Cross-session Markdown memory directory")
    ap.add_argument("--fps", type=float, default=10.0, help="Background capture loop FPS (DropOldest)")
    args = ap.parse_args(argv)

    from .gui_agent.windows_driver import grab_desktop_bgr

    plugin = create_builtin_plugin(args.plugin)
    cur = plugin.default_curriculum() if hasattr(plugin, "default_curriculum") else None
    env = AsyncGameEnv(
        plugin,
        frame_provider=grab_desktop_bgr,
        experience_store=GameExperienceStore(Path(args.memory_dir)),
        curriculum=cur,
    )
    env.start_capture_loop(fps=args.fps)
    try:
        GameMCPServer(env).serve_stdio()
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
