"""FastAPI 服务端 —— 代理 WS 上行 + 仪表盘 + REST 控制。

安全：
  - 所有连接必须携带 token（WS: query ?token= / REST: X-Token 头）。
  - 常数时间比较；无 token 的请求一律 401/1008 关闭。
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import time
from pathlib import Path as _Path
from typing import Any

import cv2
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.responses import Response, StreamingResponse

from ..config import AppConfig, VisionConfig
from ..protocol import AckMsg, HelloMsg, PongMsg, SetCaptureMsg, dumps, unpack_message
from ..security import check_token
from ..vision.detector import Detector, ROOT_TEMPLATES

# 审查页素材根目录（assets/）
_ASSETS = _Path(__file__).resolve().parent.parent.parent / "assets"
from ..vision.ui_panels import GridConfig
from pathlib import Path
from .hub import Hub

log = logging.getLogger(__name__)

# 全局 Hub（单进程单游戏PC；多代理可在部署层多实例）
_HUB: Hub | None = None
_CFG: AppConfig | None = None


async def _push_capture(hub: Any, cfg: AppConfig) -> bool:
    """把当前采集参数推给**正在连接的那个代理**。

    为什么必须推：代理只在 hello 时拉一次参数（见 agent_ws 里的 SetCaptureMsg）。
    页面改完 fps 如果不推，服务端配置写着 10fps、代理还按 2fps 采图 ——
    决策看着"变快了"，其实一直在反复用旧帧。这种假生效比不生效更糟：
    用户会得出"调了没用"的结论，然后把本来有效的开关关掉。

    没有代理连接时返回 False（这是正常状态，不是错误）。
    """
    ws = getattr(hub, "agent_ws", None)
    if ws is None:
        return False
    try:
        await ws.send_text(dumps(SetCaptureMsg(
            fps=cfg.capture.fps, jpeg_quality=cfg.capture.jpeg_quality)))
        return True
    except Exception:  # noqa: BLE001
        log.warning("推送采集参数失败（代理可能已断开）")
        return False


def create_app(cfg: AppConfig, hub: Hub, dashboard_html: str,
               config_path: str = "", profile: Any = None) -> FastAPI:
    global _HUB, _CFG
    _HUB = hub
    _CFG = cfg
    if cfg.server.host not in {"127.0.0.1", "::1", "localhost"}:
        cfg.server.require_token = True
        if not cfg.server.token:
            raise ValueError("非回环控制服务需要 token")
    token = cfg.server.token or ""

    # 对话助手：装配时就把动作闸门装到执行器上 —— 这样"先停下"从服务起来
    # 的第一毫秒就有效，而不是等第一次请求进来。
    from ..assistant import build as _build_assistant
    if profile is not None:
        # 体检发现退化时要知道该回滚谁 —— 没有 profile 就没有可回滚的配方，
        # 那时候监控只报不修（报总比假装正常好）。
        hub.profile = profile
    asst = _build_assistant(cfg, profile, hub, config_path=config_path)
    from ..assistant.desktop import DesktopAssistant, intent as desktop_intent
    from urllib.parse import urlsplit
    from secrets import token_urlsafe
    desktop_tasks = DesktopAssistant()

    def require_desktop_access(request):
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.url.netloc:
            raise HTTPException(403, "桌面任务只接受同源请求")
        local = {"127.0.0.1", "::1", "localhost"}
        if not cfg.server.require_token and not (
            request.client and request.client.host in local and request.url.hostname in local
        ):
            raise HTTPException(403, "请从 localhost 打开助手，或启用 server.require_token 后登录")

    async def desktop_reply(request, text, *, heard=False, proposed=False):
        action = ("goal", (text,)) if proposed else desktop_intent(text)
        previous = request.cookies.get("autogame_goal")
        if action is None and previous:
            from ..assistant import localintent
            require_desktop_access(request)
            job = await asyncio.to_thread(desktop_tasks.queue.snapshot)
            if job.get("id") == previous and job.get("state") == "clarify":
                if localintent.parse(text).kind in (localintent.STOP, localintent.CANCEL):
                    await asyncio.to_thread(desktop_tasks.queue.cancel)
                else:
                    action = ("followup", (text, previous))
        if action is None:
            return None
        require_desktop_access(request)
        sid = request.cookies.get("autogame_desktop") or token_urlsafe(32)
        result = await asyncio.to_thread(desktop_tasks.handle, action, sid)
        if heard:
            result["heard"] = text
        result["message"] = result["reply"]
        if result.get("desktop_job"):
            result["group"] = "桌面智能体"
        response = JSONResponse(result, headers={"Cache-Control": "no-store"})
        if result.get("desktop_job"):
            response.set_cookie("autogame_goal", result["desktop_job"], max_age=1800, httponly=True,
                                samesite="strict", secure=request.url.scheme == "https")
        response.set_cookie("autogame_desktop", sid, httponly=True, samesite="strict",
                            secure=request.url.scheme == "https")
        return response

    async def interpret_turn(request, text, *, heard=False, use_model=True):
        res = await asyncio.to_thread(asst.handle, text, source="voice" if heard else "text",
                                      use_model=use_model)
        if res.get("desktop_goal"):
            return await desktop_reply(request, text, heard=heard, proposed=True)
        if heard:
            res["heard"] = text
        return JSONResponse(res)
    # 换代（promote / rollback）时让运行中的进程跟上：重载规则 + 重置体检基线。
    # 不注册的话，"学完一代"在运行上等于没发生，直到下次重启。
    from ..evolve import set_generation_hook

    set_generation_hook(hub.on_generation_change)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_running_loop()
        hub.bind_loop(loop)
        decide_task = asyncio.create_task(hub.decision_loop(), name="decision-loop")
        watch_task = asyncio.create_task(hub.watchdog_loop(), name="frame-watchdog")
        tasks = [decide_task, watch_task]
        if profile is not None:
            tasks.append(asyncio.create_task(_learner_loop(), name="learner-loop"))
        log.info("决策循环已启动（含帧流看门狗）")
        try:
            yield
        finally:
            for t in tasks:
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await t

    async def _learner_loop() -> None:
        """持续学习：材料变了就自己学，不用人记得点按钮。

        为什么在服务里跑而不是 cron：它要知道"现在是不是在打怪"。换代会让正在
        执行的动作失去依据，所以只在这个进程空闲时才动手 —— 这个状态只有这里知道。
        """
        from .. import learner as lr

        interval = max(5.0, float(getattr(cfg.learner, "interval_s", 15.0)))
        log.info("持续学习已启动（每 %.0fs 看一次材料）", interval)
        while True:
            try:
                busy_now = hub.fsm.state.value != "PAUSED"
                use_model = bool(getattr(cfg.learner, "use_model", True))
                res = await asyncio.to_thread(
                    lr.tick, profile, cfg, use_model=use_model, busy=busy_now)
                if res.get("action") == "learn":
                    log.info("自动学习：%s", res.get("message") or res.get("code"))
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("自动学习这一轮出错（下一轮继续）")
            await asyncio.sleep(interval)

    app = FastAPI(title="autogame", docs_url=None, redoc_url=None, lifespan=lifespan)

    @app.get("/api/desktop/jobs/{ident}")
    async def desktop_status(ident: str, request: Request):
        _require_token_header(request)
        require_desktop_access(request)
        job = await asyncio.to_thread(desktop_tasks.queue.snapshot, ident)
        if job.get("id") != ident:
            raise HTTPException(404, "任务已被新任务替换")
        return JSONResponse({key: job.get(key) for key in ("state", "note", "path", "checkpoint", "updated")},
                            headers={"Cache-Control":"no-store"})

    # ---------------- 通用技能库 & 本机系统/提醒 API ----------------

    def _skill_lib():
        from ..gui_agent.skills import SkillLibrary
        from ..paths import data as _data_path

        lib = SkillLibrary(_data_path("skills"), seed_defaults=True)
        lib.ensure_builtin_skills()
        return lib

    def _human_hub():
        from ..human_teaching import HumanKnowledgeHub

        return HumanKnowledgeHub(cfg=cfg)

    from ..xp_runner import XPJobManager

    xp_mgr = XPJobManager(cfg, hub_factory=_human_hub, skill_lib_fn=_skill_lib)

    @app.get("/api/skills")
    async def list_skills(request: Request, category: str = "", include_drafts: bool = True) -> JSONResponse:
        _require_token_header(request)
        from ..gui_agent.skills import CATEGORY_LABELS

        def _read():
            lib = _skill_lib()
            cards = lib.list_by_category(category or None, include_drafts=include_drafts)
            return {
                "ok": True,
                "total": len(cards),
                "categories": lib.categories(include_drafts=include_drafts),
                "category_labels": CATEGORY_LABELS,
                "skills": [c.model_dump() for c in cards],
            }

        return JSONResponse(await asyncio.to_thread(_read))

    @app.post("/api/skills")
    async def upsert_skill(request: Request) -> JSONResponse:
        _require_token_header(request)
        from ..gui_agent.skills import SkillCard

        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(400, "请求体必须是技能 JSON 对象")
        try:
            card = SkillCard(**body)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(422, str(exc)) from exc
        path = await asyncio.to_thread(lambda: _skill_lib().save(card))
        return JSONResponse({"ok": True, "skill": card.model_dump(), "path": str(path)})

    @app.post("/api/skills/match")
    async def match_skills(request: Request) -> JSONResponse:
        _require_token_header(request)
        body = await request.json()
        task = str((body or {}).get("task") or "").strip()
        params = (body or {}).get("params") if isinstance((body or {}).get("params"), dict) else None
        if not task:
            raise HTTPException(400, "请提供 task 描述")

        def _run():
            lib = _skill_lib()
            direct = [{"name": c.name, "category": c.category, "score": sc, "description": c.description}
                      for c, sc in lib.match(task, params=params)]
            guidance = [{"name": c.name, "category": c.category, "score": sc, "description": c.description,
                         "sop": lib.format_guidance(c, sc)}
                        for c, sc in lib.match_guidance(task, limit=3)]
            return {"ok": True, "task": task, "direct": direct, "guidance": guidance}

        return JSONResponse(await asyncio.to_thread(_run))

    @app.get("/api/skills/{name}")
    async def get_skill(name: str, request: Request) -> JSONResponse:
        _require_token_header(request)

        def _read():
            lib = _skill_lib()
            card = lib.get(name)
            if card is None:
                return None
            return {"ok": True, "skill": card.model_dump(), "yaml": lib.skill_view(name)}

        res = await asyncio.to_thread(_read)
        if res is None:
            raise HTTPException(404, f"技能 {name} 不存在")
        return JSONResponse(res)

    @app.post("/api/skills/{name}/promote")
    async def promote_skill(name: str, request: Request) -> JSONResponse:
        _require_token_header(request)
        try:
            card = await asyncio.to_thread(lambda: _skill_lib().promote_draft(name))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return JSONResponse({"ok": True, "skill": card.model_dump()})

    @app.delete("/api/skills/{name}")
    async def delete_skill(name: str, request: Request) -> JSONResponse:
        _require_token_header(request)
        deleted = await asyncio.to_thread(lambda: _skill_lib().delete(name))
        if not deleted:
            raise HTTPException(404, f"技能 {name} 不存在")
        return JSONResponse({"ok": True, "deleted": name})

    @app.get("/api/system/info")
    async def system_info_api(request: Request, topic: str = "overview") -> JSONResponse:
        _require_token_header(request)
        from ..system_tools import system_snapshot, system_status_report

        def _read():
            return {"ok": True, "topic": topic, "snapshot": system_snapshot(topic),
                    "report": system_status_report(topic)}

        return JSONResponse(await asyncio.to_thread(_read), headers={"Cache-Control": "no-store"})

    @app.get("/api/reminders")
    async def reminders_api(request: Request) -> JSONResponse:
        _require_token_header(request)
        items = await asyncio.to_thread(lambda: desktop_tasks._reminder_mgr().list_items())
        return JSONResponse({"ok": True, "reminders": items}, headers={"Cache-Control": "no-store"})

    # ---------------- 办公文档 / 表格分析 / 游戏方案 API ----------------

    @app.get("/api/office/read")
    async def office_read_api(request: Request, path: str = "") -> JSONResponse:
        _require_token_header(request)
        from .. import office_tools as ot
        if not path.strip():
            raise HTTPException(400, "请提供文件路径 path")
        try:
            content = await asyncio.to_thread(ot.read_document, path)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return JSONResponse({"ok": True, "path": path, "content": content}, headers={"Cache-Control": "no-store"})

    @app.get("/api/office/analyze")
    async def office_analyze_api(request: Request, path: str = "", keyword: str = "") -> JSONResponse:
        _require_token_header(request)
        from .. import office_tools as ot
        if not path.strip():
            raise HTTPException(400, "请提供表格文件路径 path")
        try:
            report = await asyncio.to_thread(ot.analyze_table, path, keyword=keyword)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return JSONResponse({"ok": True, "path": path, "report": report}, headers={"Cache-Control": "no-store"})

    @app.get("/api/office/find")
    async def office_find_api(request: Request, q: str = "", dir: str = "") -> JSONResponse:  # noqa: A002
        _require_token_header(request)
        from .. import office_tools as ot
        rows = await asyncio.to_thread(ot.find_files, q, directory=dir)
        return JSONResponse({"ok": True, "count": len(rows), "files": rows}, headers={"Cache-Control": "no-store"})

    @app.post("/api/office/report")
    async def office_report_api(request: Request) -> JSONResponse:
        _require_token_header(request)
        from .. import office_tools as ot
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(400, "请求体必须是 JSON 对象")
        try:
            res = await asyncio.to_thread(
                ot.create_office_report,
                str(body.get("kind") or "weekly"),
                str(body.get("content") or ""),
                title=str(body.get("title") or ""),
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return JSONResponse({"ok": True, **res})

    @app.post("/api/office/calc")
    async def office_calc_api(request: Request) -> JSONResponse:
        _require_token_header(request)
        from .. import office_tools as ot
        body = await request.json()
        expr = str((body or {}).get("expression") or "").strip()
        try:
            result = ot.safe_eval_math(expr)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return JSONResponse({"ok": True, "result": result})

    @app.get("/api/game/presets")
    async def game_presets_api(request: Request) -> JSONResponse:
        _require_token_header(request)
        from .. import game_tools as gt
        from ..decision.recipe import ALL_RECIPES
        from ..game_guides import read_guides

        def _read():
            return {
                "ok": True,
                "presets": gt.list_game_presets(),
                "recipes": sorted(ALL_RECIPES.keys()),
                "guides": list(read_guides().keys()),
            }

        return JSONResponse(await asyncio.to_thread(_read), headers={"Cache-Control": "no-store"})

    @app.post("/api/router/analyze")
    async def router_analyze_api(request: Request) -> JSONResponse:
        """分析任务复杂度并返回路由方案（程序直达 / 本地模型 / 复杂任务云端一次拆解）。"""
        _require_token_header(request)
        from ..gui_agent.router import analyze_complexity

        body = await request.json()
        goal = str((body or {}).get("goal") or "").strip()
        if not goal:
            raise HTTPException(400, "请提供任务描述 goal")

        def _run():
            lib = _skill_lib()
            comp = analyze_complexity(goal, skills=lib)
            arb = getattr(getattr(cfg, "decision", None), "arbiter", None)
            laya = getattr(arb, "laya", None)
            planner = getattr(arb, "planner", None)
            return {
                "ok": True,
                **comp.to_dict(),
                "local_model": {
                    "provider": getattr(laya, "provider", ""),
                    "model": getattr(laya, "model", ""),
                    "base_url": getattr(laya, "base_url", ""),
                },
                "cloud_model": {
                    "provider": getattr(planner, "provider", ""),
                    "model": getattr(planner, "model", ""),
                },
            }

        return JSONResponse(await asyncio.to_thread(_run))

    @app.get("/api/evolution/history")
    async def evolution_history_api(request: Request, limit: int = 20) -> JSONResponse:
        """查看 GUI 智能体自我进化历史与有效率趋势。"""
        _require_token_header(request)
        from ..gui_agent import BoundedMemory, EpisodicMemory, SelfEvolver
        from ..human_teaching import default_knowledge_root

        def _read():
            from ..paths import data as data_path

            root = default_knowledge_root(cfg)
            legacy_root = data_path("real_videos")
            if not (root / "evolution_history.jsonl").exists() and (legacy_root / "evolution_history.jsonl").exists():
                root = legacy_root
            ev = SelfEvolver(
                skills=_skill_lib(),
                episodic=EpisodicMemory(root / "episodic.json"),
                memory=BoundedMemory(root / "MEMORY.md"),
                history_dir=root,
            )
            rows = ev.load_history(limit=max(1, min(100, int(limit))))
            avg_eff = round(sum(float(r.get("efficiency", 0.0)) for r in rows) / max(1, len(rows)), 3)
            return {"ok": True, "count": len(rows), "avg_efficiency": avg_eff, "history": rows}

        return JSONResponse(await asyncio.to_thread(_read), headers={"Cache-Control": "no-store"})

    @app.post("/api/evolution/run")
    async def evolution_run_api(request: Request) -> JSONResponse:
        """手动触发一轮基于历史运行日志的自我进化（蒸馏精简技能 + 沉淀避坑规则 + 整理记忆）。"""
        _require_token_header(request)
        from ..gui_agent import BoundedMemory, EpisodicMemory, SelfEvolver, make_postmortem_reflector
        from ..human_teaching import default_knowledge_root

        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        logs_root = str(body.get("logs_root") or (default_knowledge_root(cfg) / "logs"))
        use_llm = bool(body.get("use_llm", True))

        def _run():
            root = Path(logs_root).parent
            from ..gui_agent import CodeSkillLibrary
            arb = getattr(getattr(cfg, "decision", None), "arbiter", None)
            reflector = make_postmortem_reflector(getattr(arb, "planner", None)) if use_llm else None
            ev = SelfEvolver(
                skills=_skill_lib(),
                code_skills=CodeSkillLibrary(root / "code_skills"),
                episodic=EpisodicMemory(root / "episodic.json"),
                memory=BoundedMemory(root / "MEMORY.md"),
                reflector=reflector,
                history_dir=root,
                always_reflect=bool(getattr(getattr(cfg, "neural", None), "always_summarize", True)),
            )
            return {"ok": True, **ev.evolve_from_logs(logs_root)}

        return JSONResponse(await asyncio.to_thread(_run))

    @app.get("/api/code-skills")
    async def code_skills_list_api(request: Request, include_drafts: bool = True) -> JSONResponse:
        """查看已沉淀的程序化 Code-as-Skill 代码技能资产。"""
        _require_token_header(request)
        from ..gui_agent import CodeSkillLibrary
        from ..paths import data as data_path

        def _read():
            lib = CodeSkillLibrary(data_path("real_videos") / "code_skills")
            cards = lib.list_all(include_drafts=include_drafts)
            return {"ok": True, "count": len(cards), "skills": [c.model_dump() for c in cards]}

        return JSONResponse(await asyncio.to_thread(_read), headers={"Cache-Control": "no-store"})

    @app.post("/api/code-skills/audit")
    async def code_skills_audit_api(request: Request) -> JSONResponse:
        """对一段 CodeAct 脚本执行 3 级静态 AST 安全审计（SAFE / CONFIRM_REQUIRED / BLOCKED）。"""
        _require_token_header(request)
        from ..gui_agent import audit_code_risk

        body = await request.json()
        code = str((body or {}).get("code") or "")
        lang = str((body or {}).get("language") or "python")
        level, reason = audit_code_risk(code, lang)
        return JSONResponse({"ok": True, "risk": level.value, "reason": reason})

    # Resource elements (img/MJPEG) cannot set authentication headers.
    media_cookie = token_urlsafe(32)

    def media_ticket(expires):
        return str(expires) + "." + hmac.digest(media_cookie.encode(), str(expires).encode(), "sha256").hex()

    def valid_media_ticket(ticket):
        try:
            expiry = int(ticket.split(".", 1)[0])
        except (ValueError, AttributeError):
            return False
        return time.time() < expiry <= int(time.time()) + 3600 and check_token(ticket, media_ticket(expiry))

    @app.post("/api/media-session")
    async def media_session(request: Request):
        _require_token_header(request)
        response = JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})
        response.set_cookie("ag_media", media_ticket(int(time.time()) + 3600), httponly=True, samesite="strict",
                            secure=request.url.scheme == "https", max_age=3600)
        return response

    def _require_token_header(request: Request) -> None:
        """本地默认**免鉴权**：局域网自用还要粘 token 只是给自己添堵。

        需要暴露到不可信网络时把 server.require_token 打开，行为与之前一致
        （常数时间比较、无 token 401/1008）。
        """
        if not cfg.server.require_token:
            return
        if (request.method == "GET" and request.url.path in {"/api/stream.mjpg", "/api/assistant/frame", "/review/img"}
                and valid_media_ticket(request.cookies.get("ag_media"))):
            return
        provided = request.headers.get("x-token")
        if not check_token(provided, token):
            raise HTTPException(status_code=401, detail="unauthorized")

    # ---------------- 代理上行通道 ----------------

    @app.websocket("/ws/agent")
    async def agent_ws(ws: WebSocket) -> None:
        if cfg.server.require_token:
            provided = ws.headers.get("x-token")
            if not check_token(provided, token):
                await ws.close(code=1008, reason="unauthorized")
                return
        await ws.accept()
        hello_seen = False
        agent_name = "unknown"
        log.info("代理已连接")
        try:
            while True:
                raw = await ws.receive()
                if raw.get("type") == "websocket.disconnect":
                    break
                msg = raw.get("bytes") or raw.get("text")
                if msg is None:
                    continue
                kind, payload = unpack_message(msg)
                if kind == "json":
                    mtype = payload.get("type")
                    if mtype == "hello":
                        h = HelloMsg.model_validate(payload)
                        if not hello_seen:
                            old = hub.agent_ws
                            hub.agent_ws = ws
                            if old is not None and old is not ws:
                                with contextlib.suppress(Exception):
                                    await old.close(code=1012, reason="replaced by new agent")
                        hello_seen = True
                        agent_name = h.agent
                        # 下发采集参数（服务端为准）
                        await ws.send_text(
                            dumps(
                                SetCaptureMsg(
                                    fps=cfg.capture.fps,
                                    jpeg_quality=cfg.capture.jpeg_quality,
                                )
                            )
                        )
                        await ws.send_text(dumps(AckMsg(ok=True)))
                    elif mtype == "ping":
                        await ws.send_text(dumps(PongMsg(ts_ms=payload.get("ts_ms", 0))))
                    else:
                        await ws.send_text(dumps(AckMsg(ok=False, error="unknown type")))
                elif kind == "jpeg":
                    if not hello_seen:
                        await ws.send_text(dumps(AckMsg(ok=False, error="hello first")))
                        continue
                    try:
                        summary = hub.on_frame(payload["jpeg"], payload["ts_ms"])
                    except ValueError as e:
                        await ws.send_text(dumps(AckMsg(ok=False, error=str(e))))
                        continue
                    # 每帧回执（小 JSON，代理可据此自适应）
                    await ws.send_text(dumps({"type": "frame_ack", **summary}))
        except ValueError:
            await ws.close(code=1007, reason="invalid message")
        except WebSocketDisconnect:
            pass
        finally:
            if hub.agent_ws is ws:
                hub.agent_ws = None
            log.info("代理断开: %s", agent_name)

    # ---------------- 仪表盘 ----------------

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> str:
        return dashboard_html

    @app.get("/api/state")
    async def state(request: Request) -> JSONResponse:
        # 只读状态也要求 token，避免局域网内信息泄露
        _require_token_header(request)
        return JSONResponse(hub.snapshot())

    @app.get("/api/autonomy")
    async def autonomy(request: Request) -> JSONResponse:
        """自主恢复 / 模型调用状态（排障用：卡在哪一级、模型说了什么）。"""
        _require_token_header(request)
        snap = hub.snapshot()
        return JSONResponse({
            "state": snap["state"],
            "autonomy": snap["autonomy"],
            "frame_gap_s": snap["frame_gap_s"],
            "frame_stalled": snap["frame_stalled"],
        })

    @app.get("/api/stream.mjpg")
    async def stream_mjpg(request: Request):
        _require_token_header(request)
        interval = 1.0 / max(1.0, cfg.server.dash_fps)
        boundary = "autogameframe"

        async def gen():
            last = 0.0
            while True:
                now = time.monotonic()
                if now - last < interval:
                    await asyncio.sleep(max(0.0, interval - (now - last)))
                last = time.monotonic()
                jpg = hub.annotated_jpeg()
                if jpg is None:
                    await asyncio.sleep(0.2)
                    continue
                yield (
                    b"--" + boundary.encode() + b"\r\n"
                    b"Content-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
                )

        return StreamingResponse(
            gen(), media_type=f"multipart/x-mixed-replace; boundary={boundary}"
        )

    # ---------------- 控制接口（写操作，必须 token） ----------------

    @app.post("/api/control/{action}")
    async def control(action: str, request: Request) -> JSONResponse:
        _require_token_header(request)
        try:
            result = hub.control(action)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return JSONResponse(result)

    @app.post("/api/capture")
    async def set_capture(request: Request) -> JSONResponse:
        """调整代理采集参数。**会立刻推给已连接的代理**，不用等它重连。"""
        _require_token_header(request)
        body = await request.json()
        m = SetCaptureMsg.model_validate({**body, "type": "set_capture"})
        if m.fps is not None:
            cfg.capture.fps = m.fps
        if m.jpeg_quality is not None:
            cfg.capture.jpeg_quality = m.jpeg_quality
        pushed = await _push_capture(hub, cfg)
        return JSONResponse({"ok": True, "pushed": pushed,
                             "note": "" if pushed else "当前没有代理连接，参数会在它连上时下发"})

    @app.post("/api/locate")
    async def locate(request: Request) -> JSONResponse:
        """对话定稿的位置查询接口：
        POST {"target": "red"|"gold"|"pink"|...} → {"found":true, "center":[x,y], ...}
        在最新一帧上运行检测，返回目标颜色光柱的地面坐标（无目标 found=false）。
        Detector 实例跨调用复用（时域确认依赖连续帧）。
        """
        _require_token_header(request)
        body = await request.json()
        target = str(body.get("target", "")).strip().lower()
        with hub._lock:
            st = hub._latest_scene
        if st is None:
            return JSONResponse({"found": False, "reason": "尚无已处理画面"})
        want_all = target in ("", "any", "all")
        hits = [p for p in st.pillars if want_all or p.color == target]
        if not hits:
            return JSONResponse({"found": False, "target": target,
                                 "available": sorted({p.color for p in st.pillars})})
        p = hits[0]  # 距中心最近
        return JSONResponse({
            "found": True,
            "target": p.color,
            "center": [p.cx, p.cy],
            "ground": [p.x, p.y],
            "bbox": [p.cx - p.w // 2, p.cy - p.h // 2, p.w, p.h],
            "area": p.area,
            "distance": round(p.distance, 1),
            "click_point": [p.x, p.y + cfg.decision.ground_click_offset_px],
        })

    # ---------------- 设置页：配置 / 预设 / 标定 / 告警 ----------------

    @app.get("/settings", response_class=HTMLResponse)
    async def settings_page() -> str:
        return (_ASSETS.parent / "web" / "settings.html").read_text(encoding="utf-8")

    @app.get("/api/config")
    async def get_config(request: Request) -> JSONResponse:
        from .settings import LIVE_FIELDS, agent_report, input_report, public_config
        from ..presets import DESCRIPTIONS

        _require_token_header(request)
        return JSONResponse({
            "config": public_config(cfg),
            "input_report": input_report(cfg),
            # 游戏者：目标/技能这类"知识"的状态。改知识文件需要重启（不像键位能就地派生），
            # 所以这里只报状态，不进 LIVE_FIELDS。
            "agent_report": agent_report(cfg, getattr(profile, "root", None)),
            "presets": DESCRIPTIONS,
            "live_fields": list(LIVE_FIELDS),
            "config_path": config_path,
        })

    @app.post("/api/config")
    async def patch_config(request: Request) -> JSONResponse:
        """局部更新配置：校验 → 原地生效 → 写入覆盖文件。

        校验失败整批不生效（半套配置比不配置更危险），错误字段回给页面。
        """
        from .settings import ConfigError, apply_patch, save_overlay

        _require_token_header(request)
        body = await request.json()
        patch = body.get("patch") if isinstance(body, dict) else None
        if not isinstance(patch, dict):
            raise HTTPException(status_code=400, detail="body 需要 {\"patch\": {...}}")
        try:
            res = apply_patch(cfg, patch)
        except ConfigError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        saved = ""
        if config_path:
            try:
                saved = save_overlay(config_path, patch)
            except OSError as e:
                log.warning("配置已生效但写盘失败: %s", e)
        if res["changed"]:
            log.info("配置已更新 %d 项: %s", len(res["changed"]),
                     ", ".join(res["changed"][:8]))
        return JSONResponse({"ok": True, "saved": saved, **res})

    # ---------------- 二次进化 ----------------

    @app.get("/api/evolve")
    async def evolve_state(request: Request) -> JSONResponse:
        """当前代数、材料体检、它认为缺什么、以及"持续学习"现在在干什么。"""
        _require_token_header(request)
        if profile is None:
            teaching = await asyncio.to_thread(lambda: _human_hub().overview())
            return JSONResponse({
                "ok": False,
                "mode": "universal",
                "error": "没有绑定 profile（单游戏模式）",
                "teaching": teaching,
            })
        from .. import evolve as ev
        from .. import learner as lr

        audit = await asyncio.to_thread(ev.audit_materials, profile)
        busy_now = hub.fsm.state.value != "PAUSED"
        learn = await asyncio.to_thread(lr.snapshot, profile, cfg, busy=busy_now)
        wanted_path = ev.evolve_root(profile) / "wanted.json"
        wanted = {}
        if wanted_path.exists():
            try:
                wanted = json.loads(wanted_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                wanted = {}

        def _row(g) -> dict:
            """一代 + 它带来的变化。页面要能回答"这次多认了什么"。"""
            d = g.to_dict()
            dp = Path(g.root) / "delta.json"
            if dp.exists():
                try:
                    raw = json.loads(dp.read_text(encoding="utf-8"))
                    kn = raw.get("knowledge") or {}
                    d["delta"] = {
                        "ma": len(raw.get("added") or []),
                        "mc": len(raw.get("changed") or []),
                        "mr": len(raw.get("removed") or []),
                        "ka": int(kn.get("n_added") or 0),
                        "kr": int(kn.get("n_removed") or 0),
                        "blind": bool(raw.get("blind")),
                        "vs": raw.get("vs") or "",
                    }
                except Exception:  # noqa: BLE001
                    pass
            return d

        teaching = await asyncio.to_thread(lambda: _human_hub().overview())
        return JSONResponse({
            "ok": True,
            "mode": "profile",
            "profile": profile.id,
            "active": ev.active_id(profile),
            "generations": [_row(g) for g in ev.list_generations(profile)],
            "audit": audit.to_dict(),
            "audit_summary": audit.summary(),
            "learner": learn,
            "wanted": wanted.get("asks") or [],
            "history": ev.history(profile, limit=8),
            "teaching": teaching,
        })

    @app.post("/api/evolve/run")
    async def evolve_run(request: Request) -> JSONResponse:
        """手动催一次（"现在学"）。有 profile 时走代际回归；无 profile 时走通用三层日志自进化。"""
        _require_token_header(request)
        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        use_model = bool(body.get("use_model", True))

        if profile is None:
            def _run_universal() -> dict[str, Any]:
                from ..gui_agent import CodeSkillLibrary, SelfEvolver, make_postmortem_reflector

                hh = _human_hub()
                arb = getattr(getattr(cfg, "decision", None), "arbiter", None)
                reflector = make_postmortem_reflector(getattr(arb, "planner", None)) if use_model else None
                ev_u = SelfEvolver(
                    skills=_skill_lib(),
                    code_skills=CodeSkillLibrary(hh.root_dir / "code_skills"),
                    episodic=hh.episodic,
                    memory=hh.memory,
                    reflector=reflector,
                    history_dir=hh.root_dir,
                    always_reflect=bool(getattr(getattr(cfg, "neural", None), "always_summarize", True)),
                )
                removed, mem_msg = hh.memory.consolidate()
                logs_dir = hh.root_dir / "logs"
                res_u = ev_u.evolve_from_logs(logs_dir) if logs_dir.exists() else {
                    "tasks_analyzed": 0, "avg_efficiency": 0.0, "total_wasted_steps": 0, "results": [],
                }
                return {
                    "ok": True,
                    "mode": "universal",
                    "kind": "universal_evolved",
                    "message": f"通用三层学习完成：复盘 {res_u.get('tasks_analyzed', 0)} 个任务，{mem_msg}",
                    "memory_removed": removed,
                    **res_u,
                }

            return JSONResponse(await asyncio.to_thread(_run_universal))

        from .. import learner as lr

        res = await asyncio.to_thread(lr.learn, profile, cfg,
                                     source="manual", use_model=use_model)
        return JSONResponse({"ok": bool(res.get("ok")), **res})

    @app.post("/api/evolve/auto")
    async def evolve_auto(request: Request) -> JSONResponse:
        """开关持续学习。存在 learner.json（数据根），重启和升级都不丢。"""
        _require_token_header(request)
        if profile is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile"})
        from .. import learner as lr

        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        st = await asyncio.to_thread(lr.set_enabled, profile, cfg,
                                     bool(body.get("enabled", True)))
        return JSONResponse({"ok": True, "enabled": bool(st.enabled)})

    @app.get("/api/game-guides")
    async def get_game_guides(request: Request):
        _require_token_header(request)
        from ..game_guides import read_guides
        return {"guides": await asyncio.to_thread(read_guides)}

    @app.post("/api/game-guides")
    async def set_game_guide(request: Request):
        _require_token_header(request)
        from ..game_guides import save_guide
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(422, "请选择游戏并填写玩法说明")
        game = body.get("game")
        text = body.get("text")
        try:
            await asyncio.to_thread(save_guide, game, text)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        sync_res = await asyncio.to_thread(lambda: _human_hub().sync_game_guide(str(game or ""), str(text or "")))
        return {"ok": True, "sync": sync_res}

    @app.post("/api/evolve/note")
    async def evolve_note(request: Request) -> JSONResponse:
        """补一条人工经验：同时打通旧版 profile 手册（如有）与三层神经知识库（始终生效）。"""
        _require_token_header(request)
        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        when = str(body.get("when") or "")
        todo = str(body.get("todo") or "")
        scope = str(body.get("scope") or (getattr(profile, "id", "") if profile is not None else "") or "通用")
        note_id = str(body.get("note_id") or "")
        kind = str(body.get("kind") or "experience")
        promote_instinct = bool(body.get("promote_instinct", False))
        instinct_keys = str(body.get("instinct_keys") or "")
        trigger_keywords = body.get("trigger_keywords") if isinstance(body.get("trigger_keywords"), list) else ()

        legacy_file = ""
        legacy_block = ""
        if profile is not None:
            from ..teach import append_note
            try:
                path, block = await asyncio.to_thread(append_note, profile, when, todo)
                legacy_file = str(path.name)
                legacy_block = block
            except ValueError as e:
                return JSONResponse({"ok": False, "error": str(e)})
            except Exception as e:  # noqa: BLE001
                log.exception("写 profile 补充经验失败")
                return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {e}"})

        try:
            hub_res = await asyncio.to_thread(
                lambda: _human_hub().add_or_update_note(
                    when,
                    todo,
                    scope=scope,
                    note_id=note_id,
                    kind=kind,
                    promote_instinct=promote_instinct,
                    instinct_keys=instinct_keys,
                    trigger_keywords=trigger_keywords,
                    source="web_settings",
                )
            )
        except ValueError as e:
            return JSONResponse({"ok": False, "error": str(e)})
        except Exception as e:  # noqa: BLE001
            log.exception("同步三层知识库失败")
            return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {e}"})

        return JSONResponse({
            **hub_res,
            "file": legacy_file or hub_res.get("file", "HUMAN_TEACHING.md"),
            "added": legacy_block or f"{when} → {todo}",
            "legacy_synced": bool(legacy_file),
        })

    # ---------------- 统一人工教授与即时补充学习 API ----------------

    @app.get("/api/teaching/overview")
    async def teaching_overview_api(request: Request, limit: int = 10) -> JSONResponse:
        """统一返回三层知识库：人工经验、玩法说明、本能条件反射、任务总结与游戏冠军策略。"""
        _require_token_header(request)
        res = await asyncio.to_thread(lambda: _human_hub().overview(summary_limit=max(1, min(50, int(limit)))))
        return JSONResponse(res, headers={"Cache-Control": "no-store"})

    @app.post("/api/teaching/supplement")
    async def teaching_supplement_api(request: Request) -> JSONResponse:
        """即时补充内容并继续学习更新：不覆盖原有知识，立即更新玩法说明、记忆、策略并可选触发复盘。"""
        _require_token_header(request)
        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        target = str(body.get("target") or body.get("scope") or "通用")
        text = str(body.get("text") or "").strip()
        category = str(body.get("category") or "strategy")
        update_guide = bool(body.get("update_guide", True))
        promote_instinct = bool(body.get("promote_instinct", False))
        instinct_keys = str(body.get("instinct_keys") or "")
        run_evolution = bool(body.get("run_evolution", False))

        def _do() -> dict[str, Any]:
            hh = _human_hub()
            out = hh.append_supplement(
                target,
                text,
                category=category,
                update_guide=update_guide,
                promote_instinct=promote_instinct,
                instinct_keys=instinct_keys,
            )
            if run_evolution:
                from ..gui_agent import CodeSkillLibrary, SelfEvolver

                ev_u = SelfEvolver(
                    skills=_skill_lib(),
                    code_skills=CodeSkillLibrary(hh.root_dir / "code_skills"),
                    episodic=hh.episodic,
                    memory=hh.memory,
                    reflector=None,
                    history_dir=hh.root_dir,
                    always_reflect=False,
                )
                logs_dir = hh.root_dir / "logs"
                out["evolution"] = ev_u.evolve_from_logs(logs_dir) if logs_dir.exists() else {"tasks_analyzed": 0}
            return out

        try:
            res = await asyncio.to_thread(_do)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return JSONResponse(res)

    @app.delete("/api/teaching/note/{note_id}")
    async def teaching_delete_note_api(note_id: str, request: Request) -> JSONResponse:
        _require_token_header(request)
        res = await asyncio.to_thread(lambda: _human_hub().delete_note(note_id))
        if not res.get("ok"):
            raise HTTPException(404, res.get("error") or "未找到经验条目")
        return JSONResponse(res)

    @app.delete("/api/teaching/reflex/{reflex_name}")
    async def teaching_delete_reflex_api(reflex_name: str, request: Request) -> JSONResponse:
        _require_token_header(request)
        res = await asyncio.to_thread(lambda: _human_hub().delete_reflex(reflex_name))
        if not res.get("ok"):
            raise HTTPException(400, res.get("message") or "删除失败")
        return JSONResponse(res)

    # ---------------- 万能一句话编译器 & 一屏活体工作台 API ----------------

    @app.get("/api/workbench/state")
    async def workbench_state_api(request: Request, limit: int = 16) -> JSONResponse:
        """一次返回活体神经工作台所需的全部实时状态（运行态 + 三层开关 + 知识库 + 技能）。"""
        _require_token_header(request)

        def _gather() -> dict[str, Any]:
            snap = hub.snapshot()
            hh = _human_hub()
            ov = hh.overview(summary_limit=max(1, min(50, int(limit))))
            skills_out: list[dict[str, Any]] = []
            try:
                cards = _skill_lib().load_all(include_drafts=False)
                for c in cards[:30]:
                    skills_out.append({
                        "name": c.name,
                        "category": c.category,
                        "description": c.description,
                        "uses": int(getattr(c, "uses", 0) or 0),
                    })
            except Exception:  # noqa: BLE001
                pass
            neural_dict = cfg.neural.model_dump() if hasattr(cfg, "neural") else {}
            neural_dict["humanize_enabled"] = bool(getattr(getattr(cfg.decision, "humanize", None), "enabled", False))
            return {
                "ok": True,
                "runtime": snap,
                "neural": neural_dict,
                "teaching": ov,
                "skills": skills_out,
                "xp_hub": xp_mgr.status_snapshot(limit=10),
                "has_profile": profile is not None,
            }

        return JSONResponse(await asyncio.to_thread(_gather), headers={"Cache-Control": "no-store"})

    @app.post("/api/omni")
    async def omni_command_api(request: Request) -> JSONResponse:
        """万能一句话入口：自动识别并分流为 改配置 / 设本能 / 整段吸收 / 教经验 / 复盘 / 执行任务。"""
        _require_token_header(request)
        from ..game_guides import read_guides
        from ..omni_compiler import classify_intent, execute_omni

        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        text = str(body.get("text") or "").strip()
        mode = str(body.get("mode") or "auto").strip()
        scope = str(body.get("scope") or "").strip()
        context_goal = str(body.get("context_goal") or "").strip()
        if not text:
            raise HTTPException(422, "请输入一句话（任务、经验、本能键或配置开关）")

        guides = await asyncio.to_thread(read_guides)
        preview = classify_intent(text, mode=mode, scope=scope, extra_guides=guides)

        # Background XP workflows launched directly from Omni-Bar!
        if preview["intent"] == "learn_web":
            topic = str(preview.get("topic") or preview.get("scope") or text)
            job = xp_mgr.submit("learn_web", {"topic": topic, "game": topic, "use_llm": True})
            return JSONResponse({
                "ok": True,
                "intent": "learn_web",
                "scope": topic,
                "message": f"已启动后台联网学习「{topic}」（任务 {job.id}）",
                "detail": "正在网上检索攻略并提炼写入三层知识库，可在「自动修炼」标签查看实时进度",
                "job": job.to_dict(),
                "undo": None,
            })
        if preview["intent"] == "pack":
            job = xp_mgr.submit("pack", {"hid_only": True})
            return JSONResponse({
                "ok": True,
                "intent": "pack",
                "scope": "J1900",
                "message": f"已启动 J1900 大脑打包（任务 {job.id}）",
                "detail": "打包完成后可在「自动修炼」一键下载 j1900_brain_pack.tar.gz",
                "job": job.to_dict(),
                "undo": None,
            })
        if preview["intent"] == "run_batch":
            job = xp_mgr.submit("run_batch", {"tasks": preview.get("tasks", ""), "rounds": preview.get("rounds", 1)})
            return JSONResponse({
                "ok": True,
                "intent": "run_batch",
                "scope": "批量修炼",
                "message": f"已启动后台循环修炼 [{preview.get('tasks')}] ×{preview.get('rounds', 1)} 轮",
                "detail": f"任务编号 {job.id}，可在「自动修炼」实时观察日志并随时停止",
                "job": job.to_dict(),
                "undo": None,
            })

        # Execution tasks reuse the real desktop / assistant pipeline with full session cookies
        if preview["intent"] == "task":
            resp = await desktop_reply(request, text)
            if resp is None:
                resp = await interpret_turn(request, text, use_model=True)
            try:
                payload = json.loads(resp.body.decode("utf-8"))
            except Exception:  # noqa: BLE001
                payload = {"ok": True, "message": "指令已提交"}
            out = {
                "ok": bool(payload.get("ok", True)),
                "intent": "task",
                "scope": preview.get("scope") or "通用",
                "message": str(payload.get("message") or payload.get("reply") or payload.get("error") or "指令已执行"),
                "detail": str(payload.get("group") or payload.get("source") or ""),
                "task_result": payload,
                "undo": None,
            }
            merged_resp = JSONResponse(out, headers={"Cache-Control": "no-store"})
            for k, v in resp.raw_headers:
                if k.lower() == b"set-cookie":
                    merged_resp.raw_headers.append((k, v))
            return merged_resp

        try:
            res = await asyncio.to_thread(
                lambda: execute_omni(
                    text,
                    cfg=cfg,
                    config_path=config_path,
                    human_hub=_human_hub(),
                    skill_lib_fn=_skill_lib,
                    mode=mode,
                    scope=scope,
                    context_goal=context_goal,
                )
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return JSONResponse(res, headers={"Cache-Control": "no-store"})

    # ---------------- 后台自动修炼 & J1900 大脑打包 API (/api/xp/*) ----------------

    @app.get("/api/xp/status")
    async def xp_status_api(request: Request, limit: int = 12) -> JSONResponse:
        """返回当前大脑 XP 等级、正在执行的修炼任务、近期修炼历史及打包状态。"""
        _require_token_header(request)
        res = await asyncio.to_thread(lambda: xp_mgr.status_snapshot(limit=max(1, min(40, int(limit)))))
        return JSONResponse(res, headers={"Cache-Control": "no-store"})

    @app.post("/api/xp/jobs")
    async def xp_submit_job_api(request: Request) -> JSONResponse:
        """免 PowerShell 一键提交后台修炼任务（learn_web / run_goal / run_batch / study_video / evolve / pack）。"""
        _require_token_header(request)
        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        kind = str(body.get("kind") or "").strip()
        params = dict(body.get("params") or {})
        # Allow flat payload fields too for maximum caller ergonomics!
        for k in ("topic", "game", "goal", "goals", "tasks", "rounds", "video_path", "every", "max_frames", "use_vlm", "use_llm", "no_llm", "no_reflect", "hid_only", "track", "laps", "round_s", "launch"):
            if k in body and k not in params:
                params[k] = body[k]
        try:
            job = xp_mgr.submit(kind, params)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return JSONResponse({"ok": True, "job": job.to_dict()}, headers={"Cache-Control": "no-store"})

    @app.get("/api/xp/jobs/{job_id}")
    async def xp_get_job_api(job_id: str, request: Request) -> JSONResponse:
        _require_token_header(request)
        job = xp_mgr.get_job(job_id)
        if job is None:
            raise HTTPException(404, f"未找到修炼任务 {job_id}")
        return JSONResponse({"ok": True, "job": job}, headers={"Cache-Control": "no-store"})

    @app.post("/api/xp/jobs/{job_id}/stop")
    async def xp_stop_job_api(job_id: str, request: Request) -> JSONResponse:
        _require_token_header(request)
        return JSONResponse(xp_mgr.stop(job_id))

    @app.post("/api/xp/stop")
    async def xp_stop_active_api(request: Request) -> JSONResponse:
        _require_token_header(request)
        return JSONResponse(xp_mgr.stop(""))

    @app.get("/api/xp/pack/download")
    async def xp_download_pack_api(request: Request):
        _require_token_header(request)
        p = xp_mgr.latest_pack_path()
        if not p.exists():
            raise HTTPException(404, "尚未生成 J1900 大脑包，请先点击打包")
        return FileResponse(str(p), filename=p.name, media_type="application/gzip")

    @app.post("/api/evolve/rollback")
    async def evolve_rollback(request: Request) -> JSONResponse:
        """退回上一代。事故现场的第一动作，所以它必须比"重新进化"更快。"""
        _require_token_header(request)
        if profile is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile"})
        from .. import evolve as ev

        ok, msg = await asyncio.to_thread(ev.rollback, profile)
        return JSONResponse({"ok": ok, "message": msg, "active": ev.active_id(profile)})

    # ---------------- 指令组：喊一句就跑整套 ----------------

    @app.get("/api/groups")
    async def groups_state(request: Request) -> JSONResponse:
        """列出能喊的组、每个缺什么，以及世界层的规模。

        `ready=False` 的组也列出来 —— 它缺的是模板，不是不存在。藏起来会让人
        以为自己没教会，其实是没截图。
        """
        _require_token_header(request)
        if profile is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile"})
        from .. import groups as gp

        def _read():
            world = gp.load_world(profile)
            tpl = gp.group_templates_dir(profile)
            rows, conflicts, orphans = [], [], []
            for g in gp.load_groups(profile):
                gaps = g.gaps(world, tpl)
                rows.append({**g.to_dict(), "gaps": gaps, "ready": not gaps,
                             "say_line": g.say_line()})
            root = gp.groups_root(profile)
            for name, key in (("_conflicts.json", "conflicts"),
                              ("_orphans.json", "orphans")):
                p = root / name
                if p.exists():
                    try:
                        obj = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:  # noqa: BLE001
                        obj = {}
                    if key == "conflicts":
                        conflicts = obj.get("conflicts") or []
                    else:
                        orphans = obj.get("orphans") or []
            return {
                "ok": True,
                "world": {"scenes": world.known_scenes(),
                          "objects": sorted(world.objects),
                          "keys": world.keys,
                          "terms": len(world.terms),
                          "taboos": len(world.taboos)},
                "groups": rows, "conflicts": conflicts, "orphans": orphans,
                "active_task": (_HUB.ui_task.status() if _HUB and _HUB.ui_task else None),
            }

        return JSONResponse(await asyncio.to_thread(_read))

    @app.post("/api/groups/sync")
    async def groups_sync(request: Request) -> JSONResponse:
        """手册改了立刻同步，不等出代。组是数据，不吃回归。"""
        _require_token_header(request)
        if profile is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile"})
        from .. import groups as gp

        try:
            info = await asyncio.to_thread(gp.sync_from_lessons, profile)
        except Exception as e:  # noqa: BLE001
            log.exception("同步指令组失败")
            return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {e}"})
        return JSONResponse({"ok": True, **info})

    @app.post("/api/groups/route")
    async def groups_route(request: Request) -> JSONResponse:
        """只试匹配，不执行。页面上的"喊一句"用它 —— 想先看它听懂了没有再跑。"""
        _require_token_header(request)
        if profile is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile"})
        from .. import groups as gp

        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        text = str(body.get("text") or "").strip()

        def _do():
            world = gp.load_world(profile)
            r = gp.route(text, gp.load_groups(profile), world)
            out = r.to_dict()
            # ok 表示"认出这一组了吗"，不是"接口通不通"。覆盖它会害页面把
            # "没听懂"显示成"还跑不了" —— 两种状态对用户是完全不同的两件事。
            out["routed"] = r.ok
            # 缺口一起带回去：只"听"的时候最该看到的就是"认出来了，但缺什么"，
            # 不然用户点了「开始」才知道跑不了。
            gaps = r.group.gaps(world, gp.group_templates_dir(profile)) if r.group else []
            out["gaps"] = gaps
            out["ready"] = bool(r.group) and not gaps
            return out

        return JSONResponse(await asyncio.to_thread(_do))

    @app.post("/api/command")
    async def run_command(request: Request) -> JSONResponse:
        """用户的命令进来：认出是哪一组就交给组执行器，认不出就把候选摆出来。

        认不出时**不执行任何动作**。猜错的代价是几十秒到几分钟的错误操作，
        而"没听懂"只丢几秒钟。这一条比召回率重要。
        """
        _require_token_header(request)
        from .. import groups as gp

        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        text = str(body.get("text") or "").strip()
        if not text:
            return JSONResponse({"ok": False, "error": "命令是空的"})

        if response := await desktop_reply(request, text):
            return response
        if profile is not None:
            result = gp.start_group(profile, hub, text, force=bool(body.get("force")))
            if result.get("routed") or result.get("ambiguous"):
                return JSONResponse(result)
        return await interpret_turn(request, text)

    # ---------------- 对话助手 ----------------
    # 四个入口对应四种东西：说话、切模式、看现场、改规则。
    # 注意 `/api/command`（喊组名）和这里不是一回事：那个是发起任务，
    # 这里是"和人交流并把结论变成可回滚的改动"。

    @app.get("/api/assistant")
    async def assistant_state(request: Request) -> JSONResponse:
        _require_token_header(request)
        from ..assistant import voice

        snap = asst.modes.snapshot()
        return JSONResponse({
            "ok": True,
            "mode": snap,
            "dialog": asst.dialog.snapshot(limit=12),
            "recent": asst.recent.snapshot(seconds=60, limit=20),
            "patches": (asst.patches.history(limit=8) if asst.patches else []),
            "voice": voice.capabilities(cfg),
            "suppressed": int(getattr(getattr(hub, "executor", None),
                                      "suppressed", 0) or 0),
            "model_ready": asst._model_ready(),
            "health": hub.health.status(),
            "experience": (hub.experience.summary()
                           if getattr(hub, "experience", None) else None),
        })

    @app.get("/api/health")
    async def health_state(request: Request) -> JSONResponse:
        """上线后体检：现在跟基线比是快了还是慢了、卡没卡、有没有自己回滚过。"""
        _require_token_header(request)
        return JSONResponse({"ok": True, **hub.health.status(),
                             "incidents": list(hub._health_incidents)})

    # ---------------- 上真机前自检 ----------------
    # doctor 管"能不能起来"，这里管"起来之后会不会真的动手、动得对不对"。
    # 两者在页面上放在一起看，但结论分开说 —— 混成一个"通过/不通过"会让人
    # 以为 dryrun 跑通就等于真机验证过了。

    @app.get("/api/preflight")
    async def preflight(request: Request) -> JSONResponse:
        _require_token_header(request)
        from .. import preflight as pf

        # 在跑的时候不碰串口：探活插一句 ping 会抢走正在下发命令的回显，
        # 既可能把好固件误判成故障，也会打乱那条命令的 ack。
        running = hub.fsm.state.value != "PAUSED"
        res = await asyncio.to_thread(
            pf.run, hub.cfg, hub, hub.executor, "", allow_io=not running)
        res["text"] = pf.as_text(res)
        return JSONResponse(res)

    # ---------------- 经验闭环（候选 → 晋升 / 驳回） ----------------
    # 体检发现问题只是"候选"，不直接改手册：同一个问题要复现够了才算规律。
    # 晋升走的是补丁那条路（预览/校验/留原件/可回滚），没有特权通道。

    @app.get("/api/experience")
    async def experience_list(request: Request) -> JSONResponse:
        _require_token_header(request)
        if hub.experience is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile",
                                 "items": [], "summary": {}})
        return JSONResponse({"ok": True,
                             "items": hub.experience.as_public(limit=30),
                             "rules": hub.experience.rules_learned(),
                             "summary": hub.experience.summary()})

    @app.post("/api/experience/promote")
    async def experience_promote(request: Request) -> JSONResponse:
        _require_token_header(request)
        from ..experience import ExperienceError

        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        if hub.experience is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile"})
        try:
            res = await asyncio.to_thread(hub.experience.promote,
                                          str(body.get("id") or ""), asst.patches)
        except ExperienceError as e:
            return JSONResponse({"ok": False, "error": str(e)})
        # 规则/配置刚写进文件，正在跑的那套还是旧的 —— 不推一遍就等于没学。
        live_msgs: list[str] = []
        if res.get("rule_patch"):
            live_msgs.append(str(await asyncio.to_thread(asst.make_live, "rule", {})))
        if res.get("config_patch"):
            # 配置补丁要带 payload 才对：apply_patch 是"把这份值套进内存"，
            # 不是"重读文件"。传空字典等于什么都没做，却会回"当场生效"。
            cfg_payload = (res["candidate"] or {}).get("config") or {}
            live_msgs.append(str(await asyncio.to_thread(
                asst.make_live, "config", cfg_payload)))
        live = "；".join(x for x in live_msgs if x)

        msg = "已经写进手册，编号 " + res["patch"]["id"]
        if res.get("rule_patch"):
            msg += f"；同时加了一条规则（{res['rule_patch']['id']}）"
        elif res.get("rule_error"):
            msg += "；" + str(res["rule_error"])
        if res.get("config_patch"):
            msg += f"；另外改了配置（{res['config_patch']['id']}）"
        elif res.get("config_error"):
            msg += "；" + str(res["config_error"])
        if live:
            msg += "。" + live
        return JSONResponse({"ok": True, **res, "live": live, "message": msg})

    @app.post("/api/experience/reject")
    async def experience_reject(request: Request) -> JSONResponse:
        _require_token_header(request)
        from ..experience import ExperienceError

        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        if hub.experience is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile"})
        try:
            row = await asyncio.to_thread(hub.experience.reject,
                                          str(body.get("id") or ""),
                                          str(body.get("why") or ""))
        except ExperienceError as e:
            return JSONResponse({"ok": False, "error": str(e)})
        return JSONResponse({"ok": True, "item": row, "message": "已驳回，不再自动提"})

    @app.post("/api/assistant/interpret", include_in_schema=False)
    @app.post("/api/assistant/ask")
    async def assistant_ask(request: Request) -> JSONResponse:
        """说一句话。本地命令会立刻生效，其余交给模型（模型不可用时离线回答）。

        `/api/assistant/interpret` 是别名：对话里给的接口清单用的是这个名字。
        """
        _require_token_header(request)
        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        text = str(body.get("text") or "").strip()
        if not text:
            return JSONResponse({"ok": False, "error": "说点什么"})
        if response := await desktop_reply(request, text):
            return response
        use_model = bool(body.get("use_model", True))
        return await interpret_turn(request, text, use_model=use_model)

    @app.post("/api/assistant/mode")
    async def assistant_mode(request: Request) -> JSONResponse:
        """页面上四选一。和语音说"先停下"走的是同一个 set_mode。"""
        _require_token_header(request)
        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        name = str(body.get("mode") or "").strip()
        try:
            st = await asyncio.to_thread(
                asst.set_mode, name, seconds=body.get("seconds"),
                reason=str(body.get("reason") or "页面切换"))
        except ValueError:
            return JSONResponse({"ok": False, "error": f"没有这个模式: {name}"})
        return JSONResponse({"ok": True, "mode": st})

    @app.post("/api/voice/transcribe", include_in_schema=False)
    @app.post("/api/assistant/voice")
    async def assistant_voice(request: Request) -> JSONResponse:
        """上行一段录音 → 文字 → 走同一套对话。

        `/api/voice/transcribe` 是同一条路的别名：对话里给的接口清单用的是
        这个名字，页面上用的是 `/api/assistant/voice`。两个都留着，
        免得接第三方客户端时为了一个路径名改代码。

        服务端没装 sherpa 时返回 `unsupported=True`，页面据此改用浏览器识别。
        这里**不**尝试"降级识别"：把 webm 硬喂给识别器只会得到一段看着像话的错字。
        """
        _require_token_header(request)
        from ..assistant import voice

        audio = await request.body()
        if not audio:
            return JSONResponse({"ok": False, "error": "没收到音频"})
        try:
            text = await asyncio.to_thread(voice.transcribe, cfg, audio)
        except voice.VoiceUnavailable as e:
            return JSONResponse({"ok": False, "unsupported": True,
                                 "error": str(e), "hint": e.hint})
        if not text:
            return JSONResponse({"ok": False, "error": "没听清，再说一遍？"})
        if response := await desktop_reply(request, text, heard=True):
            return response
        return await interpret_turn(request, text, heard=True)

    @app.post("/api/assistant/tts")
    async def assistant_tts(request: Request):  # noqa: ANN201 - 返回 wav 或 JSON
        """文字 → wav。页面在浏览器没有 SpeechSynthesis 时才用这条。"""
        _require_token_header(request)
        from ..assistant import voice

        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        try:
            wav = await asyncio.to_thread(voice.synthesize, cfg,
                                          str(body.get("text") or ""))
        except voice.VoiceUnavailable as e:
            return JSONResponse({"ok": False, "unsupported": True,
                                 "error": str(e), "hint": e.hint})
        return StreamingResponse(iter([wav]), media_type="audio/wav")

    @app.get("/api/assistant/context")
    async def assistant_context(request: Request) -> JSONResponse:
        """最近 N 秒的现场（页面画时间线用，也是"刚才"的原样）。"""
        _require_token_header(request)
        seconds = float(request.query_params.get("seconds") or 60)
        return JSONResponse({"ok": True, **asst.recent.snapshot(seconds=seconds, limit=80)})

    @app.get("/api/assistant/frame")
    async def assistant_frame(request: Request):
        """"刚才那一帧"到底是哪一帧 —— 按时间戳取最近的一张关键帧。

        存的是**画面变化点**，不是每一帧：1Hz 全存一天下来能把 eMMC 写穿。
        取不到就退回当前这一帧（还活着的话），再没有就是 404。
        """
        _require_token_header(request)
        raw = request.query_params.get("ts") or ""
        ts: float | None = None
        with contextlib.suppress(ValueError):
            ts = float(raw) if raw else None
        path = await asyncio.to_thread(hub.keyframe, ts)
        if path is not None:
            return FileResponse(str(path), media_type="image/jpeg")
        jpeg = hub._latest_jpeg_bytes()
        if jpeg:
            return Response(content=jpeg, media_type="image/jpeg")
        return JSONResponse({"ok": False, "error": "还没有画面"}, status_code=404)

    # ---------------- 改规则（预览 / 应用 / 回滚） ----------------

    @app.post("/api/scripts/patch/preview", include_in_schema=False)
    @app.post("/api/assistant/patch/preview")
    async def patch_preview(request: Request) -> JSONResponse:
        _require_token_header(request)
        from ..assistant.patch import PatchError

        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        if asst.patches is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile"})
        try:
            pv = await asyncio.to_thread(
                asst.patches.preview, str(body.get("kind") or ""),
                body.get("payload") or {}, note=str(body.get("note") or ""),
                text=str(body.get("text") or ""))
        except PatchError as e:
            return JSONResponse({"ok": False, "error": str(e)})
        return JSONResponse({"ok": pv["ok"], **pv})

    @app.post("/api/scripts/patch/apply", include_in_schema=False)
    @app.post("/api/assistant/patch/apply")
    async def patch_apply(request: Request) -> JSONResponse:
        _require_token_header(request)
        from ..assistant.patch import PatchError

        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        if asst.patches is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile"})
        try:
            rec = await asyncio.to_thread(
                asst.patches.apply, str(body.get("kind") or ""),
                body.get("payload") or {}, note=str(body.get("note") or ""),
                text=str(body.get("text") or ""), stamp=str(body.get("stamp") or ""))
        except PatchError as e:
            return JSONResponse({"ok": False, "error": str(e)})
        live = await asyncio.to_thread(asst.make_live, rec["kind"],
                                       body.get("payload") or {})
        return JSONResponse({"ok": True, "patch": rec, "live": live})

    @app.post("/api/scripts/rollback", include_in_schema=False)
    @app.post("/api/scripts/patch/rollback", include_in_schema=False)
    @app.post("/api/assistant/patch/rollback")
    async def patch_rollback(request: Request) -> JSONResponse:
        _require_token_header(request)
        from ..assistant.patch import PatchError

        body = {}
        with contextlib.suppress(Exception):
            body = await request.json() or {}
        if asst.patches is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile"})
        try:
            rec = await asyncio.to_thread(asst.patches.rollback, str(body.get("id") or ""))
        except PatchError as e:
            return JSONResponse({"ok": False, "error": str(e)})
        # 回滚写回了文件，也要让正在跑的东西跟上（规则能重载；配置要重启）
        live = ""
        if rec.get("kind") == "rule":
            live = await asyncio.to_thread(asst.make_live, "rule", {})
        elif rec.get("kind") == "config":
            live = "配置文件已退回；当前进程里还是改过的那套，重启服务后彻底恢复。"
        return JSONResponse({"ok": True, "patch": rec, "live": live})

    @app.get("/api/assistant/patch/{pid}")
    async def patch_detail(pid: str, request: Request) -> JSONResponse:
        """看某一次改动到底改了什么（页面点开那一条时用）。

        账本里每条都存了 diff 和校验结果 —— 只给人看，不给它自己回读，
        免得"上次这样改过就照着来"变成一条隐形的规则。
        """
        _require_token_header(request)
        if asst.patches is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile"})
        rec = await asyncio.to_thread(asst.patches.get, pid)
        if rec is None:
            return JSONResponse({"ok": False, "error": f"没有这个补丁: {pid}"})
        return JSONResponse({"ok": True, "patch": rec})

    @app.get("/api/assistant/history")
    async def assistant_history(request: Request) -> JSONResponse:
        _require_token_header(request)
        limit = int(request.query_params.get("limit") or 30)
        return JSONResponse({"ok": True,
                             "turns": asst.dialog.snapshot(limit=limit)["turns"],
                             "patches": asst.patches.history(limit) if asst.patches else []})

    @app.delete("/api/groups/{gid}")
    async def groups_forget(gid: str, request: Request) -> JSONResponse:
        """忘掉一组。只由人触发 —— 学习过程永远不删组。"""
        _require_token_header(request)
        if profile is None:
            return JSONResponse({"ok": False, "error": "没有绑定 profile"})
        from .. import groups as gp

        ok = await asyncio.to_thread(gp.forget_group, profile, gid)
        return JSONResponse({"ok": ok, "message": "已删掉" if ok else "没有这一组"})

    # ---------------- 引擎版本 ----------------
    # 和"进化"是两件事：进化换配方（设备自己长），升级换引擎（只有人能推）。
    # 页面只做"看"和"退"：装新包要 sudo + 重启服务，从网页点一下只会让人
    # 以为已经换了。所以安装留在 shell，页面负责把话说清楚。

    @app.get("/api/upgrade")
    async def upgrade_state(request: Request) -> JSONResponse:
        _require_token_header(request)
        from .. import upgrade as upg
        from .. import version

        st = await asyncio.to_thread(upg.status, deep=True)
        st["running"] = version.ENGINE_VERSION
        # 指针和正在跑的代码不是同一个 → 说明切过了但还没重启
        st["pending"] = bool(st.get("engine_version")) and st["engine_version"] != st["running"]
        st["can_rollback"] = bool(st.get("previous")) and st["previous"] != st.get("engine_version")
        return JSONResponse(st)

    @app.post("/api/upgrade/rollback")
    async def upgrade_rollback(request: Request) -> JSONResponse:
        """退回上一版引擎。返回 restart_required=True 时，页面会提示"重启后生效"。"""
        _require_token_header(request)
        from .. import upgrade as upg

        res = await asyncio.to_thread(upg.rollback)
        return JSONResponse({"ok": bool(res.get("ok")), **res})

    @app.post("/api/preset/{name}")
    async def apply_named_preset(name: str, request: Request) -> JSONResponse:
        """一键切换拟人度预设（stable / human / custom）。"""
        from .settings import ConfigError, apply_patch, save_overlay
        from ..presets import preset_patch

        _require_token_header(request)
        try:
            patch = preset_patch(name)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        try:
            res = apply_patch(cfg, patch) if patch else {"changed": [],
                                                        "restart_required": []}
        except ConfigError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        saved = ""
        if patch and config_path:
            try:
                saved = save_overlay(config_path, patch)
            except OSError as e:
                log.warning("预设已生效但写盘失败: %s", e)
        log.info("已应用预设 %s（%d 项生效）", name, len(res["changed"]))
        return JSONResponse({"ok": True, "preset": name, "saved": saved, **res})

    # ---------------- 放行度：所有"慢一点/不许动"的开关 ----------------
    # 三档只动节奏类字段（tick_hz、轨迹时长、休息阈值…），安全铁律不在任何
    # 档位的 patch 里 —— 见 limits.SAFETY，那些放宽不会变快，只会变错。

    @app.get("/api/limits")
    async def limits_state(request: Request) -> JSONResponse:
        """当前档位 + 全部限制的当前值/三档值 + 安全铁律 + 被拦计数。"""
        _require_token_header(request)
        from .. import limits as lm

        return JSONResponse(lm.report(hub.cfg, hub.fsm.stats, hub.executor))

    @app.post("/api/limits/{tier}")
    async def limits_apply(tier: str, request: Request) -> JSONResponse:
        """切档。和改配置走同一条路：校验 → 原地生效 → 写覆盖文件。"""
        from .settings import ConfigError, apply_patch, save_overlay
        from .. import limits as lm

        _require_token_header(request)
        try:
            patch = lm.tier_patch(tier)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        try:
            res = apply_patch(hub.cfg, patch)
        except ConfigError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        saved = ""
        if config_path:
            try:
                saved = save_overlay(config_path, patch)
            except OSError as e:
                log.warning("放行度已生效但写盘失败: %s", e)
        # 采集帧率是"决策频率"的真正上限：配置改了必须推到代理，否则就是假生效
        pushed = await _push_capture(hub, hub.cfg)
        log.info("放行度切到 %s（%d 项生效，采集参数已推送=%s）",
                 tier, len(res["changed"]), pushed)
        body = lm.report(hub.cfg, hub.fsm.stats, hub.executor)
        return JSONResponse({"ok": True, "saved": saved, "pushed": pushed,
                             **res, "state": body})

    @app.delete("/api/config/overlay")
    async def drop_overlay(request: Request) -> JSONResponse:
        """删除运行时覆盖文件（回滚到 config.yaml 的原值，需重启生效）。"""
        from .settings import clear_overlay

        _require_token_header(request)
        if not config_path:
            raise HTTPException(status_code=400, detail="未配置 config_path")
        removed = clear_overlay(config_path)
        return JSONResponse({"ok": True, "removed": removed,
                             "note": "已删除覆盖文件，重启后回到 config.yaml 的原始值"})

    @app.get("/api/calibrate")
    async def calibrate(request: Request) -> JSONResponse:
        """相机标定反馈：亮度/清晰度/场景门/A框模板分数 + 文字建议。"""
        _require_token_header(request)
        return JSONResponse(hub.calibration_report())

    @app.post("/api/calibrate/hsv")
    async def calibrate_hsv(request: Request) -> JSONResponse:
        """从当前画面自动采样 HSV 范围（立即生效，并写入覆盖文件）。"""
        from .settings import save_overlay

        _require_token_header(request)
        res = hub.sample_hsv()
        if res.get("ok") and config_path:
            try:
                save_overlay(config_path, {"vision": {"hsv": res["hsv"]}})
            except OSError as e:
                log.warning("HSV 已生效但写盘失败: %s", e)
        return JSONResponse(res)

    @app.post("/api/test/plan")
    async def test_plan(request: Request) -> JSONResponse:
        """试跑：在当前画面上算"接下来几步会做什么"（不产生真实输入）。"""
        _require_token_header(request)
        return JSONResponse(hub.test_plan())

    @app.post("/api/test/send")
    async def test_send(request: Request) -> JSONResponse:
        """把命令真发给执行器（含 RP2040 串口 / hidg），返回 HID 报文。"""
        _require_token_header(request)
        body = await request.json()
        cmds = body.get("commands") if isinstance(body, dict) else None
        if not isinstance(cmds, list):
            raise HTTPException(status_code=400, detail="body 需要 {\"commands\": [...]}")
        return JSONResponse(hub.test_send(cmds))

    @app.get("/api/alerts")
    async def alerts(request: Request) -> JSONResponse:
        _require_token_header(request)
        return JSONResponse(hub.notifier.snapshot())

    @app.post("/api/alerts/test")
    async def alert_test(request: Request) -> JSONResponse:
        """发一条测试告警，验证 webhook / 邮件是否通。"""
        _require_token_header(request)
        hub.notifier.alert("测试告警", "这是一条来自 autogame 设置页的测试消息。",
                           level="info")
        return JSONResponse({"ok": True, "notify": hub.notifier.snapshot()})

    # ---------------- 图片审查页（图上步骤下） ----------------

    @app.get("/review", response_class=HTMLResponse)
    async def review_page() -> str:
        return (_ASSETS.parent / "web" / "review.html").read_text(encoding="utf-8")

    @app.get("/api/review/sources")
    async def review_sources(request: Request) -> JSONResponse:
        _require_token_header(request)
        batch_n = 0
        if (_ASSETS / "batch_report.json").exists():
            d = json.loads((_ASSETS / "batch_report.json").read_text(encoding="utf-8"))
            batch_n = len(d.get("reports", []))
        replays = sorted(p.name for p in (_ASSETS / "frames_replay").glob("*")
                         if (p / "manifest.json").exists())             if (_ASSETS / "frames_replay").exists() else []
        return JSONResponse({"batch": batch_n, "replays": replays})

    def _review_items(src: str, name: str | None) -> list[dict]:
        items: list[dict] = []
        if src == "batch":
            fp = _ASSETS / "batch_report.json"
            if not fp.exists():
                return items
            d = json.loads(fp.read_text(encoding="utf-8"))
            for i, r in enumerate(d.get("reports", []), 1):
                cmds = [c for tick in r["commands"] for c in tick]
                items.append({
                    "image": f"/review/img?src=batch&name={r['image']}",
                    "name": r["image"],
                    "size": r["size"],
                    "gate": "战斗" if r["in_game"][-1] else "UI拦截",
                    "verdict": r["verdict"],
                    "pillars": r["pillars"][-1] if r["pillars"] else [],
                    "aframe": r["aframe"],
                    "steps": [{"tick": f"tick{ti+1}",
                               "intent": (r.get("intents", [None] * 10)[ti]
                                          if ti < len(r.get("intents", [])) else None),
                               "cmds": tick}
                              for ti, tick in enumerate(r["commands"]) if tick],
                    "intents": r.get("intents", []),
                    "no_action": len(cmds) == 0,
                })
        elif src == "replay" and name:
            safe = _Path(name).name
            fp = _ASSETS / "frames_replay" / safe / "manifest.json"
            if not fp.exists():
                return items
            d = json.loads(fp.read_text(encoding="utf-8"))
            for it in d.get("items", []):
                # 命令兼容两种写法：旧回放写字符串，tools/video_batch.py 写完整对象
                raw = it.get("commands") or []
                texts = [c.get("text", "") if isinstance(c, dict) else str(c) for c in raw]
                items.append({
                    "image": f"/review/img?src=replay&name={safe}/{it['image']}",
                    "name": f"{safe}/{it['image']}",
                    "gate": it.get("gate", ""),
                    "pillars": it.get("pillars", []),
                    "aframe": it.get("aframe"),
                    "intent": it.get("intent", ""),
                    "size": it.get("frame_size"),
                    "verdict": "FAIL" if it.get("violations") else None,
                    "steps": [{"tick": it["t"], "intent": it.get("intent", ""),
                               "cmds": texts}] if texts else [],
                    "no_action": not texts,
                })
        return items

    @app.get("/api/review/manifest")
    async def review_manifest(request: Request, src: str = "batch",
                              name: str | None = None) -> JSONResponse:
        _require_token_header(request)
        items = _review_items(src, name)
        n_cmds = sum(1 for it in items for s in it["steps"] for _c in s["cmds"])
        n_a = sum(1 for it in items for s in it["steps"]
                  for c in s["cmds"] if c.startswith("KEY_TAP a"))
        return JSONResponse({"src": src, "total": len(items),
                             "with_commands": sum(1 for it in items if it["steps"]),
                             "commands": n_cmds, "a_press": n_a, "items": items})

    @app.get("/review/img")
    async def review_img(request: Request, src: str = "batch", name: str = ""):
        _require_token_header(request)
        clean = name.replace("\\", "/")
        if src == "replay":
            # name 形如 "<视频目录>/<帧文件>.png"，逐段取 basename 防目录穿越
            parts = [Path(p).name for p in clean.split("/") if p]
            if len(parts) != 2:
                raise HTTPException(status_code=400, detail="bad name")
            fp = _ASSETS / "frames_replay" / parts[0] / parts[1]
        else:
            fp = _ASSETS / "batch" / Path(clean).name
        if not fp.exists():
            raise HTTPException(status_code=404, detail="图片不存在")
        from fastapi.responses import FileResponse

        media = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                 ".png": "image/png"}.get(fp.suffix.lower(), "application/octet-stream")
        return FileResponse(fp, media_type=media)

    @app.post("/api/task")
    async def start_task(request: Request) -> JSONResponse:
        """启动 UI 场景任务（交易行/装备/天赋/技能配方）。

        body: {"recipe": "trade_buy|equip_best|talent_alloc|skill_swap"}
        激活后配方引擎接管决策循环（FSM 暂停），完成/失败自动恢复。
        """
        _require_token_header(request)
        body = await request.json()
        recipe_name = str(body.get("recipe", "")).strip()
        from ..decision.recipe import ALL_RECIPES, RecipeRunner, required_templates
        steps = ALL_RECIPES.get(recipe_name)
        if steps is None:
            raise HTTPException(status_code=400, detail=f"未知配方: {recipe_name}")
        ut = cfg.ui_task
        gcfg = GridConfig(roi=ut.grid_roi, cell_min=ut.cell_min, cell_max=ut.cell_max)
        tdir = Path(ut.templates_dir) if ut.templates_dir else (
            ROOT_TEMPLATES / "ui" if (ROOT_TEMPLATES / "ui").exists() else None)
        runner = RecipeRunner(recipe_name, steps, gcfg, tdir,
                              step_timeout_ms=ut.step_timeout_ms,
                              executor=_HUB.executor if _HUB else None,
                              rows_roi=ut.row_roi)
        # 预检：缺模板就**不启动**。历史行为是静默 skip 每一步 → 任务"成功启动"
        # 却一条命令都不发（实测 trade_buy 5 步全 skip），属于最难排查的假成功。
        missing = runner.missing_templates()
        if missing:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "缺少 UI 模板，任务未启动（避免空转假成功）",
                    "recipe": recipe_name,
                    "missing": missing,
                    "templates_dir": str(tdir) if tdir else str(ROOT_TEMPLATES / "ui"),
                    "how_to": "从自己的截图裁剪：python tools/crop_template.py "
                              "--image shot.png --rect x,y,w,h --out templates/ui/<文件名>",
                },
            )
        _HUB.ui_task = runner
        log.info("UI 任务启动: %s", recipe_name)
        return JSONResponse({"ok": True, "task": recipe_name,
                             "steps": len(steps),
                             "templates": [str(runner.template_path(n))
                                           for n in required_templates(steps)]})

    @app.post("/api/task/stop")
    async def stop_task(request: Request) -> JSONResponse:
        """停手。页面上这个按钮的含义是"立刻别动了"，所以任务和引擎一起停。

        只清任务不停引擎的后果：点了停，人走开了，它还在自由刷 ——
        按钮叫「停」，那就必须是真的停。
        """
        _require_token_header(request)
        hub_ = _HUB
        t = hub_.ui_task if hub_ else None
        if hub_ is not None:
            hub_.ui_task = None
            if t is not None and getattr(t, "wants_scene", False) and hub_.fsm is not None:
                hub_.fsm.stop()
        return JSONResponse({"ok": True, "stopped": t.name if t else None,
                             "engine": "paused" if (t is not None and
                                                    getattr(t, "wants_scene", False)) else ""})

    @app.get("/api/task/status")
    async def task_status(request: Request) -> JSONResponse:
        _require_token_header(request)
        hub_ = _HUB
        t = hub_.ui_task if hub_ else None
        return JSONResponse({"active": t is not None,
                             "status": t.status() if t else None})

    # ---------------- 现场教学 ----------------
    #
    # 玩家说"刚才那个是宝箱"，页面这边要能：开课 → 在冻结的画面上指认 →
    # 确认 → 看规则列表 → 撤销。四个动作都走同一个 LessonDesk，和对话共用
    # 同一课 —— 否则在页面上点了箱子，对话里还说"还没指认"。

    def _desk():  # noqa: ANN202
        hub_ = _HUB
        desk_ = hub_.lesson_desk() if hub_ is not None else None
        if desk_ is None:
            raise HTTPException(status_code=409, detail="没有绑定游戏 profile，无法教学")
        return desk_

    @app.get("/api/lesson")
    async def lesson_state(request: Request) -> JSONResponse:
        _require_token_header(request)
        return JSONResponse(_desk().snapshot())

    @app.post("/api/lesson/start")
    async def lesson_start(request: Request) -> JSONResponse:
        _require_token_header(request)
        body = await request.json()
        text = str(body.get("text") or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="要说一句在教什么")
        hub_ = _HUB
        frames = hub_.keyframes() if hub_ is not None else []
        spoken = body.get("spoken_at")
        out = _desk().start(text, spoken_at=float(spoken) if spoken else None,
                            frames=frames)
        return JSONResponse(out)

    @app.post("/api/lesson/point")
    async def lesson_point(request: Request) -> JSONResponse:
        _require_token_header(request)
        body = await request.json()
        rect = body.get("rect")
        if not rect or len(rect) != 4:
            raise HTTPException(status_code=400, detail="rect 需要 [x, y, w, h]")
        return JSONResponse(_desk().point([int(v) for v in rect],
                                          frame_path=str(body.get("frame") or "")))

    @app.post("/api/lesson/confirm")
    async def lesson_confirm(request: Request) -> JSONResponse:
        _require_token_header(request)
        return JSONResponse(_desk().confirm())

    @app.post("/api/lesson/cancel")
    async def lesson_cancel(request: Request) -> JSONResponse:
        _require_token_header(request)
        _desk().cancel()
        return JSONResponse({"ok": True})

    @app.get("/api/lesson/rules")
    async def lesson_rules(request: Request) -> JSONResponse:
        _require_token_header(request)
        return JSONResponse({"rules": _desk().rules()})

    @app.post("/api/lesson/undo")
    async def lesson_undo(request: Request) -> JSONResponse:
        _require_token_header(request)
        body = await request.json()
        rid = str(body.get("id") or "").strip()
        if not rid:
            raise HTTPException(status_code=400, detail="要撤销哪一条？给个 id")
        return JSONResponse(_desk().undo(rid))

    @app.exception_handler(Exception)
    async def on_error(request: Request, exc: Exception) -> JSONResponse:
        log.exception("请求异常 %s %s", request.method, request.url.path)
        return JSONResponse({"error": str(exc)}, status_code=500)

    return app


def get_hub() -> Hub:
    if _HUB is None:
        raise RuntimeError("Hub 未初始化")
    return _HUB
