"""
MiniNovel Agent — FastAPI Web Server

Provides REST API + WebSocket for the Vue 3 frontend.

Usage:
    python -m src.api_server [--port 8000]
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ── path setup ──
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.novel import Novel, NovelGenre, NovelStatus
from src.models.chapter import Chapter
from src.services.api_client import ClaudeClient
from src.services.file_service import FileService
from src.agent.novel_agent import NovelAgent
from src.main import load_config, load_env, _normalize_genre, LENGTH_PRESETS

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="MiniNovel Agent API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory state
# ---------------------------------------------------------------------------

# Active generation tasks: novel_dir_name -> {agent, status, progress, logs}
active_tasks: dict[str, dict[str, Any]] = {}
# WebSocket connections: novel_dir_name -> [WebSocket]
ws_connections: dict[str, list[WebSocket]] = {}
# Event loop reference for broadcasting from background threads
_main_loop: asyncio.AbstractEventLoop | None = None

# Settings file path
_SETTINGS_FILE = _PROJECT_ROOT / "config" / "user_settings.json"


@app.on_event("startup")
async def _capture_loop():
    global _main_loop
    _main_loop = asyncio.get_event_loop()

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class CreateNovelRequest(BaseModel):
    prompt: str
    title: str
    genre: str | None = "fantasy"
    length: str | None = "medium"
    style: str | None = None
    budget_usd: float | None = 5.0


class NovelSummary(BaseModel):
    dir_name: str
    title: str
    genre: str
    status: str
    current_chapter: int
    target_chapters: int
    word_count: int
    progress: int = 0
    created_at: str | None = None


class ChapterInfo(BaseModel):
    chapter_number: int
    title: str
    word_count: int
    status: str


class SettingsRequest(BaseModel):
    api_key: str
    base_url: str | None = ""
    model: str | None = "claude-sonnet-4-20250514"
    summary_model: str | None = "claude-haiku-4-20250514"


# ---------------------------------------------------------------------------
# Settings helpers
# ---------------------------------------------------------------------------

_DEFAULT_SETTINGS = {
    "api_key": "",
    "base_url": "",
    "model": "claude-sonnet-4-20250514",
    "summary_model": "claude-haiku-4-20250514",
}


def _load_settings() -> dict:
    """Load user settings from config/user_settings.json."""
    if _SETTINGS_FILE.exists():
        try:
            data = json.loads(_SETTINGS_FILE.read_text(encoding="utf-8"))
            return {**_DEFAULT_SETTINGS, **data}
        except Exception:
            pass
    return _DEFAULT_SETTINGS.copy()


def _save_settings(settings: dict) -> None:
    """Save user settings to config/user_settings.json."""
    _SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    _SETTINGS_FILE.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _get_effective_api_key() -> str | None:
    """Get API key: user_settings.json > .env fallback."""
    settings = _load_settings()
    if settings.get("api_key"):
        return settings["api_key"]
    env_config = load_env()
    return env_config.get("api_key")


def _get_effective_settings() -> dict:
    """Get merged settings: user_settings.json > .env > defaults."""
    settings = _load_settings()
    env_config = load_env()
    return {
        "api_key": settings.get("api_key") or env_config.get("api_key", ""),
        "base_url": settings.get("base_url") or env_config.get("base_url", ""),
        "model": settings.get("model") or env_config.get("model") or "claude-sonnet-4-20250514",
        "summary_model": settings.get("summary_model") or env_config.get("summary_model") or "claude-haiku-4-20250514",
    }


# ---------------------------------------------------------------------------
# ProgressAgent — wraps NovelAgent with WebSocket progress reporting
# ---------------------------------------------------------------------------

PHASE_MAP = {
    "requirements": {"index": 0, "label": "需求分析", "progress": 5},
    "world": {"index": 1, "label": "世界观构建", "progress": 25},
    "characters": {"index": 2, "label": "角色设计", "progress": 45},
    "outline": {"index": 3, "label": "情节大纲", "progress": 60},
    "chapters_start": {"index": 4, "label": "章节写作", "progress": 65},
    "chapter_written": {"index": 5, "label": "章节完成", "progress": 70},
    "export": {"index": 6, "label": "导出小说", "progress": 95},
    "completed": {"index": 7, "label": "生成完成", "progress": 100},
    "error": {"index": -1, "label": "生成失败", "progress": -1},
}


def _broadcast(novel_dir: str, event: dict):
    """Send event to all WebSocket connections for a novel."""
    if _main_loop is None:
        return
    conns = ws_connections.get(novel_dir, [])
    dead = []
    for ws in list(conns):
        try:
            asyncio.run_coroutine_threadsafe(ws.send_json(event), _main_loop)
        except Exception:
            dead.append(ws)
    for ws in dead:
        if ws in conns:
            conns.remove(ws)


def _run_agent_task(
    novel_dir: str,
    prompt: str,
    title: str | None,
    genre: str,
    length: str,
    style: str | None,
    budget_usd: float,
    cfg: dict,
    api_key: str,
    base_url: str | None,
    model: str,
    summary_model: str,
):
    """Run NovelAgent in a background thread, broadcasting progress."""
    try:
        def send(phase: str, message: str = ""):
            info = PHASE_MAP.get(phase, {"progress": 0, "label": phase})
            event = {
                "phase": phase,
                "label": info["label"],
                "progress": info["progress"],
                "message": message,
            }
            task_info = active_tasks.get(novel_dir, {})
            task_info["status"] = phase
            task_info["progress"] = info["progress"]
            task_info.setdefault("logs", []).append(event)
            active_tasks[novel_dir] = task_info
            _broadcast(novel_dir, event)

        send("requirements", "正在分析需求...")

        # Build novel + client + services (same as main.py)
        preset = LENGTH_PRESETS.get(length, LENGTH_PRESETS["medium"])
        novel = Novel(
            title=title or "Untitled",
            genre=NovelGenre(_normalize_genre(genre)),
            target_chapters=preset["target_chapters"],
            target_word_count=preset["target_word_count"],
            budget_usd=budget_usd,
        )
        output_dir = cfg.get("output", {}).get("output_dir", "output")
        client = ClaudeClient(
            api_key=api_key,
            base_url=base_url,
            default_model=model,
            summary_model=summary_model,
            max_retries=cfg["api"].get("max_retries", 3),
            timeout_seconds=cfg["api"].get("timeout_seconds", 120),
            default_max_tokens=cfg["api"].get("max_tokens", 4096),
            default_temperature=cfg["api"].get("temperature", 0.7),
            input_price_per_mtok=float(cfg["api"].get("input_price_per_mtok", 3.0)),
            output_price_per_mtok=float(cfg["api"].get("output_price_per_mtok", 15.0)),
        )
        fs = FileService(output_root=output_dir)
        agent_config = {
            "quality": {
                "min_accept_score": cfg.get("quality", {}).get("min_score", 7),
                "max_rewrite_attempts": cfg.get("quality", {}).get("max_rewrites", 3),
            },
            "checkpoints": {"enabled": True, "dir": output_dir + "/.checkpoints"},
        }
        agent = NovelAgent(novel=novel, client=client, file_service=fs, config=agent_config)

        # Preserve user's explicit length choice — don't let AI override it
        user_target_chapters = novel.target_chapters
        user_target_words = novel.target_word_count
        original_apply_req = agent._apply_requirements_to_novel

        def patched_apply_requirements():
            original_apply_req()
            agent.novel.target_chapters = user_target_chapters
            agent.novel.target_word_count = user_target_words

        agent._apply_requirements_to_novel = patched_apply_requirements

        # Monkey-patch the agent's run phases to emit progress
        # We intercept at the _save_checkpoint calls which happen after each phase
        original_save_checkpoint = agent._save_checkpoint

        def patched_save_checkpoint(name: str):
            original_save_checkpoint(name)
            if name.startswith("01"):
                send("world", "需求分析完成，开始构建世界观...")
            elif name.startswith("02"):
                send("characters", "世界观构建完成，开始设计角色...")
            elif name.startswith("03"):
                send("outline", "角色设计完成，开始规划大纲...")
            elif name.startswith("04"):
                send("chapters_start", "大纲规划完成，开始写作章节...")

        agent._save_checkpoint = patched_save_checkpoint

        # Also intercept chapter saves to report per-chapter progress
        original_save_chapter = fs.save_chapter

        def patched_save_chapter(novel: Novel, chapter: Chapter):
            result = original_save_chapter(novel, chapter)
            total = novel.target_chapters
            current = chapter.chapter_number
            # Writing phase spans 65%~95%, each chapter is an equal share
            pct = 65 + int(30 * current // max(total, 1))
            pct = min(pct, 95)
            event = {
                "phase": "chapter_written",
                "label": f"第 {current}/{total} 章完成",
                "progress": pct,
                "message": f"《{chapter.title}》({chapter.word_count}字)",
            }
            task_info = active_tasks.get(novel_dir, {})
            task_info["status"] = "chapter_written"
            task_info["progress"] = pct
            task_info.setdefault("logs", []).append(event)
            active_tasks[novel_dir] = task_info
            _broadcast(novel_dir, event)
            return result

        fs.save_chapter = patched_save_chapter

        # Run the full pipeline
        result = agent.run(prompt)

        # Save metadata so the novel appears in the list
        fs.save_metadata(result)

        send("completed", f"小说生成完成！共 {len(agent.chapters)} 章")

        active_tasks[novel_dir]["done"] = True
        active_tasks[novel_dir]["result"] = {
            "title": result.title,
            "chapters": len(agent.chapters),
            "cost": agent.total_cost_usd,
        }

    except Exception as e:
        send("error", f"生成失败: {str(e)}")
        active_tasks[novel_dir]["done"] = True
        active_tasks[novel_dir]["error"] = str(e)


# ---------------------------------------------------------------------------
# REST API — Settings
# ---------------------------------------------------------------------------


@app.get("/api/settings")
def get_settings():
    """Get current settings (API key is masked)."""
    settings = _load_settings()
    return {
        "api_key_masked": bool(settings.get("api_key")),
        "api_key_display": "****" + settings["api_key"][-4:] if settings.get("api_key") else "",
        "base_url": settings.get("base_url", ""),
        "model": settings.get("model", "claude-sonnet-4-20250514"),
        "summary_model": settings.get("summary_model", "claude-haiku-4-20250514"),
    }


@app.post("/api/settings")
def save_settings(req: SettingsRequest):
    """Save user settings."""
    if not req.api_key.strip():
        raise HTTPException(400, "API Key 不能为空")
    settings = {
        "api_key": req.api_key.strip(),
        "base_url": (req.base_url or "").strip(),
        "model": req.model or "claude-sonnet-4-20250514",
        "summary_model": req.summary_model or "claude-haiku-4-20250514",
    }
    _save_settings(settings)
    return {"ok": True, "message": "设置已保存"}


@app.get("/api/settings/check")
def check_settings():
    """Check if API key is configured."""
    key = _get_effective_api_key()
    return {"configured": bool(key)}


# ---------------------------------------------------------------------------
# REST API — Novels
# ---------------------------------------------------------------------------


@app.get("/api/novels")
def list_novels():
    """List all novels from the output directory."""
    cfg = load_config()
    output_dir = Path(cfg.get("output", {}).get("output_dir", "output"))
    novels = []

    if not output_dir.exists():
        return {"novels": []}

    for d in sorted(output_dir.iterdir()):
        if not d.is_dir() or d.name.startswith(".") or d.name == ".checkpoints":
            continue

        chapters_dir = d / "chapters"
        ch_files = sorted(chapters_dir.glob("ch_*.md")) if chapters_dir.exists() else []
        ch_count = len(ch_files)

        # Count total words from chapter files
        total_words = 0
        for ch_file in ch_files:
            text = ch_file.read_text(encoding="utf-8")
            total_words += len(text.replace(" ", "").replace("\n", ""))

        # Read metadata if available, otherwise use defaults
        meta_path = d / "metadata.json"
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        has_content = ch_count > 0 or (d / f"{d.name}_full.md").exists()
        if not has_content and not meta:
            continue

        # Determine status: completed if all chapters written or full export exists
        target = meta.get("target_chapters", ch_count)
        full_export = (d / f"{d.name}_full.md").exists()
        if full_export or (ch_count >= target and ch_count > 0):
            disk_status = "completed"
        elif ch_count > 0:
            disk_status = "generating"
        else:
            disk_status = "unknown"

        novels.append(NovelSummary(
            dir_name=d.name,
            title=meta.get("title", d.name),
            genre=meta.get("genre", "other"),
            status=meta.get("status", disk_status),
            current_chapter=ch_count,
            target_chapters=meta.get("target_chapters", ch_count),
            word_count=total_words,
            progress=100 if disk_status == "completed" else min(99, 65 + int(30 * ch_count // max(target, 1))),
            created_at=meta.get("created_at"),
        ))

    # Also include active tasks not yet on disk
    existing_dirs = {n.dir_name for n in novels}
    for dir_name, task in active_tasks.items():
        if dir_name not in existing_dirs:
            # Also check disk for chapters written so far
            task_chapters_dir = output_dir / dir_name / "chapters"
            task_ch_count = len(list(task_chapters_dir.glob("ch_*.md"))) if task_chapters_dir.exists() else 0
            novels.append(NovelSummary(
                dir_name=dir_name,
                title=task.get("title", dir_name),
                genre=task.get("genre", "other"),
                status=task.get("status", "running"),
                current_chapter=task_ch_count,
                target_chapters=task.get("target_chapters", 0),
                word_count=0,
                progress=task.get("progress", 0),
            ))

    return {"novels": [n.model_dump() for n in novels]}


@app.post("/api/novels")
def create_novel(req: CreateNovelRequest):
    """Start generating a new novel."""
    cfg = load_config()
    settings = _get_effective_settings()
    api_key = settings["api_key"]
    if not api_key:
        raise HTTPException(500, "API Key 未配置，请先在设置中填写")

    preset = LENGTH_PRESETS.get(req.length or "medium", LENGTH_PRESETS["medium"])
    genre = _normalize_genre(req.genre or "fantasy")
    title = req.title or "Untitled"
    # Generate a dir name
    import re
    slug = re.sub(r"[^a-z0-9_]", "_", title.lower().replace(" ", "_"))
    novel_dir = slug

    # Check if already running
    if novel_dir in active_tasks and not active_tasks[novel_dir].get("done"):
        raise HTTPException(400, f"Novel '{title}' is already being generated")

    # Start background task
    active_tasks[novel_dir] = {
        "status": "starting",
        "progress": 0,
        "logs": [],
        "title": title,
        "genre": genre,
        "target_chapters": preset["target_chapters"],
        "done": False,
    }

    model = settings["model"]
    summary_model = settings["summary_model"]
    base_url = settings["base_url"] or None

    thread = threading.Thread(
        target=_run_agent_task,
        args=(novel_dir, req.prompt, req.title, genre, req.length or "medium",
              req.style, req.budget_usd or 5.0, cfg, api_key, base_url, model, summary_model),
        daemon=True,
    )
    thread.start()

    return {"id": novel_dir, "title": title, "status": "started"}


@app.get("/api/novels/{novel_dir}")
def get_novel(novel_dir: str):
    """Get novel details and progress."""
    cfg = load_config()
    output_dir = Path(cfg.get("output", {}).get("output_dir", "output"))
    novel_path = output_dir / novel_dir

    # Check active tasks first
    if novel_dir in active_tasks:
        task = active_tasks[novel_dir]
        # Also compute progress from disk chapters (more reliable)
        chapters_dir = novel_path / "chapters"
        ch_count = len(list(chapters_dir.glob("ch_*.md"))) if chapters_dir.exists() else 0
        target = task.get("target_chapters", 0) or 0
        disk_progress = min(99, 65 + int(30 * ch_count // max(target, 1))) if ch_count > 0 else task.get("progress", 0)
        is_done = task.get("done", False)
        return {
            "dir_name": novel_dir,
            "title": task.get("title", novel_dir),
            "status": "completed" if is_done else task.get("status", "unknown"),
            "progress": 100 if is_done else min(99, max(task.get("progress", 0), disk_progress)),
            "done": is_done,
            "logs": task.get("logs", [])[-20:],
            "error": task.get("error"),
        }

    # Check disk (server may have restarted, active_tasks cleared)
    if not novel_path.exists():
        raise HTTPException(404, "Novel not found")

    meta_path = novel_path / "metadata.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    # Title from metadata, or full novel file, or dir name
    title = meta.get("title", "")
    if not title:
        full_novel = novel_path / f"{novel_dir}_full.md"
        if full_novel.exists():
            first_line = full_novel.read_text(encoding="utf-8").split("\n", 1)[0]
            title = first_line.lstrip("# ").strip()
    if not title:
        title = novel_dir

    chapters_dir = novel_path / "chapters"
    chapters = []
    if chapters_dir.exists():
        for f in sorted(chapters_dir.glob("ch_*.md")):
            text = f.read_text(encoding="utf-8")
            lines = text.split("\n")
            ch_title = lines[0].lstrip("# ").strip() if lines else f.stem
            wc = len(text.replace(" ", "").replace("\n", ""))
            chapters.append({"file": f.stem, "title": ch_title, "word_count": wc})

    return {
        "dir_name": novel_dir,
        "title": title,
        "genre": meta.get("genre", "other"),
        "status": meta.get("status", "completed"),
        "progress": 100,
        "done": True,
        "chapters": chapters,
        "created_at": meta.get("created_at"),
    }


@app.get("/api/novels/{novel_dir}/chapters")
def list_chapters(novel_dir: str):
    """List all chapters of a novel."""
    cfg = load_config()
    output_dir = Path(cfg.get("output", {}).get("output_dir", "output"))
    chapters_dir = output_dir / novel_dir / "chapters"

    if not chapters_dir.exists():
        return {"chapters": []}

    chapters = []
    for f in sorted(chapters_dir.glob("ch_*.md")):
        text = f.read_text(encoding="utf-8")
        lines = text.split("\n")
        title = lines[0].lstrip("# ").strip() if lines else f.stem
        wc = len(text.replace(" ", "").replace("\n", ""))
        chapters.append(ChapterInfo(
            chapter_number=int(f.stem.split("_")[1]),
            title=title,
            word_count=wc,
            status="completed",
        ).model_dump())

    return {"chapters": chapters}


@app.get("/api/novels/{novel_dir}/chapters/{chapter_num}")
def get_chapter(novel_dir: str, chapter_num: int):
    """Get a single chapter's content."""
    cfg = load_config()
    output_dir = Path(cfg.get("output", {}).get("output_dir", "output"))
    ch_path = output_dir / novel_dir / "chapters" / f"ch_{chapter_num:03d}.md"

    if not ch_path.exists():
        raise HTTPException(404, f"Chapter {chapter_num} not found")

    content = ch_path.read_text(encoding="utf-8")
    lines = content.split("\n")
    title = lines[0].lstrip("# ").strip() if lines else f"Chapter {chapter_num}"

    return {
        "chapter_number": chapter_num,
        "title": title,
        "content": content,
    }


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------


@app.websocket("/ws/novels/{novel_dir}")
async def ws_progress(websocket: WebSocket, novel_dir: str):
    """WebSocket endpoint for real-time progress updates."""
    await websocket.accept()

    # Register
    ws_connections.setdefault(novel_dir, []).append(websocket)

    try:
        # Send current state
        if novel_dir in active_tasks:
            task = active_tasks[novel_dir]
            await websocket.send_json({
                "phase": task.get("status", "unknown"),
                "label": task.get("status", "unknown"),
                "progress": task.get("progress", 0),
                "message": "已连接，正在生成中...",
                "done": task.get("done", False),
                "logs": task.get("logs", [])[-20:],
            })
        else:
            await websocket.send_json({
                "phase": "idle",
                "label": "空闲",
                "progress": 100,
                "message": "小说已完成或尚未开始",
            })

        while True:
            # Keep connection alive, client can send ping
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception as e:
        import traceback
        traceback.print_exc()
    finally:
        if novel_dir in ws_connections:
            conns = ws_connections[novel_dir]
            if websocket in conns:
                conns.remove(websocket)
            if not conns:
                del ws_connections[novel_dir]


# ---------------------------------------------------------------------------
# Frontend static files
# ---------------------------------------------------------------------------

_FRONTEND_DIR = _PROJECT_ROOT / "frontend" / "dist"


@app.get("/")
async def serve_index():
    """Serve the frontend index.html."""
    index = _FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "MiniNovel Agent API is running. Frontend not built yet."}


# Catch-all for SPA routing
@app.api_route("/{path:path}", methods=["GET"])
async def serve_spa(path: str):
    """Serve frontend static files, falling back to index.html for SPA routing."""
    # API routes should not be caught here
    if path.startswith("api/") or path.startswith("ws/"):
        raise HTTPException(404)

    file_path = _FRONTEND_DIR / path
    if file_path.exists() and file_path.is_file():
        return FileResponse(str(file_path))

    # SPA fallback
    index = _FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    raise HTTPException(404)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MiniNovel Agent Web Server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload (dev mode)")
    args = parser.parse_args()

    import uvicorn
    uvicorn.run(
        "src.api_server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
