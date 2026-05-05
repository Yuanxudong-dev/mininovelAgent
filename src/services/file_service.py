"""
File I/O service for MiniNovel Agent.

Handles:
    - Loading configuration (YAML + .env)
    - Novel output directory management
    - Chapter save / load (Markdown)
    - Metadata / context persistence (JSON) for checkpoint / resume
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml
from dotenv import load_dotenv
from loguru import logger

from src.models.chapter import Chapter
from src.models.novel import Novel

# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config(config_path: str | Path = "config/config.yaml") -> dict[str, Any]:
    """Load YAML configuration file.

    Returns:
        dict with config values (model, writing, output, logging, prompts).
    """
    path = Path(config_path)
    if not path.exists():
        logger.warning(f"Config file not found: {path}, using defaults")
        return _default_config()

    with open(path, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    logger.info(f"Loaded config from {path}")
    return cfg


def _default_config() -> dict[str, Any]:
    """Return sensible default config."""
    return {
        "model": {
            "writing": "claude-sonnet-4-20250514",
            "summary": "claude-haiku-4-20250514",
            "temperature": 0.8,
            "summary_temperature": 0.3,
            "max_tokens": 8192,
            "summary_max_tokens": 1024,
            "timeout": 120,
            "retries": 3,
            "retry_delay": 2.0,
        },
        "writing": {
            "min_chapter_words": 2000,
            "max_chapter_words": 5000,
            "max_rewrites": 3,
            "quality_threshold": 7.0,
        },
        "output": {
            "dir": "./output",
            "format": "markdown",
            "save_intermediate": True,
        },
    }


def load_env(env_path: str | Path = ".env") -> str:
    """Load .env file and return the API key.

    Raises:
        ValueError: If ANTHROPIC_API_KEY is not set.
    """
    path = Path(env_path)
    if path.exists():
        load_dotenv(path)
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY not found. "
            "Set it in .env file or as environment variable."
        )
    base_url = os.getenv("ANTHROPIC_BASE_URL", "")
    if base_url:
        logger.info(f"Using custom API base URL: {base_url}")
    logger.info("API key loaded successfully")
    return api_key


# ---------------------------------------------------------------------------
# Directory management
# ---------------------------------------------------------------------------


class FileService:
    """Service for all file I/O operations related to a novel project."""

    def __init__(self, output_root: str | Path = "./output") -> None:
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Novel directory
    # ------------------------------------------------------------------

    def init_novel_directory(self, novel: Novel) -> Path:
        """Create the directory structure for a novel.

        Structure::

            output/<novel_dir>/
                metadata.json
                chapters/
                    ch_001.md
                    ch_002.md
                    ...
                context/
                    checkpoint.json
                world.json
                characters.json
        """
        novel_dir = self.output_root / novel.novel_dir_name
        novel_dir.mkdir(parents=True, exist_ok=True)

        # Subdirectories
        (novel_dir / "chapters").mkdir(exist_ok=True)
        (novel_dir / "context").mkdir(exist_ok=True)

        logger.info(f"Initialized novel directory: {novel_dir}")
        return novel_dir

    def novel_dir(self, novel: Novel) -> Path:
        """Get the novel output directory (creates if needed)."""
        d = self.output_root / novel.novel_dir_name
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ------------------------------------------------------------------
    # Novel metadata
    # ------------------------------------------------------------------

    def save_metadata(self, novel: Novel) -> Path:
        """Save novel metadata as JSON."""
        novel.touch()
        out_path = self.novel_dir(novel) / "metadata.json"
        data = novel.model_dump(mode="json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.debug(f"Saved metadata to {out_path}")
        return out_path

    def load_metadata(self, novel: Novel) -> Novel:
        """Load novel metadata from JSON and merge into existing object."""
        in_path = self.novel_dir(novel) / "metadata.json"
        if not in_path.exists():
            logger.warning(f"Metadata file not found: {in_path}")
            return novel
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        loaded = Novel.model_validate(data)
        logger.info(f"Loaded metadata from {in_path} (status={loaded.status})")
        return loaded

    # ------------------------------------------------------------------
    # Chapter files
    # ------------------------------------------------------------------

    def chapter_filename(self, chapter_number: int) -> str:
        """Generate chapter filename: ch_003.md."""
        return f"ch_{chapter_number:03d}.md"

    def save_chapter(self, novel: Novel, chapter: Chapter) -> Path:
        """Save a chapter as a Markdown file.

        Format::

            # Chapter {N}: {title}

            {content}

            ---
            *Chapter {N} | {word_count} words | {status}*
        """
        ch_dir = self.novel_dir(novel) / "chapters"
        ch_dir.mkdir(parents=True, exist_ok=True)
        out_path = ch_dir / self.chapter_filename(chapter.chapter_number)

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"# Chapter {chapter.chapter_number}")
            if chapter.title:
                f.write(f": {chapter.title}")
            f.write("\n\n")
            f.write(chapter.content)
            f.write("\n\n---\n")
            f.write(
                f"*Chapter {chapter.chapter_number} | "
                f"{chapter.word_count} words | "
                f"{chapter.status.value}*"
            )
            f.write("\n")

        logger.info(
            f"Saved chapter {chapter.chapter_number} "
            f"({chapter.word_count} words) → {out_path.name}"
        )
        return out_path

    def load_chapter(self, novel: Novel, chapter_number: int) -> Chapter | None:
        """Load a chapter from its Markdown file (content only, limited metadata)."""
        ch_dir = self.novel_dir(novel) / "chapters"
        in_path = ch_dir / self.chapter_filename(chapter_number)

        if not in_path.exists():
            logger.warning(f"Chapter file not found: {in_path}")
            return None

        with open(in_path, "r", encoding="utf-8") as f:
            text = f.read()

        # Basic parsing: extract title and content
        content = text
        title = ""
        lines = text.split("\n")
        if lines and lines[0].startswith("# "):
            title = lines[0].lstrip("# ").strip()
            content = "\n".join(lines[1:])

        # Remove the footer marker if present
        if "\n---\n" in content:
            content = content.split("\n---\n")[0]

        word_count = len(content.split()) if content.strip() else 0

        chapter = Chapter(
            chapter_number=chapter_number,
            title=title,
            content=content.strip(),
            word_count=word_count,
        )
        logger.debug(f"Loaded chapter {chapter_number} from {in_path.name}")
        return chapter

    # ------------------------------------------------------------------
    # World & Characters
    # ------------------------------------------------------------------

    def save_world(self, novel: Novel, world_data: dict[str, Any]) -> Path:
        """Save world-building data as JSON."""
        out_path = self.novel_dir(novel) / "world.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(world_data, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved world data to {out_path}")
        return out_path

    def load_world(self, novel: Novel) -> dict[str, Any] | None:
        """Load world-building data."""
        in_path = self.novel_dir(novel) / "world.json"
        if not in_path.exists():
            return None
        with open(in_path, "r", encoding="utf-8") as f:
            return json.load(f)  # type: ignore[no-any-return]

    def save_characters(self, novel: Novel, characters: list[dict[str, Any]]) -> Path:
        """Save character list as JSON."""
        out_path = self.novel_dir(novel) / "characters.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(characters, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved {len(characters)} characters to {out_path}")
        return out_path

    def load_characters(self, novel: Novel) -> list[dict[str, Any]] | None:
        """Load character list."""
        in_path = self.novel_dir(novel) / "characters.json"
        if not in_path.exists():
            return None
        with open(in_path, "r", encoding="utf-8") as f:
            return json.load(f)  # type: ignore[no-any-return]

    # ------------------------------------------------------------------
    # Context / checkpoint (for resume)
    # ------------------------------------------------------------------

    def save_checkpoint(self, novel: Novel, context: dict[str, Any]) -> Path:
        """Save a generation checkpoint for resume capability.

        Args:
            novel: Current novel object.
            context: Arbitrary context dict (agent state, memories, etc.).
        """
        ctx_dir = self.novel_dir(novel) / "context"
        ctx_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat()
        payload = {
            "timestamp": ts,
            "novel_status": novel.status.value,
            "current_chapter": novel.current_chapter,
            "context": context,
        }
        out_path = ctx_dir / "checkpoint.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved checkpoint (ch {novel.current_chapter}) → {out_path}")
        return out_path

    def load_checkpoint(self, novel: Novel) -> dict[str, Any] | None:
        """Load the latest checkpoint.

        Returns:
            Checkpoint dict or None if no checkpoint exists.
        """
        ctx_dir = self.novel_dir(novel) / "context"
        in_path = ctx_dir / "checkpoint.json"
        if not in_path.exists():
            logger.info("No checkpoint found")
            return None
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(
            f"Loaded checkpoint: ch {data.get('current_chapter', 0)}, "
            f"status={data.get('novel_status', 'unknown')}"
        )
        return data  # type: ignore[no-any-return]

    # ------------------------------------------------------------------
    # Bulk export
    # ------------------------------------------------------------------

    def export_full_novel(self, novel: Novel) -> Path:
        """Export all chapters into a single Markdown file."""
        out_path = self.novel_dir(novel) / f"{novel.novel_dir_name}_full.md"
        with open(out_path, "w", encoding="utf-8") as out:
            out.write(f"# {novel.title}\n\n")
            out.write(f"*Author: {novel.author}*\n\n")
            if novel.synopsis:
                out.write(f"> {novel.synopsis}\n\n")
            out.write("---\n\n")

            ch_dir = self.novel_dir(novel) / "chapters"
            for i in range(1, novel.current_chapter + 1):
                ch_path = ch_dir / self.chapter_filename(i)
                if ch_path.exists():
                    with open(ch_path, "r", encoding="utf-8") as cf:
                        out.write(cf.read())
                        out.write("\n\n")

        logger.info(f"Exported full novel → {out_path}")
        return out_path
