"""
MiniNovel Agent — CLI Entry Point

Usage::

    # Command-line mode (one-shot):
    python -m src.main -p "A cyberpunk heist story set in Neo Tokyo"

    # Interactive mode:
    python -m src.main -i

    # With explicit options:
    python -m src.main -p "Story..." --title "Neon Rain" --genre cyberpunk --length short
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import yaml

# Ensure project root is on sys.path (support both `python main.py` and `python -m src.main`)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv

from src.models.novel import Novel
from src.services.api_client import ClaudeClient
from src.services.file_service import FileService
from src.agent.novel_agent import NovelAgent
from src.utils.logger import logger


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LENGTH_PRESETS = {
    "short": {"target_chapters": 5, "target_word_count": 5000},
    "medium": {"target_chapters": 10, "target_word_count": 15000},
    "long": {"target_chapters": 20, "target_word_count": 30000},
}

# Map user-friendly genre names to the Novel model enum values
GENRE_ALIASES = {
    "sci-fi": "sci_fi",
    "scifi": "sci_fi",
    "science fiction": "sci_fi",
    "science_fiction": "sci_fi",
    "slice of life": "slice_of_life",
    "slice-of-life": "slice_of_life",
    "slice_of_life": "slice_of_life",
    "historical fiction": "historical",
    "historical-fiction": "historical",
    "contemporary fiction": "contemporary",
    "contemporary-fiction": "contemporary",
}


def _normalize_genre(raw: str) -> str:
    """Normalize user-supplied genre string to the Novel model enum."""
    lower = raw.strip().lower()
    # Direct alias match
    if lower in GENRE_ALIASES:
        return GENRE_ALIASES[lower]
    # Check if already a valid enum value (snake_case)
    valid = {
        "fantasy", "sci_fi", "romance", "mystery", "horror",
        "historical", "contemporary", "xianxia", "wuxia",
        "adventure", "slice_of_life", "other",
    }
    if lower in valid:
        return lower
    # Fallback: replace hyphens/spaces with underscores
    cleaned = lower.replace("-", "_").replace(" ", "_")
    if cleaned in valid:
        return cleaned
    # Last resort: 'other'
    return "other"

BANNER = r"""
╔══════════════════════════════════════╗
║         MiniNovel Agent             ║
║    Automated Novel Writing System   ║
╚══════════════════════════════════════╝
"""


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str | None = None) -> dict:
    """Load YAML config, falling back to defaults.

    Handles both UTF-8 and GBK encoded YAML files.
    """
    default_config = {
        "api": {
            "model": "claude-sonnet-4-20250514",
            "summary_model": "claude-haiku-4-20250514",
            "max_tokens": 4096,
            "temperature": 0.8,
            "summary_temperature": 0.3,
            "timeout_seconds": 120,
            "max_retries": 3,
            "retry_delay_seconds": 2,
            "input_price_per_mtok": 3.0,
            "output_price_per_mtok": 15.0,
        },
        "novel": {
            "default_genre": "fantasy",
            "default_target_chapters": 10,
            "default_target_word_count": 15000,
        },
        "quality": {
            "min_score": 7,
            "max_rewrites": 3,
        },
        "output": {
            "output_dir": "output",
            "save_checkpoints": True,
        },
        "budget": {
            "max_cost_usd": 5.0,
            "warn_cost_usd": 3.0,
        },
    }

    if config_path is None:
        config_path = str(_PROJECT_ROOT / "config" / "config.yaml")

    path = Path(config_path)
    if not path.exists():
        logger.warning(f"Config file not found: {config_path} — using defaults")
        return default_config

    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # Fall back to GBK (common on Chinese Windows)
        content = path.read_text(encoding="gbk")

    file_config = yaml.safe_load(content) or {}

    # Shallow merge: file values override defaults, section by section
    merged = default_config.copy()
    for section_key in merged:
        if section_key in file_config and isinstance(file_config[section_key], dict):
            merged[section_key] = {**merged[section_key], **file_config[section_key]}
    # Also bring in any extra top-level keys from file
    for key in file_config:
        if key not in merged:
            merged[key] = file_config[key]

    return merged


def load_env(env_path: str | None = None) -> dict:
    """Load configuration from .env file and environment variables.

    Returns dict with keys: api_key, base_url, model, summary_model, provider.
    """
    if env_path is None:
        env_path = str(_PROJECT_ROOT / ".env")

    path = Path(env_path)

    # Try loading from .env file (handle both UTF-8 and GBK)
    if path.exists():
        try:
            load_dotenv(path, encoding="utf-8", override=True)
        except (UnicodeDecodeError, TypeError):
            try:
                load_dotenv(path, encoding="gbk", override=True)
            except Exception:
                pass

    return {
        "api_key": os.getenv("ANTHROPIC_API_KEY"),
        "base_url": os.getenv("ANTHROPIC_BASE_URL"),
        "model": os.getenv("MODEL_ID"),
        "summary_model": os.getenv("SUMMARY_MODEL_ID"),
        "provider": os.getenv("MODEL_PROVIDER"),
    }


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mininovel-agent",
        description="Automated Novel Writing with Claude AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.main -p "A cozy fantasy about a tea shop wizard"
  python -m src.main -p "Story..." --title "My Novel" --genre sci-fi --length short
  python -m src.main -i
        """,
    )

    # ---- Mode ----
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Run in interactive (guided) mode",
    )

    # ---- Story description ----
    parser.add_argument(
        "-p", "--prompt",
        type=str,
        default=None,
        help="Story description / prompt for the novel",
    )

    # ---- Optional overrides ----
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Novel title (auto-generated if omitted)",
    )
    parser.add_argument(
        "--genre",
        type=str,
        default=None,
        help="Genre: fantasy, sci-fi, romance, mystery, thriller, etc.",
    )
    parser.add_argument(
        "--length",
        type=str,
        choices=["short", "medium", "long"],
        default=None,
        help="Length preset (short=5ch/5k words, medium=10ch/15k, long=20ch/30k)",
    )
    parser.add_argument(
        "--style",
        type=str,
        default=None,
        help="Narrative style (e.g. 'third-person cinematic, atmospheric')",
    )

    # ---- File paths ----
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml (default: config/config.yaml)",
    )
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Path to .env file (default: .env)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: output/)",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["markdown", "txt", "json"],
        default="markdown",
        help="Output format (default: markdown)",
    )

    # ---- Debug ----
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose (DEBUG) logging",
    )

    return parser


# ---------------------------------------------------------------------------
# Interactive mode
# ---------------------------------------------------------------------------

def run_interactive(agent_config: dict) -> dict:
    """Run the guided interactive prompt and return the story description + options."""
    print(BANNER)
    print("Interactive Mode — describe your novel and we'll write it!\n")

    # --- Genre ---
    print("First, what genre should the novel be?")
    print("  Examples: fantasy, sci-fi, romance, mystery, thriller, "
          "historical, horror, cyberpunk")
    genre = _ask("Genre", default="fantasy").strip().lower()

    # --- Title ---
    print("\nDo you have a title in mind? (press Enter to auto-generate)")
    title = _ask("Title", default="").strip()

    # --- Length ---
    print("\nHow long should the novel be?")
    print("  [s]hort  — 5 chapters,  ~5,000 words")
    print("  [m]edium — 10 chapters, ~15,000 words  (default)")
    print("  [l]ong   — 20 chapters, ~30,000 words")
    length_choice = _ask("Length [s/m/l]", default="m").strip().lower()
    length_map = {"s": "short", "m": "medium", "l": "long"}
    length = length_map.get(length_choice, "medium")

    # --- Style ---
    print("\nAny specific style or tone? (press Enter to auto-select)")
    print("  Examples: third-person limited, first-person gritty, "
          "atmospheric dark, light-hearted YA")
    style = _ask("Style", default="").strip()

    # --- Story description ---
    print("\n" + "=" * 50)
    print("Now describe your story. What is it about?")
    print("Include key elements: setting, main character, conflict, themes.")
    print("Type your description and press Enter twice to finish.\n")
    prompt_lines = []
    while True:
        line = input("> ").strip()
        if line == "" and prompt_lines:
            break
        if line:
            prompt_lines.append(line)
    description = "\n".join(prompt_lines)

    # --- Confirm ---
    print("\n" + "-" * 50)
    print("  Summary:")
    print(f"    Genre   : {genre}")
    print(f"    Title   : {title or '(auto-generate)'}")
    print(f"    Length  : {length}")
    print(f"    Style   : {style or '(auto-select)'}")
    print(f"    Prompt  : {description[:120]}{'...' if len(description) > 120 else ''}")
    print("-" * 50)

    if not _confirm("\nProceed with writing?"):
        print("Aborted.")
        sys.exit(0)

    return {
        "prompt": description,
        "title": title or None,
        "genre": _normalize_genre(genre),
        "length": length,
        "style": style or None,
    }


def _ask(question: str, default: str = "") -> str:
    """Prompt the user with a question, returning the answer or default."""
    if default:
        result = input(f"  {question} [{default}]: ")
        return result if result.strip() else default
    else:
        return input(f"  {question}: ")


def _confirm(question: str) -> bool:
    """Ask a yes/no question."""
    answer = input(f"{question} [Y/n]: ").strip().lower()
    return answer in ("", "y", "yes")


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None):
    """Main CLI entry point.

    Args:
        argv: Command-line arguments (defaults to sys.argv).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # --- Logging ---
    logger.remove()
    logger.add(
        sys.stderr,
        level="DEBUG" if args.verbose else "INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )

    # --- Load config ---
    cfg = load_config(args.config)
    env_config = load_env(args.env)
    api_key = env_config["api_key"]

    # --- Resolve model: .env overrides config.yaml ---
    env_model = env_config.get("model")
    env_summary_model = env_config.get("summary_model")
    env_base_url = env_config.get("base_url")

    model = env_model or cfg["api"].get("model", "claude-sonnet-4-20250514")
    summary_model = env_summary_model or cfg["api"].get("summary_model", "claude-haiku-4-20250514")

    # --- Validate API key ---
    if not api_key:
        logger.error(
            "ANTHROPIC_API_KEY not found. Set it via:\n"
            "  - .env file (ANTHROPIC_API_KEY=sk-ant-...)\n"
            "  - environment variable"
        )
        sys.exit(1)

    # --- Determine story description ---
    if args.interactive:
        interactive_result = run_interactive(cfg)
        prompt = interactive_result["prompt"]
        title_override = interactive_result["title"]
        genre_override = interactive_result["genre"]
        length_override = interactive_result["length"]
        style_override = interactive_result["style"]
    else:
        if not args.prompt:
            parser.error(
                "Either --prompt/-p or --interactive/-i is required.\n"
                "Example: python -m src.main -p 'A fantasy adventure...'"
            )
        prompt = args.prompt
        title_override = args.title
        genre_override = args.genre
        length_override = args.length
        style_override = args.style

    # --- Apply length preset ---
    preset = LENGTH_PRESETS.get(length_override or "medium", LENGTH_PRESETS["medium"])

    # --- Create Novel model ---
    novel = Novel(
        title=title_override or "Untitled",
        genre=_normalize_genre(genre_override or cfg["novel"]["default_genre"]),
        target_chapters=preset["target_chapters"],
        target_word_count=preset["target_word_count"],
        budget_usd=cfg["budget"].get("max_cost_usd", 5.0),
    )

    # --- Override output dir if provided ---
    output_dir = args.output_dir or cfg["output"].get("output_dir", "output")

    # --- Initialize services ---
    client = ClaudeClient(
        api_key=api_key,
        base_url=env_base_url,
        default_model=model,
        summary_model=summary_model,
        max_retries=cfg["api"].get("max_retries", 3),
        timeout_seconds=cfg["api"].get("timeout_seconds", 120),
        default_max_tokens=cfg["api"].get("max_tokens", 4096),
        default_temperature=cfg["api"].get("temperature", 0.7),
        input_price_per_mtok=float(cfg["api"].get("input_price_per_mtok", 3.0)),
        output_price_per_mtok=float(cfg["api"].get("output_price_per_mtok", 15.0)),
        extra_headers=cfg["api"].get("extra_headers"),
    )
    fs = FileService(output_root=output_dir)

    # --- Agent configuration ---
    agent_config = {
        "quality": {
            "min_accept_score": cfg["quality"].get("min_score", 7),
            "max_rewrite_attempts": cfg["quality"].get("max_rewrites", 3),
            "temperature_creative": cfg["quality"].get("temperature_creative", 0.8),
            "temperature_analytical": cfg["quality"].get("temperature_analytical", 0.3),
            "max_tokens_creative": cfg["quality"].get("max_tokens_creative", 4096),
            "max_tokens_analytical": cfg["quality"].get("max_tokens_analytical", 2048),
        },
        "checkpoints": {
            "enabled": cfg["output"].get("save_checkpoints", True),
            "dir": cfg["output"].get("output_dir", "output") + "/.checkpoints",
        },
    }

    # --- Run ---
    print(BANNER)
    logger.info(f"Starting novel: '{novel.title}' ({novel.genre})")
    logger.info(f"Target: {novel.target_chapters} chapters, "
                f"~{novel.target_word_count:,} words")
    logger.info(f"Budget limit: ${cfg['budget'].get('max_cost_usd', 5.0):.2f}")
    print()

    try:
        agent = NovelAgent(
            novel=novel,
            client=client,
            file_service=fs,
            config=agent_config,
        )
        result = agent.run(prompt)

        # --- Print summary ---
        print("\n" + "=" * 60)
        print("  NOVEL COMPLETE!")
        print(f"  Title    : {result.title}")
        print(f"  Genre    : {result.genre}")
        print(f"  Chapters : {len(agent.chapters)}")
        total_words = sum(ch.word_count for ch in agent.chapters)
        print(f"  Words    : {total_words:,}")
        print(f"  Cost     : ${agent.total_cost_usd:.4f}")
        print(f"  Output   : {fs.output_root / novel.title}")
        print("=" * 60)

    except KeyboardInterrupt:
        print("\n\n⚠  Interrupted — checkpoint saved (resume support TBD)")
        sys.exit(130)
    except Exception as exc:
        logger.error("Pipeline failed: " + str(exc), exc_info=args.verbose)
        sys.exit(1)


if __name__ == "__main__":
    main()
