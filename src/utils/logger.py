"""
Logging utility for MiniNovel Agent.

Uses loguru for structured, colorful logging.
"""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def setup_logger(
    level: str = "INFO",
    log_file: str | Path | None = None,
    rotation: str = "10 MB",
    retention: str = "7 days",
) -> None:
    """Configure the global logger.

    Args:
        level: Minimum log level (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional file path for persistent logs.
        rotation: When to rotate the log file.
        retention: How long to keep old logs.
    """
    logger.remove()  # Remove default handler

    # Console handler (stdout, colorized)
    logger.add(
        sys.stdout,
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # File handler (if requested)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            str(log_path),
            level="DEBUG",  # File always gets DEBUG
            rotation=rotation,
            retention=retention,
            encoding="utf-8",
            format=(
                "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
                "{name}:{function}:{line} | {message}"
            ),
        )
        logger.info(f"Logging to file: {log_path}")


# Make logger importable from this module
__all__ = ["logger", "setup_logger"]
