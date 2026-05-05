"""
Novel data model.

Represents the top-level structure of a novel being generated.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class NovelStatus(str, Enum):
    """Status of novel generation pipeline."""

    DRAFT = "draft"
    REQUIREMENTS_ANALYZED = "requirements_analyzed"
    WORLD_BUILDING = "world_building"
    CHARACTER_DESIGN = "character_design"
    PLOT_OUTLINE = "plot_outline"
    CHAPTER_WRITING = "chapter_writing"
    QUALITY_REVIEW = "quality_review"
    COMPLETED = "completed"
    PAUSED = "paused"
    FAILED = "failed"


class NovelGenre(str, Enum):
    """Common novel genres."""

    FANTASY = "fantasy"
    SCI_FI = "sci_fi"
    ROMANCE = "romance"
    MYSTERY = "mystery"
    HORROR = "horror"
    HISTORICAL = "historical"
    CONTEMPORARY = "contemporary"
    XIANXIA = "xianxia"
    WUXIA = "wuxia"
    ADVENTURE = "adventure"
    SLICE_OF_LIFE = "slice_of_life"
    OTHER = "other"


class Volume(BaseModel):
    """A volume groups multiple chapters for long novels (>50 chapters)."""

    volume_number: int = Field(..., ge=1, description="Volume number (1-indexed)")
    title: str = Field(default="", description="Volume title")
    summary: str = Field(default="", description="Volume-level summary (~500 chars)")
    start_chapter: int = Field(..., ge=1, description="First chapter in this volume")
    end_chapter: int = Field(..., ge=1, description="Last chapter in this volume")
    character_states_snapshot: dict[str, Any] = Field(
        default_factory=dict,
        description="Snapshot of all character states at end of volume",
    )
    unresolved_clues: list[str] = Field(
        default_factory=list,
        description="Clue IDs unresolved at end of volume",
    )

    @field_validator("end_chapter")
    @classmethod
    def end_must_be_gte_start(cls, v: int, info: Any) -> int:
        start = info.data.get("start_chapter")
        if start is not None and v < start:
            raise ValueError(f"end_chapter ({v}) must be >= start_chapter ({start})")
        return v


class Novel(BaseModel):
    """Top-level model representing a complete novel."""

    # ---- Basic metadata ----
    title: str = Field(..., min_length=1, description="Novel title")
    author: str = Field(default="MiniNovel AI", description="Author name")
    genre: NovelGenre = Field(default=NovelGenre.OTHER, description="Primary genre")
    sub_genres: list[str] = Field(default_factory=list, description="Secondary genres")
    tags: list[str] = Field(default_factory=list, description="Tags for categorization")
    style: str = Field(default="", description="Writing style description")
    target_word_count: int = Field(
        default=50000, ge=1000, description="Target total word count"
    )
    target_chapters: int = Field(
        default=30, ge=1, description="Target number of chapters"
    )

    # ---- Generation status ----
    status: NovelStatus = Field(
        default=NovelStatus.DRAFT, description="Current pipeline status"
    )
    current_chapter: int = Field(
        default=0, ge=0, description="Last completed chapter (0 = not started)"
    )

    # ---- Summary / synopsis ----
    synopsis: str = Field(default="", description="One-paragraph novel synopsis")
    requirements_summary: str = Field(
        default="", description="Summary of user requirements"
    )

    # ---- Volumes (for novels > 50 chapters) ----
    volumes: list[Volume] = Field(
        default_factory=list, description="Volume definitions"
    )

    # ---- Timestamps ----
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Creation timestamp (UTC)",
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Last update timestamp (UTC)",
    )

    # ---- Output paths ----
    output_dir: str = Field(default="./output", description="Output directory root")
    novel_dir_name: str = Field(
        default="", description="Novel-specific subdirectory name"
    )

    # ---- Budget control ----
    budget_usd: float = Field(
        default=5.0, ge=0.0, description="Maximum cost budget in USD"
    )

    def model_post_init(self, __context: Any) -> None:
        """Auto-generate novel_dir_name if empty."""
        if not self.novel_dir_name:
            slug = (
                self.title.lower()
                .replace(" ", "_")
                .replace("/", "_")
                .replace("\\", "_")
            )
            self.novel_dir_name = slug

    @property
    def completed_chapters(self) -> int:
        """Number of completed chapters (alias for current_chapter)."""
        return self.current_chapter

    @property
    def progress_percent(self) -> float:
        """Writing progress as percentage (0-100)."""
        if self.target_chapters == 0:
            return 0.0
        return min(100.0, round(self.current_chapter / self.target_chapters * 100, 1))

    @property
    def has_volumes(self) -> bool:
        """Whether the novel uses volume partitioning."""
        return len(self.volumes) > 0

    def touch(self) -> None:
        """Update the updated_at timestamp."""
        self.updated_at = datetime.now(timezone.utc)
