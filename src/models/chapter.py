"""
Chapter data model.

Represents a single chapter of the novel, including content,
summary chain data, clue tracking, and quality review information.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class ChapterStatus(str, Enum):
    """Status of chapter generation."""

    DRAFT = "draft"            # First pass generated
    REWRITING = "rewriting"    # Being rewritten
    REVIEWED = "reviewed"      # Reviewed, may need changes
    APPROVED = "approved"      # Passed quality review
    PUBLISHED = "published"    # Final version


class QualityIssue(BaseModel):
    """A specific quality issue found during review."""

    severity: str = Field(
        default="minor", description="minor | moderate | major | critical"
    )
    category: str = Field(
        default="general",
        description="e.g., plot_hole, inconsistency, pacing, ooc (out of character), grammar",
    )
    description: str = Field(..., description="Issue description")
    location_hint: str = Field(
        default="", description="Approximate location in content"
    )
    suggestion: str = Field(default="", description="Fix suggestion")


class ClueReference(BaseModel):
    """Reference to a clue that appears, develops, or resolves in this chapter."""

    clue_id: str = Field(..., description="Clue ID from the clue manager")
    action: str = Field(
        ...,
        description="Action: introduced, developed, hinted, partially_revealed, resolved",
    )
    description: str = Field(default="", description="How the clue is handled")
    affected_characters: list[str] = Field(
        default_factory=list, description="Character IDs affected"
    )
    importance_change: Optional[str] = Field(
        default=None, description="New importance level if changed"
    )


class CharacterAppearance(BaseModel):
    """Record of a character appearing in this chapter."""

    character_id: str = Field(..., description="Character ID")
    scene_count: int = Field(default=1, ge=1, description="Number of scenes")
    role_in_chapter: str = Field(default="supporting", description="Role in this chapter")
    state_change: str = Field(
        default="", description="Notable state change (emotional, physical, etc.)"
    )


class ChapterSummary(BaseModel):
    """Structured summary of a chapter (for the Summary Chain architecture)."""

    one_line: str = Field(
        default="", description="One-sentence summary (max ~ 50 words)"
    )
    one_paragraph: str = Field(
        default="", description="One-paragraph summary (max ~ 150 words)"
    )
    key_events: list[str] = Field(
        default_factory=list, description="Key events, ordered"
    )
    character_state_changes: dict[str, str] = Field(
        default_factory=dict,
        description="Character ID -> state change description",
    )
    new_clues: list[str] = Field(
        default_factory=list, description="New clues introduced"
    )
    resolved_clues: list[str] = Field(
        default_factory=list, description="Clues resolved in this chapter"
    )
    unresolved_clues: list[str] = Field(
        default_factory=list, description="Clues still outstanding after this chapter"
    )
    tone: str = Field(default="", description="Overall tone of the chapter")
    pov_character: str = Field(
        default="", description="Character ID of point-of-view character"
    )


class QualityReport(BaseModel):
    """Quality review report for a chapter."""

    overall_score: float = Field(
        default=0.0, ge=0.0, le=10.0, description="Overall quality score (0-10)"
    )
    scores: dict[str, float] = Field(
        default_factory=dict,
        description="Sub-scores: plot_consistency, character_consistency, "
        "pacing, prose_quality, dialogue, world_consistency",
    )
    issues: list[QualityIssue] = Field(default_factory=list)
    requires_rewrite: bool = Field(default=False, description="Whether rewrite is needed")
    reviewer_notes: str = Field(default="", description="Overall reviewer notes")


class Chapter(BaseModel):
    """Represents a single chapter of the novel."""

    # ---- Core identity ----
    chapter_number: int = Field(..., ge=1, description="Chapter number (1-indexed)")
    title: str = Field(default="", description="Chapter title")
    status: ChapterStatus = Field(
        default=ChapterStatus.DRAFT, description="Chapter status"
    )

    # ---- Content ----
    content: str = Field(default="", description="Full chapter text")
    word_count: int = Field(default=0, ge=0, description="Actual word count of content")
    raw_api_response: str = Field(
        default="", description="Raw API response (for debugging)", repr=False
    )

    # ---- Summary (Summary Chain) ----
    summary: ChapterSummary = Field(
        default_factory=ChapterSummary,
        description="Structured summary for context propagation",
    )

    # ---- Clue tracking ----
    clue_references: list[ClueReference] = Field(
        default_factory=list, description="Clues referenced in this chapter"
    )

    # ---- Character tracking ----
    character_appearances: list[CharacterAppearance] = Field(
        default_factory=list, description="Characters appearing in this chapter"
    )

    # ---- Quality ----
    quality_report: Optional[QualityReport] = Field(
        default=None, description="Quality review report (if reviewed)"
    )
    rewrite_count: int = Field(
        default=0, ge=0, description="Number of rewrites attempted"
    )
    rewrite_history: list[str] = Field(
        default_factory=list,
        description="Brief descriptions of each rewrite reason",
    )

    # ---- Metadata ----
    volume_number: int = Field(
        default=1, ge=1, description="Volume this chapter belongs to"
    )
    notes: str = Field(default="", description="Author notes")
    generated_at: Optional[str] = Field(
        default=None, description="Timestamp of generation"
    )
    tokens_used: int = Field(
        default=0, ge=0, description="API tokens consumed for this chapter"
    )

    # ---- Validators ----

    @field_validator("word_count")
    @classmethod
    def sync_word_count_from_content(cls, v: int, info: Any) -> int:
        """If word_count is 0 but content is non-empty, compute it.

        For Chinese text (no spaces between words), counts non-whitespace
        characters. For English-like text (has spaces), uses split().
        """
        if v == 0:
            content = info.data.get("content", "")
            if content:
                stripped = content.replace(" ", "").replace("\n", "").replace("\r", "")
                # If removing whitespace barely changes length → Chinese text
                if len(stripped) > len(content) * 0.5:
                    return len(stripped)
                return len(content.split())
        return v

    @model_validator(mode="after")
    def ensure_summary_has_chapter(self) -> "Chapter":
        """Ensure summary's one_line can fall back to first 100 chars."""
        if not self.summary.one_line and self.content:
            first_line = self.content.split("\n", 1)[0][:100]
            if first_line:
                self.summary.one_line = first_line.strip()
        return self

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @property
    def compact_summary(self) -> str:
        """Compact summary for prompt injection."""
        sl = self.summary
        parts = [f"Ch{self.chapter_number}: {sl.one_line or self.title}"]
        if sl.key_events:
            parts.append(f"  Events: {'; '.join(sl.key_events[:3])}")
        if sl.tone:
            parts.append(f"  Tone: {sl.tone}")
        return "\n".join(parts)

    def add_quality_issue(self, severity: str, category: str,
                          description: str, suggestion: str = "",
                          location_hint: str = "") -> QualityIssue:
        """Add a quality issue, lazily creating the quality report."""
        if self.quality_report is None:
            self.quality_report = QualityReport()
        issue = QualityIssue(
            severity=severity,
            category=category,
            description=description,
            suggestion=suggestion,
            location_hint=location_hint,
        )
        self.quality_report.issues.append(issue)
        return issue

    def mark_rewrite(self, reason: str) -> None:
        """Record a rewrite attempt."""
        self.rewrite_count += 1
        self.status = ChapterStatus.REWRITING
        self.rewrite_history.append(reason)

    def is_approved(self) -> bool:
        """Check if chapter has passed quality review."""
        return self.status in (ChapterStatus.APPROVED, ChapterStatus.PUBLISHED)
