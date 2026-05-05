"""
Character data model.

Represents a character within a novel, including state tracking
for the Character State Machine architecture.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class RoleType(str, Enum):
    """Common character role types."""

    PROTAGONIST = "protagonist"
    ANTAGONIST = "antagonist"
    DEUTERAGONIST = "deuteragonist"
    MENTOR = "mentor"
    LOVE_INTEREST = "love_interest"
    SIDEKICK = "sidekick"
    SUPPORTING = "supporting"
    MINOR = "minor"
    CAMEO = "cameo"


class ImportanceLevel(str, Enum):
    """How critical a character is to the story."""

    PRIMARY = "primary"
    SECONDARY = "secondary"
    TERTIARY = "tertiary"


class Relationship(BaseModel):
    """A directed relationship between this character and another."""

    target_character_id: str = Field(..., description="ID of related character")
    relation_type: str = Field(..., description="e.g., friend, enemy, spouse, mentor")
    description: str = Field(default="", description="Relationship details")
    first_met_chapter: int = Field(default=0, ge=0, description="Chapter they first met")


class CharacterStateSnapshot(BaseModel):
    """Snapshot of a character's state at a particular chapter."""

    chapter_number: int = Field(..., ge=0, description="Chapter this snapshot corresponds to")
    emotional_state: str = Field(default="", description="e.g., curious, angry, conflicted")
    physical_state: str = Field(default="", description="e.g., healthy, injured, exhausted")
    location: str = Field(default="", description="Where the character is")
    goals: list[str] = Field(default_factory=list, description="Current short-term goals")
    beliefs: list[str] = Field(default_factory=list, description="Current beliefs/worldview")
    summary: str = Field(default="", description="One-sentence summary of state change")


class Character(BaseModel):
    """Represents a character in the novel."""

    # ---- Identity ----
    character_id: str = Field(..., description="Unique character ID (slug)")
    name: str = Field(..., min_length=1, description="Character name")
    aliases: list[str] = Field(default_factory=list, description="Nicknames, titles")

    # ---- Demographics ----
    age: int = Field(default=18, ge=0, description="Age (0 = unknown/immortal)")
    gender: str = Field(default="unspecified", description="Gender identity")

    # ---- Role & Importance ----
    role_type: RoleType = Field(default=RoleType.SUPPORTING, description="Story role")
    importance: ImportanceLevel = Field(
        default=ImportanceLevel.SECONDARY, description="Importance to plot"
    )

    # ---- Appearance ----
    appearance: str = Field(default="", description="Physical appearance description")
    distinguishing_features: list[str] = Field(
        default_factory=list, description="e.g., scar on left cheek, red eyes"
    )

    # ---- Personality ----
    personality: str = Field(
        default="", description="Personality description (1-3 sentences)"
    )
    personality_traits: list[str] = Field(
        default_factory=list, description="e.g., brave, impulsive, kind"
    )
    flaws: list[str] = Field(
        default_factory=list, description="Character flaws / weaknesses"
    )
    quirks: list[str] = Field(
        default_factory=list, description="Distinctive mannerisms or habits"
    )

    # ---- Background ----
    background: str = Field(default="", description="Character background / backstory")
    origin: str = Field(default="", description="Place of origin / hometown")
    occupation: str = Field(default="", description="Current job or role in society")

    # ---- Abilities ----
    abilities: list[str] = Field(
        default_factory=list, description="Skills, powers, abilities"
    )
    limitations: list[str] = Field(
        default_factory=list, description="Limitations / restrictions"
    )

    # ---- Motivation ----
    motivation: str = Field(default="", description="Core motivation / driving force")
    inner_conflict: str = Field(default="", description="Internal struggle")
    arc_description: str = Field(default="", description="Planned character arc")

    # ---- Relationships ----
    relationships: list[Relationship] = Field(
        default_factory=list, description="Relationships to other characters"
    )

    # ---- State machine ----
    current_state: CharacterStateSnapshot = Field(
        default_factory=lambda: CharacterStateSnapshot(chapter_number=0),
        description="Current state (mirrors latest in state_history)",
    )
    state_history: list[CharacterStateSnapshot] = Field(
        default_factory=list, description="Ordered state snapshots over chapters"
    )

    # ---- Metadata ----
    first_appearance_chapter: int = Field(
        default=0, ge=0, description="First chapter this character appears (0 = N/A)"
    )
    notes: str = Field(default="", description="Additional notes")

    @field_validator("character_id")
    @classmethod
    def character_id_must_be_slug(cls, v: str) -> str:
        v = v.strip().lower().replace(" ", "_")
        if not v:
            raise ValueError("character_id must not be empty")
        return v

    # ------------------------------------------------------------------
    # Convenience helpers (not serialised — computed properties)
    # ------------------------------------------------------------------

    @property
    def full_name(self) -> str:
        """Primary name."""
        return self.name

    @property
    def status_card(self) -> str:
        """Generate a compact status card for prompt injection."""
        cs = self.current_state
        lines = [
            f"[{self.name}] ({self.role_type.value}, {self.importance.value})",
            f"  Personality: {self.personality}" if self.personality else "",
            f"  Motivation: {self.motivation}" if self.motivation else "",
            f"  Current state: {cs.emotional_state}" if cs.emotional_state else "",
            f"  Goals: {', '.join(cs.goals)}" if cs.goals else "",
        ]
        return "\n".join(line for line in lines if line)

    @property
    def compact_card(self) -> str:
        """Ultra-compact card (~2 lines) for token-budgeted contexts."""
        return (
            f"{self.name}[{self.role_type.value}]: {self.personality[:80]}"
            + ("..." if len(self.personality) > 80 else "")
        )

    def record_state(self, chapter_number: int, emotional_state: str = "",
                     physical_state: str = "", location: str = "",
                     goals: list[str] | None = None,
                     beliefs: list[str] | None = None,
                     summary: str = "") -> CharacterStateSnapshot:
        """Record a new state snapshot and update current_state."""
        snapshot = CharacterStateSnapshot(
            chapter_number=chapter_number,
            emotional_state=emotional_state,
            physical_state=physical_state,
            location=location,
            goals=goals or [],
            beliefs=beliefs or [],
            summary=summary,
        )
        self.state_history.append(snapshot)
        self.current_state = snapshot
        return snapshot

    def add_relationship(self, target_id: str, rel_type: str,
                         description: str = "", first_met: int = 0) -> Relationship:
        """Add a relationship (no-op if already exists with same type)."""
        # Check for duplicate
        for r in self.relationships:
            if r.target_character_id == target_id and r.relation_type == rel_type:
                return r
        rel = Relationship(
            target_character_id=target_id,
            relation_type=rel_type,
            description=description,
            first_met_chapter=first_met,
        )
        self.relationships.append(rel)
        return rel
