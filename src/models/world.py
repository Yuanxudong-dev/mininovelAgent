"""
World-building data model.

Represents the fictional world / setting of a novel.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class MagicSystemType(str, Enum):
    """Category of magic/power system."""

    NONE = "none"
    SOFT = "soft"
    HARD = "hard"
    HYBRID = "hybrid"


class TimePeriod(BaseModel):
    """A significant era / period in the world's timeline."""

    name: str = Field(..., description="Era name, e.g., 'Age of Dragons'")
    start_year: int = Field(default=0, description="Start year (can be negative)")
    end_year: int = Field(default=0, description="End year (can be negative)")
    summary: str = Field(default="", description="Key events of this period")
    key_events: list[str] = Field(default_factory=list, description="Major events")


class Location(BaseModel):
    """A notable location in the world."""

    location_id: str = Field(..., description="Unique location ID (slug)")
    name: str = Field(..., description="Location name")
    location_type: str = Field(
        default="general", description="Type: city, village, continent, dungeon, etc."
    )
    description: str = Field(default="", description="Location description")
    parent_location_id: Optional[str] = Field(
        default=None, description="Parent location (for hierarchy)"
    )
    climate: str = Field(default="", description="Climate description")
    population: str = Field(default="", description="Population estimate")
    notable_features: list[str] = Field(
        default_factory=list, description="Distinct features"
    )
    related_characters: list[str] = Field(
        default_factory=list, description="Character IDs associated with this location"
    )

    @field_validator("location_id")
    @classmethod
    def location_id_must_be_slug(cls, v: str) -> str:
        return v.strip().lower().replace(" ", "_")


class Faction(BaseModel):
    """A faction / organization in the world."""

    faction_id: str = Field(..., description="Unique faction ID (slug)")
    name: str = Field(..., description="Faction name")
    faction_type: str = Field(
        default="general",
        description="e.g., kingdom, guild, cult, rebellion, corporation",
    )
    description: str = Field(default="", description="Faction description")
    goals: list[str] = Field(default_factory=list, description="Faction goals")
    members: list[str] = Field(
        default_factory=list, description="Character IDs belonging to this faction"
    )
    allies: list[str] = Field(
        default_factory=list, description="Allied faction IDs"
    )
    enemies: list[str] = Field(
        default_factory=list, description="Enemy faction IDs"
    )

    @field_validator("faction_id")
    @classmethod
    def faction_id_must_be_slug(cls, v: str) -> str:
        return v.strip().lower().replace(" ", "_")


class MagicSystem(BaseModel):
    """Magic/power system details (for fantasy/sci-fi/xianxia genres)."""

    system_type: MagicSystemType = Field(
        default=MagicSystemType.NONE, description="Type of magic system"
    )
    name: str = Field(default="", description="System name, e.g., 'Qi Cultivation'")
    description: str = Field(default="", description="How the system works")
    rules: list[str] = Field(default_factory=list, description="Core rules")
    limitations: list[str] = Field(
        default_factory=list, description="Limits / costs of using magic"
    )
    levels: list[str] = Field(
        default_factory=list, description="Power tiers / stages"
    )
    elements: list[str] = Field(
        default_factory=list, description="Elements (fire, water, etc.)"
    )
    source: str = Field(
        default="", description="Source of magic, e.g., 'innate', 'ritual', 'divine'"
    )


class World(BaseModel):
    """Represents the complete world-building data for a novel."""

    # ---- Identity ----
    world_name: str = Field(..., min_length=1, description="World / setting name")
    world_type: str = Field(
        default="fantasy",
        description="World type: fantasy, modern, sci-fi, historical, post-apocalyptic, etc.",
    )
    tagline: str = Field(default="", description="One-line world description")

    # ---- Description ----
    description: str = Field(
        default="", description="One-paragraph world overview"
    )
    atmosphere: str = Field(
        default="", description="Overall atmosphere / tone of the world"
    )

    # ---- Rules & Laws ----
    rules: list[str] = Field(
        default_factory=list,
        description="Fundamental world rules / laws of nature",
    )
    history: str = Field(
        default="", description="World history summary"
    )
    timeline: list[TimePeriod] = Field(
        default_factory=list, description="Major historical periods"
    )

    # ---- Geography ----
    geography: str = Field(default="", description="Geographic overview")
    locations: list[Location] = Field(
        default_factory=list, description="Notable locations"
    )

    # ---- Culture ----
    culture: str = Field(default="", description="Cultural overview")
    languages: list[str] = Field(
        default_factory=list, description="Languages spoken"
    )
    religions: list[str] = Field(
        default_factory=list, description="Religious systems / deities"
    )
    technology_level: str = Field(
        default="medieval", description="Technology level description"
    )
    economy: str = Field(default="", description="Economic system description")
    political_system: str = Field(default="", description="Political structure")

    # ---- Factions ----
    factions: list[Faction] = Field(
        default_factory=list, description="Factions and organizations"
    )

    # ---- Magic / Power System ----
    magic_system: MagicSystem = Field(
        default_factory=MagicSystem, description="Magic/power system details"
    )

    # ---- Key elements ----
    key_items: list[str] = Field(
        default_factory=list, description="Important artifacts / objects"
    )
    key_concepts: list[str] = Field(
        default_factory=list, description="Key world concepts / themes"
    )

    # ---- Metadata ----
    notes: str = Field(default="", description="Additional notes")

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @property
    def summary_card(self) -> str:
        """Compact world summary for prompt injection (~400 tokens)."""
        parts = [f"World: {self.world_name} ({self.world_type})"]
        if self.tagline:
            parts.append(f"  Tagline: {self.tagline}")
        if self.description:
            parts.append(f"  Description: {self.description[:200]}")
        if self.rules:
            parts.append(f"  Rules: {'; '.join(self.rules[:5])}")
        if self.magic_system.name:
            parts.append(f"  Magic: {self.magic_system.name}")
        if self.technology_level:
            parts.append(f"  Technology: {self.technology_level}")
        return "\n".join(parts)

    @property
    def compact_card(self) -> str:
        """Ultra-compact world card for token-budgeted contexts."""
        return (
            f"World[{self.world_name}]: {self.tagline or self.description[:80]}"
        )

    def get_location(self, location_id: str) -> Location | None:
        """Find a location by ID."""
        for loc in self.locations:
            if loc.location_id == location_id:
                return loc
        return None

    def get_faction(self, faction_id: str) -> Faction | None:
        """Find a faction by ID."""
        for fac in self.factions:
            if fac.faction_id == faction_id:
                return fac
        return None
