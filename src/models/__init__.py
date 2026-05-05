"""
Data models for MiniNovel Agent.

Exports:
    Novel, NovelStatus, NovelGenre, Volume
    Character, RoleType, ImportanceLevel, Relationship, CharacterStateSnapshot
    World, MagicSystem, MagicSystemType, TimePeriod, Location, Faction
    Chapter, ChapterStatus, ChapterSummary, QualityReport, QualityIssue,
    ClueReference, CharacterAppearance
"""

from .novel import Novel, NovelGenre, NovelStatus, Volume
from .character import (
    Character,
    CharacterStateSnapshot,
    ImportanceLevel,
    Relationship,
    RoleType,
)
from .world import (
    Faction,
    Location,
    MagicSystem,
    MagicSystemType,
    TimePeriod,
    World,
)
from .chapter import (
    Chapter,
    ChapterStatus,
    ChapterSummary,
    CharacterAppearance,
    ClueReference,
    QualityIssue,
    QualityReport,
)

__all__ = [
    # novel
    "Novel",
    "NovelGenre",
    "NovelStatus",
    "Volume",
    # character
    "Character",
    "CharacterStateSnapshot",
    "ImportanceLevel",
    "Relationship",
    "RoleType",
    # world
    "World",
    "MagicSystem",
    "MagicSystemType",
    "TimePeriod",
    "Location",
    "Faction",
    # chapter
    "Chapter",
    "ChapterStatus",
    "ChapterSummary",
    "QualityReport",
    "QualityIssue",
    "CharacterAppearance",
    "ClueReference",
]
