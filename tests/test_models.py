"""
Unit tests for data models (Phase 2.5).

Covers:
    - Instantiation with defaults
    - Validation (field constraints)
    - Serialization (model_dump / model_dump_json)
    - Deserialization (model_validate)
    - Convenience methods and properties
"""

from __future__ import annotations

import json

import pytest

from src.models.novel import Novel, NovelGenre, NovelStatus, Volume
from src.models.character import (
    Character,
    CharacterStateSnapshot,
    ImportanceLevel,
    Relationship,
    RoleType,
)
from src.models.world import (
    Faction,
    Location,
    MagicSystem,
    MagicSystemType,
    TimePeriod,
    World,
)
from src.models.chapter import (
    Chapter,
    ChapterStatus,
    ChapterSummary,
    CharacterAppearance,
    ClueReference,
    QualityIssue,
    QualityReport,
)


# =====================================================================
# Novel & Volume
# =====================================================================

class TestVolume:
    def test_volume_creation(self):
        v = Volume(volume_number=1, start_chapter=1, end_chapter=20, title="Prologue Arc")
        assert v.volume_number == 1
        assert v.start_chapter == 1
        assert v.end_chapter == 20
        assert v.title == "Prologue Arc"
        assert v.summary == ""
        assert v.unresolved_clues == []

    def test_end_chapter_must_be_gte_start(self):
        with pytest.raises(ValueError, match="end_chapter"):
            Volume(volume_number=1, start_chapter=10, end_chapter=5)

    def test_volume_serialization(self):
        v = Volume(volume_number=2, start_chapter=21, end_chapter=40, title="Main Arc")
        data = v.model_dump()
        assert data["volume_number"] == 2
        assert data["title"] == "Main Arc"

    def test_volume_deserialization(self):
        data = {
            "volume_number": 3,
            "start_chapter": 41,
            "end_chapter": 60,
            "title": "Final Arc",
            "summary": "The conclusion",
            "character_states_snapshot": {"hero": {"emotional_state": "determined"}},
            "unresolved_clues": ["clue_007"],
        }
        v = Volume.model_validate(data)
        assert v.summary == "The conclusion"
        assert v.character_states_snapshot["hero"]["emotional_state"] == "determined"


class TestNovel:
    def test_novel_creation_defaults(self):
        n = Novel(title="Test Novel")
        assert n.title == "Test Novel"
        assert n.author == "MiniNovel AI"
        assert n.status == NovelStatus.DRAFT
        assert n.current_chapter == 0
        assert n.target_word_count == 50000
        assert n.target_chapters == 30
        assert n.volumes == []
        assert n.genre == NovelGenre.OTHER

    def test_novel_creation_full(self):
        n = Novel(
            title="星落之书",
            author="Tester",
            genre=NovelGenre.XIANXIA,
            target_word_count=120000,
            target_chapters=60,
        )
        assert n.genre == NovelGenre.XIANXIA
        assert n.target_chapters == 60

    def test_novel_dir_name_auto_generated(self):
        n = Novel(title="Test Novel")
        assert n.novel_dir_name == "test_novel"

    def test_novel_progress(self):
        n = Novel(title="Progress Test", target_chapters=30)
        assert n.progress_percent == 0.0
        n.current_chapter = 10
        assert n.progress_percent == 33.3
        n.current_chapter = 30
        assert n.progress_percent == 100.0
        n.current_chapter = 50  # overshoot
        assert n.progress_percent == 100.0

    def test_novel_has_volumes(self):
        n = Novel(title="Vol Test")
        assert not n.has_volumes
        n.volumes.append(Volume(volume_number=1, start_chapter=1, end_chapter=20))
        assert n.has_volumes

    def test_novel_touch_updates_timestamp(self):
        import time
        n = Novel(title="Touch Test")
        ts_before = n.updated_at
        time.sleep(0.001)
        n.touch()
        assert n.updated_at > ts_before

    def test_novel_serialization(self):
        n = Novel(title="Serial Test", genre=NovelGenre.MYSTERY)
        data = n.model_dump()
        assert data["title"] == "Serial Test"
        assert data["genre"] == "mystery"
        # Datetime objects are preserved in model_dump (Python mode)
        from datetime import datetime
        assert isinstance(data["created_at"], datetime)
        # JSON mode converts to string
        json_data = n.model_dump(mode="json")
        assert isinstance(json_data["created_at"], str)

    def test_novel_json_roundtrip(self):
        n = Novel(
            title="Roundtrip",
            genre=NovelGenre.SCI_FI,
            sub_genres=["cyberpunk", "dystopian"],
            tags=["ai", "future"],
        )
        json_str = n.model_dump_json()
        restored = Novel.model_validate_json(json_str)
        assert restored.title == n.title
        assert restored.genre == n.genre
        assert restored.sub_genres == n.sub_genres
        assert restored.tags == n.tags

    def test_novel_validation_title_required(self):
        with pytest.raises(ValueError):
            Novel(title="")


# =====================================================================
# Character
# =====================================================================

class TestCharacterStateSnapshot:
    def test_snapshot_creation(self):
        s = CharacterStateSnapshot(chapter_number=1, emotional_state="happy")
        assert s.chapter_number == 1
        assert s.emotional_state == "happy"
        assert s.goals == []

    def test_snapshot_defaults(self):
        s = CharacterStateSnapshot(chapter_number=0)
        assert s.emotional_state == ""
        assert s.physical_state == ""
        assert s.location == ""


class TestRelationship:
    def test_relationship_creation(self):
        r = Relationship(
            target_character_id="hero_b",
            relation_type="friend",
            description="childhood friends",
            first_met_chapter=0,
        )
        assert r.target_character_id == "hero_b"
        assert r.relation_type == "friend"


class TestCharacter:
    def test_character_creation_minimal(self):
        c = Character(character_id="hero_a", name="Lin Feng")
        assert c.character_id == "hero_a"
        assert c.name == "Lin Feng"
        assert c.role_type == RoleType.SUPPORTING
        assert c.importance == ImportanceLevel.SECONDARY
        assert c.age == 18
        assert c.state_history == []

    def test_character_creation_full(self):
        c = Character(
            character_id="villain_x",
            name="暗影之王",
            age=999,
            role_type=RoleType.ANTAGONIST,
            importance=ImportanceLevel.PRIMARY,
            personality="冷酷无情，但内心深处有未解的心结",
            personality_traits=["冷酷", "腹黑", "偏执"],
            flaws=["傲慢", "多疑"],
            motivation="毁灭世界以重建秩序",
            background="千年前的圣人，堕落后寻求复仇",
        )
        assert c.role_type == RoleType.ANTAGONIST
        assert c.importance == ImportanceLevel.PRIMARY
        assert len(c.personality_traits) == 3
        assert len(c.flaws) == 2

    def test_character_id_auto_slug(self):
        c = Character(character_id="  Dark Lord  ", name="Dark Lord")
        assert c.character_id == "dark_lord"

    def test_record_state(self):
        c = Character(character_id="hero", name="Hero")
        snap = c.record_state(
            chapter_number=1,
            emotional_state="curious",
            physical_state="healthy",
            location="Starting Village",
            goals=["find the sword"],
            summary="Hero begins the journey",
        )
        assert c.current_state.chapter_number == 1
        assert c.current_state.emotional_state == "curious"
        assert len(c.state_history) == 1
        assert snap == c.current_state

        # Record a second state
        c.record_state(chapter_number=3, emotional_state="determined")
        assert len(c.state_history) == 2
        assert c.current_state.chapter_number == 3

    def test_add_relationship(self):
        c = Character(character_id="hero", name="Hero")
        c.add_relationship("mentor_a", "mentor", "wise old man", 1)
        assert len(c.relationships) == 1
        assert c.relationships[0].target_character_id == "mentor_a"

        # Duplicate should not add
        c.add_relationship("mentor_a", "mentor")
        assert len(c.relationships) == 1

    def test_status_card(self):
        c = Character(
            character_id="hero",
            name="Lin Feng",
            role_type=RoleType.PROTAGONIST,
            importance=ImportanceLevel.PRIMARY,
            personality="勇敢且善良",
            motivation="保护家人",
        )
        c.record_state(chapter_number=2, emotional_state="坚定", goals=["修炼突破"])
        card = c.status_card
        assert "Lin Feng" in card
        assert "protagonist" in card
        assert "勇敢且善良" in card
        assert "坚定" in card

    def test_compact_card(self):
        c = Character(
            character_id="hero",
            name="Lin Feng",
            role_type=RoleType.PROTAGONIST,
            personality="勇敢且善良的年轻修炼者",
        )
        card = c.compact_card
        assert card.startswith("Lin Feng[protagonist]:")

    def test_character_serialization(self):
        c = Character(
            character_id="test_char",
            name="Test",
            role_type=RoleType.MENTOR,
            personality_traits=["wise", "mysterious"],
        )
        data = c.model_dump()
        assert data["character_id"] == "test_char"
        assert data["role_type"] == "mentor"

    def test_character_json_roundtrip(self):
        c = Character(
            character_id="round_char",
            name="Round",
            role_type=RoleType.PROTAGONIST,
            importance=ImportanceLevel.PRIMARY,
        )
        c.record_state(chapter_number=1, emotional_state="hopeful")
        c.add_relationship("sidekick", "friend", description="loyal companion")

        json_str = c.model_dump_json()
        restored = Character.model_validate_json(json_str)
        assert restored.character_id == c.character_id
        assert restored.name == c.name
        assert len(restored.state_history) == 1
        assert len(restored.relationships) == 1


# =====================================================================
# World
# =====================================================================

class TestTimePeriod:
    def test_timeperiod_creation(self):
        tp = TimePeriod(
            name="Age of Dragons",
            start_year=-1000,
            end_year=0,
            summary="Dragons ruled the world",
            key_events=["First dragon born", "Dragon war"],
        )
        assert tp.name == "Age of Dragons"
        assert tp.start_year == -1000
        assert len(tp.key_events) == 2


class TestLocation:
    def test_location_creation(self):
        loc = Location(
            location_id="dragon_peak",
            name="Dragon Peak",
            location_type="mountain",
            description="A sacred mountain where dragons gather",
            climate="cold, windy",
            notable_features=["dragon nest", "ancient ruins"],
        )
        assert loc.location_id == "dragon_peak"
        assert loc.location_type == "mountain"

    def test_location_hierarchy(self):
        parent = Location(location_id="kingdom", name="Northern Kingdom")
        child = Location(
            location_id="capital",
            name="Frost City",
            parent_location_id="kingdom",
        )
        assert child.parent_location_id == "kingdom"


class TestFaction:
    def test_faction_creation(self):
        f = Faction(
            faction_id="dark_cult",
            name="暗影教",
            faction_type="cult",
            description="A secret cult",
            goals=["resurrect the ancient god"],
            members=["villain_x"],
            allies=["rogue_guild"],
            enemies=["light_temple"],
        )
        assert f.faction_id == "dark_cult"
        assert len(f.allies) == 1
        assert len(f.enemies) == 1


class TestMagicSystem:
    def test_magic_system_none(self):
        ms = MagicSystem()
        assert ms.system_type == MagicSystemType.NONE
        assert ms.name == ""

    def test_magic_system_hard(self):
        ms = MagicSystem(
            system_type=MagicSystemType.HARD,
            name="气功体系",
            description="通过吸收天地灵气修炼",
            rules=["灵气有限", "修炼需功法"],
            levels=["练气", "筑基", "金丹", "元婴"],
            elements=["金", "木", "水", "火", "土"],
            source="innate",
        )
        assert ms.system_type == MagicSystemType.HARD
        assert len(ms.levels) == 4
        assert len(ms.elements) == 5


class TestWorld:
    def test_world_creation_minimal(self):
        w = World(world_name="天元大陆")
        assert w.world_name == "天元大陆"
        assert w.world_type == "fantasy"
        assert w.magic_system is not None
        assert w.locations == []
        assert w.factions == []

    def test_world_creation_full(self):
        w = World(
            world_name="天元大陆",
            world_type="xianxia",
            tagline="灵气复苏的时代",
            description="一个灵气复苏后的东方玄幻世界",
            atmosphere="epic, mysterious",
            rules=["强者为尊", "因果循环"],
            history="万年前神魔大战后世界破碎重生",
            technology_level="古代修仙文明",
            magic_system=MagicSystem(
                system_type=MagicSystemType.HARD,
                name="仙道体系",
            ),
            locations=[
                Location(location_id="lingyun_city", name="凌云城"),
            ],
            factions=[
                Faction(faction_id="sword_sect", name="剑宗"),
            ],
            key_items=["混沌珠", "诛仙剑"],
        )
        assert w.tagline == "灵气复苏的时代"
        assert len(w.rules) == 2
        assert w.magic_system.name == "仙道体系"

    def test_summary_card(self):
        w = World(
            world_name="Test World",
            tagline="A world of tests",
            description="This is a test world for unit testing purposes.",
            rules=["Rule 1", "Rule 2"],
            magic_system=MagicSystem(name="Test Magic"),
        )
        card = w.summary_card
        assert "Test World" in card
        assert "A world of tests" in card

    def test_compact_card(self):
        w = World(world_name="Compact World", tagline="Short and sweet")
        card = w.compact_card
        assert card.startswith("World[Compact World]")

    def test_get_location(self):
        w = World(
            world_name="Test",
            locations=[Location(location_id="cave", name="Dark Cave")],
        )
        loc = w.get_location("cave")
        assert loc is not None
        assert loc.name == "Dark Cave"
        assert w.get_location("nonexistent") is None

    def test_get_faction(self):
        w = World(
            world_name="Test",
            factions=[Faction(faction_id="guild", name="Adventurers Guild")],
        )
        fac = w.get_faction("guild")
        assert fac is not None
        assert fac.name == "Adventurers Guild"
        assert w.get_faction("nonexistent") is None

    def test_world_serialization(self):
        w = World(world_name="Serial World")
        data = w.model_dump()
        assert data["world_name"] == "Serial World"
        # Magic system should be present
        assert "magic_system" in data

    def test_world_json_roundtrip(self):
        w = World(
            world_name="Round World",
            world_type="sci-fi",
            timeline=[TimePeriod(name="The Fall", start_year=2150, end_year=2200)],
            magic_system=MagicSystem(system_type=MagicSystemType.NONE),
        )
        json_str = w.model_dump_json()
        restored = World.model_validate_json(json_str)
        assert restored.world_name == w.world_name
        assert len(restored.timeline) == 1
        assert restored.timeline[0].name == "The Fall"


# =====================================================================
# Chapter
# =====================================================================

class TestChapterSummary:
    def test_summary_defaults(self):
        s = ChapterSummary()
        assert s.one_line == ""
        assert s.key_events == []
        assert s.character_state_changes == {}

    def test_summary_full(self):
        s = ChapterSummary(
            one_line="Hero discovers the hidden cave",
            one_paragraph="After days of searching, the hero finally...",
            key_events=["found map", "entered cave", "triggered trap"],
            character_state_changes={"hero": "excited -> cautious"},
            tone="mysterious",
            pov_character="hero",
        )
        assert len(s.key_events) == 3
        assert s.character_state_changes["hero"] == "excited -> cautious"


class TestQualityIssue:
    def test_quality_issue_creation(self):
        qi = QualityIssue(
            severity="major",
            category="plot_hole",
            description="Character was in two places at once",
            location_hint="paragraph 3",
            suggestion="Clarify timeline",
        )
        assert qi.severity == "major"
        assert qi.category == "plot_hole"


class TestQualityReport:
    def test_report_creation(self):
        qr = QualityReport(
            overall_score=7.5,
            scores={"plot_consistency": 8.0, "character_consistency": 7.0},
            issues=[],
            requires_rewrite=False,
        )
        assert qr.overall_score == 7.5
        assert qr.scores["plot_consistency"] == 8.0
        assert not qr.requires_rewrite


class TestClueReference:
    def test_clue_reference_creation(self):
        cr = ClueReference(
            clue_id="clue_001",
            action="introduced",
            description="A mysterious key is found",
            affected_characters=["hero"],
        )
        assert cr.clue_id == "clue_001"
        assert cr.action == "introduced"


class TestCharacterAppearance:
    def test_appearance_creation(self):
        ca = CharacterAppearance(
            character_id="hero",
            scene_count=3,
            role_in_chapter="protagonist",
            state_change="从犹豫到坚定",
        )
        assert ca.character_id == "hero"
        assert ca.scene_count == 3


class TestChapter:
    def test_chapter_creation_minimal(self):
        ch = Chapter(chapter_number=1)
        assert ch.chapter_number == 1
        assert ch.status == ChapterStatus.DRAFT
        assert ch.word_count == 0
        assert ch.volume_number == 1
        assert ch.rewrite_count == 0

    def test_chapter_creation_with_content(self):
        ch = Chapter(
            chapter_number=1,
            title="启程",
            content="第一章的故事内容在这里... （省略3000字）",
            word_count=3000,
        )
        assert ch.title == "启程"
        assert ch.word_count == 3000

    def test_chapter_auto_summary_fallback(self):
        ch = Chapter(
            chapter_number=1,
            content="First line of the chapter\nMore content here...",
        )
        # The model validator should set one_line from first 100 chars
        assert ch.summary.one_line == "First line of the chapter"

    def test_chapter_compact_summary(self):
        ch = Chapter(
            chapter_number=5,
            title="The Revelation",
            content="Content...",
        )
        ch.summary = ChapterSummary(
            one_line="Hero learns the truth",
            key_events=["discovery", "confrontation"],
            tone="dark",
        )
        cs = ch.compact_summary
        assert f"Ch{ch.chapter_number}" in cs
        assert "Hero learns the truth" in cs

    def test_add_quality_issue(self):
        ch = Chapter(chapter_number=1)
        assert ch.quality_report is None

        ch.add_quality_issue(
            severity="minor",
            category="grammar",
            description="missing punctuation",
        )
        assert ch.quality_report is not None
        assert len(ch.quality_report.issues) == 1
        assert ch.quality_report.issues[0].severity == "minor"

    def test_mark_rewrite(self):
        ch = Chapter(chapter_number=1, content="Original draft")
        ch.mark_rewrite("pacing too slow in middle section")
        assert ch.rewrite_count == 1
        assert ch.status == ChapterStatus.REWRITING
        assert len(ch.rewrite_history) == 1

    def test_is_approved(self):
        ch = Chapter(chapter_number=1)
        assert not ch.is_approved()
        ch.status = ChapterStatus.APPROVED
        assert ch.is_approved()
        ch.status = ChapterStatus.PUBLISHED
        assert ch.is_approved()

    def test_chapter_serialization(self):
        ch = Chapter(
            chapter_number=3,
            title="转折",
            content="Some content...",
            word_count=2500,
            summary=ChapterSummary(one_line="Plot twist!"),
            volume_number=1,
            tokens_used=4500,
        )
        data = ch.model_dump()
        assert data["chapter_number"] == 3
        assert data["volume_number"] == 1
        # raw_api_response should NOT be in serialization output (repr=False)
        # But it can still be dumped unless exclude is used
        # Actually by default model_dump includes it; we just don't show in repr.
        # That's acceptable behavior.

    def test_chapter_json_roundtrip(self):
        ch = Chapter(
            chapter_number=2,
            title="Round Chapter",
            content="Test content for roundtrip",
            word_count=4,
            summary=ChapterSummary(
                one_line="Test",
                key_events=["event1"],
                tone="neutral",
            ),
            character_appearances=[
                CharacterAppearance(character_id="hero", scene_count=2),
            ],
            clue_references=[
                ClueReference(clue_id="c1", action="developed"),
            ],
        )
        ch.add_quality_issue("minor", "style", "too verbose", suggestion="trim")
        ch.mark_rewrite("test rewrite")

        json_str = ch.model_dump_json()
        restored = Chapter.model_validate_json(json_str)
        assert restored.chapter_number == ch.chapter_number
        assert restored.title == ch.title
        assert restored.summary.one_line == "Test"
        assert restored.summary.tone == "neutral"
        assert len(restored.character_appearances) == 1
        assert len(restored.clue_references) == 1
        assert restored.quality_report is not None
        assert len(restored.quality_report.issues) == 1
        assert restored.rewrite_count == 1
        assert len(restored.rewrite_history) == 1

    def test_chapter_full_lifecycle(self):
        """Simulate a chapter through its full lifecycle."""
        # Create
        ch = Chapter(chapter_number=7, title="Full Test")
        assert ch.status == ChapterStatus.DRAFT

        # Add content
        ch.content = "Full chapter text..." * 100
        ch.word_count = 3000
        ch.summary = ChapterSummary(
            one_line="Chapter 7 summary",
            key_events=["event_a", "event_b"],
        )

        # Mark character appearances
        ch.character_appearances.append(
            CharacterAppearance(
                character_id="hero",
                scene_count=5,
                state_change="从迷茫到觉悟",
            )
        )

        # Add clue
        ch.clue_references.append(
            ClueReference(clue_id="clue_003", action="resolved")
        )

        # First review — found issues
        ch.add_quality_issue("moderate", "pacing", "too slow in act 2")
        ch.add_quality_issue("minor", "dialogue", "stilted conversation")

        # Rewrite
        ch.mark_rewrite("fix pacing and dialogue")
        assert ch.status == ChapterStatus.REWRITING
        ch.status = ChapterStatus.DRAFT  # reset for re-review

        # Second review — clean
        ch.quality_report = QualityReport(
            overall_score=8.5,
            scores={"plot_consistency": 9.0, "character_consistency": 8.0,
                     "pacing": 7.5, "prose_quality": 8.5, "dialogue": 8.0,
                     "world_consistency": 9.0},
            issues=[],
            requires_rewrite=False,
            reviewer_notes="Good chapter overall",
        )
        assert ch.quality_report.overall_score == 8.5
        assert not ch.quality_report.requires_rewrite

        # Approve
        ch.status = ChapterStatus.APPROVED
        assert ch.is_approved()


# =====================================================================
# Integration tests (cross-model)
# =====================================================================

class TestIntegration:
    """Test interactions between models (e.g. Novel with Chapters)."""

    def test_novel_with_chapters_progression(self):
        """Simulate a simple novel pipeline."""
        novel = Novel(
            title="Integration Test",
            genre=NovelGenre.FANTASY,
            target_chapters=5,
            target_word_count=25000,
        )

        chapters: list[Chapter] = []
        for i in range(1, 6):
            ch = Chapter(
                chapter_number=i,
                title=f"Chapter {i}",
                content=f"Content of chapter {i}..." * 200,
                word_count=5000,
                summary=ChapterSummary(
                    one_line=f"Summary of chapter {i}",
                    key_events=[f"event_{i}a", f"event_{i}b"],
                ),
            )
            chapters.append(ch)
            novel.current_chapter = i

        assert novel.current_chapter == 5
        assert novel.progress_percent == 100.0
        assert len(chapters) == 5

    def test_full_novel_data_complex(self):
        """Create a comprehensive novel with world, characters, chapters."""
        novel = Novel(
            title="天元战记",
            author="Test Author",
            genre=NovelGenre.XIANXIA,
            target_chapters=3,
            target_word_count=15000,
        )

        world = World(
            world_name="天元大陆",
            world_type="xianxia",
            magic_system=MagicSystem(
                system_type=MagicSystemType.HARD,
                name="修仙体系",
                levels=["练气", "筑基", "金丹"],
            ),
            locations=[Location(location_id="cloud_city", name="云海城")],
            factions=[Faction(faction_id="sword_sect", name="剑宗")],
        )

        hero = Character(
            character_id="lin_feng",
            name="林风",
            role_type=RoleType.PROTAGONIST,
            importance=ImportanceLevel.PRIMARY,
            personality="坚毅果敢，重情重义",
            motivation="成为最强剑仙，守护重要之人",
        )
        hero.record_state(chapter_number=0, emotional_state="期待", location="新手村")

        villain = Character(
            character_id="shadow_king",
            name="暗影王",
            role_type=RoleType.ANTAGONIST,
            importance=ImportanceLevel.PRIMARY,
            personality="冷酷无情，追求绝对力量",
        )

        # Chapter 1
        ch1 = Chapter(
            chapter_number=1,
            title="觉醒之日",
            content="第一章内容..." * 150,
            word_count=5000,
            summary=ChapterSummary(
                one_line="林风觉醒剑魂",
                key_events=["觉醒", "遇敌", "初胜"],
                tone="epic",
            ),
            character_appearances=[
                CharacterAppearance(character_id="lin_feng", scene_count=5),
            ],
            clue_references=[
                ClueReference(clue_id="clue_001", action="introduced",
                              description="神秘的黑色剑印"),
            ],
        )

        # Serialize everything
        novel_json = novel.model_dump_json()
        world_json = world.model_dump_json()
        hero_json = hero.model_dump_json()
        ch1_json = ch1.model_dump_json()

        # Deserialize
        novel_r = Novel.model_validate_json(novel_json)
        world_r = World.model_validate_json(world_json)
        hero_r = Character.model_validate_json(hero_json)
        ch1_r = Chapter.model_validate_json(ch1_json)

        assert novel_r.title == "天元战记"
        assert world_r.world_name == "天元大陆"
        assert hero_r.name == "林风"
        assert ch1_r.chapter_number == 1
        assert ch1_r.character_appearances[0].character_id == "lin_feng"
