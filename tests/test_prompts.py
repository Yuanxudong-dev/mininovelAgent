"""
Unit tests for prompt templates (Phase 4.8).

Tests:
    - All 8 system prompts are non-empty strings
    - All 7 prompt builders produce valid prompts with expected content
    - Context injection helper assembles the right bundle
    - Edge cases: missing optional fields, empty inputs
"""

from __future__ import annotations

import json

import pytest

from src.agent.prompts import (
    SYSTEM_PROMPT_ANALYST,
    SYSTEM_PROMPT_CHARACTER_DESIGNER,
    SYSTEM_PROMPT_NOVELIST,
    SYSTEM_PROMPT_PLOTTER,
    SYSTEM_PROMPT_REVIEWER,
    SYSTEM_PROMPT_SUMMARIZER,
    SYSTEM_PROMPT_WORLD_BUILDER,
    build_chapter_summary_prompt,
    build_chapter_writing_prompt,
    build_character_design_prompt,
    build_context_injection,
    build_plot_outline_prompt,
    build_quality_review_prompt,
    build_requirement_analysis_prompt,
    build_world_building_prompt,
    _safe_json_snippet,
    _compact_world_for_prompt,
    _compact_characters_for_prompt,
)


# ======================================================================
# System prompts
# ======================================================================


class TestSystemPrompts:
    def test_novelist_prompt_non_empty(self):
        assert len(SYSTEM_PROMPT_NOVELIST) > 200
        assert "novelist" in SYSTEM_PROMPT_NOVELIST.lower()
        assert "out of character" in SYSTEM_PROMPT_NOVELIST.lower()

    def test_analyst_prompt_non_empty(self):
        assert len(SYSTEM_PROMPT_ANALYST) > 50

    def test_world_builder_prompt_non_empty(self):
        assert len(SYSTEM_PROMPT_WORLD_BUILDER) > 50

    def test_character_designer_prompt_non_empty(self):
        assert len(SYSTEM_PROMPT_CHARACTER_DESIGNER) > 50

    def test_plotter_prompt_non_empty(self):
        assert len(SYSTEM_PROMPT_PLOTTER) > 50

    def test_reviewer_prompt_non_empty(self):
        assert len(SYSTEM_PROMPT_REVIEWER) > 50

    def test_summarizer_prompt_non_empty(self):
        assert len(SYSTEM_PROMPT_SUMMARIZER) > 50
        assert "JSON" in SYSTEM_PROMPT_SUMMARIZER


# ======================================================================
# Requirement analysis prompt
# ======================================================================


class TestRequirementAnalysisPrompt:
    def test_basic_prompt(self):
        prompt = build_requirement_analysis_prompt(
            "我想要一本修仙小说，主角从废柴逆袭",
            language="Chinese",
        )
        assert "修仙" in prompt
        assert "Chinese" in prompt
        assert "genre" in prompt
        assert "JSON" in prompt

    def test_prompt_contains_expected_json_structure(self):
        prompt = build_requirement_analysis_prompt("test input")
        assert "target_words" in prompt
        assert "target_chapters" in prompt
        assert "core_themes" in prompt
        assert "protagonist_hint" in prompt

    def test_prompt_with_english(self):
        prompt = build_requirement_analysis_prompt(
            "I want a sci-fi thriller", language="English"
        )
        assert "English" in prompt
        assert "sci-fi" in prompt.lower()


# ======================================================================
# World building prompt
# ======================================================================


class TestWorldBuildingPrompt:
    def test_basic_prompt(self):
        reqs = {
            "genre": "xianxia",
            "setting_hint": "东方玄幻世界",
            "core_themes": ["逆天改命", "修炼"],
        }
        prompt = build_world_building_prompt(reqs)
        assert "xianxia" in prompt
        assert "world_name" in prompt
        assert "magic_system" in prompt
        assert "JSON" in prompt

    def test_prompt_includes_input_requirements(self):
        reqs = {"genre": "fantasy", "tone": "dark and gritty"}
        prompt = build_world_building_prompt(reqs)
        assert "fantasy" in prompt
        assert "dark and gritty" in prompt


# ======================================================================
# Character design prompt
# ======================================================================


class TestCharacterDesignPrompt:
    def test_basic_prompt(self):
        reqs = {"genre": "xianxia", "protagonist_hint": "废柴少年"}
        world = {"world_name": "天元大陆", "tagline": "灵气复苏的时代"}

        prompt = build_character_design_prompt(reqs, world)
        assert "天元大陆" in prompt
        assert "protagonist" in prompt
        assert "antagonist" in prompt
        assert "JSON" in prompt

    def test_min_max_characters(self):
        reqs = {"genre": "romance"}
        world = {"world_name": "Modern City"}

        prompt = build_character_design_prompt(
            reqs, world, min_characters=2, max_characters=5
        )
        assert "2-5 characters" in prompt


# ======================================================================
# Plot outline prompt
# ======================================================================


class TestPlotOutlinePrompt:
    def test_basic_prompt(self):
        reqs = {"genre": "fantasy", "target_chapters": 30}
        world = {"world_name": "Eldoria"}
        chars = [
            {"character_id": "hero", "name": "Aric", "role_type": "protagonist"},
            {"character_id": "villain", "name": "Morgoth", "role_type": "antagonist"},
        ]

        prompt = build_plot_outline_prompt(reqs, world, chars)
        assert "Eldoria" in prompt
        assert "Aric" in prompt
        assert "Morgoth" in prompt
        assert "three_act_structure" in prompt
        assert "clues_introduced" in prompt


# ======================================================================
# Chapter writing prompt
# ======================================================================


class TestChapterWritingPrompt:
    def test_basic_prompt(self):
        outline = {
            "chapter_number": 3,
            "title": "The Dark Forest",
            "synopsis": "The hero enters the forbidden forest.",
            "key_events": ["enter forest", "meet spirit", "find clue"],
            "pov_character": "hero",
            "tone": "dark",
            "chapter_goal": "introduce the spirit guide",
        }

        prompt = build_chapter_writing_prompt(outline)
        assert "Chapter 3" in prompt
        assert "The Dark Forest" in prompt
        assert "enter forest" in prompt
        assert "Writing Instructions" in prompt

    def test_with_all_context_injected(self):
        outline = {"chapter_number": 5, "title": "Revelation", "synopsis": "..."}

        prompt = build_chapter_writing_prompt(
            outline,
            world_context="World: Test World | Tech: medieval",
            character_context="[Hero] (protagonist): brave | State: scared",
            previous_summaries="Ch3: Hero found clue\nCh4: Hero trained",
            unresolved_clues="- [high] clue_001: mysterious key",
            writing_style="Third-person limited, cinematic prose",
            target_words=3000,
            language="English",
        )
        assert "World: Test World" in prompt
        assert "[Hero] (protagonist)" in prompt
        assert "Ch3: Hero found clue" in prompt
        assert "clue_001" in prompt
        assert "Third-person limited" in prompt
        assert "3000 words" in prompt

    def test_minimal_prompt_no_optionals(self):
        outline = {"chapter_number": 1}
        prompt = build_chapter_writing_prompt(outline)
        assert "Chapter 1" in prompt
        # Optional sections should NOT appear
        assert "World Context" not in prompt
        assert "Character Status" not in prompt
        assert "Previous Chapters" not in prompt
        assert "Unresolved Clues" not in prompt


# ======================================================================
# Chapter summary prompt
# ======================================================================


class TestChapterSummaryPrompt:
    def test_basic_prompt(self):
        prompt = build_chapter_summary_prompt(
            "The hero walked into the village. It was quiet...",
            chapter_number=1,
            chapter_title="Arrival",
        )
        assert "Chapter 1" in prompt
        assert "Arrival" in prompt
        assert "one_line" in prompt
        assert "one_paragraph" in prompt
        assert "character_state_changes" in prompt
        assert "new_clues" in prompt
        assert "resolved_clues" in prompt

    def test_prompt_with_characters_and_clues(self):
        chars = [
            {"name": "Hero", "character_id": "hero"},
            {"name": "Mentor", "character_id": "mentor"},
        ]
        clues = [
            {"clue_id": "clue_001"},
            {"clue_id": "clue_002"},
        ]
        prompt = build_chapter_summary_prompt(
            "Content...", 3, "Test", characters=chars, existing_clues=clues
        )
        assert "Hero" in prompt
        assert "Mentor" in prompt
        assert "clue_001" in prompt
        assert "clue_002" in prompt


# ======================================================================
# Quality review prompt
# ======================================================================


class TestQualityReviewPrompt:
    def test_basic_prompt(self):
        prompt = build_quality_review_prompt(
            "Chapter content here...", chapter_number=2
        )
        assert "Chapter 2" in prompt
        assert "plot_consistency" in prompt
        assert "character_consistency" in prompt
        assert "pacing" in prompt
        assert "requires_rewrite" in prompt
        assert "overall_score" in prompt

    def test_prompt_with_all_contexts(self):
        prompt = build_quality_review_prompt(
            "Chapter content...",
            chapter_number=4,
            chapter_outline={"key_events": ["event1"], "synopsis": "Hero fights"},
            character_context="[Hero]: brave",
            world_context="World: Test",
            previous_summaries="Ch2: setup\nCh3: conflict",
        )
        assert "event1" in prompt
        assert "[Hero]: brave" in prompt
        assert "World: Test" in prompt
        assert "Ch2: setup" in prompt

    def test_minimal_prompt(self):
        prompt = build_quality_review_prompt(
            "Short chapter.", chapter_number=1
        )
        assert "Chapter 1" in prompt
        # Optional contexts should not appear
        assert "Original Outline" not in prompt
        assert "Character Reference" not in prompt


# ======================================================================
# Context injection helper
# ======================================================================


class TestContextInjection:
    def test_empty_input(self):
        result = build_context_injection()
        assert result == {}

    def test_world_only(self):
        world = {"world_name": "Test World", "tagline": "A test"}
        result = build_context_injection(world=world)
        assert "world_context" in result
        assert "Test World" in result["world_context"]

    def test_characters_with_filter(self):
        chars = [
            {"character_id": "hero", "name": "Hero", "personality": "brave",
             "motivation": "save world", "role_type": "protagonist",
             "current_state": {"emotional_state": "scared", "location": "cave"}},
            {"character_id": "sidekick", "name": "Sidekick", "personality": "loyal",
             "motivation": "help", "role_type": "sidekick",
             "current_state": {}},
        ]
        result = build_context_injection(
            characters=chars,
            current_chapter_characters=["hero"],
        )
        assert "character_context" in result
        assert "Hero" in result["character_context"]
        assert "brave" in result["character_context"]
        assert "scared" in result["character_context"]
        # Sidekick should be filtered out
        assert "Sidekick" not in result["character_context"]

    def test_previous_summaries_last_3(self):
        summaries = [
            {"chapter_number": 1, "one_line": "Start", "key_events": ["a"]},
            {"chapter_number": 2, "one_line": "Middle", "key_events": ["b"]},
            {"chapter_number": 3, "one_line": "Build", "key_events": ["c"]},
            {"chapter_number": 4, "one_line": "Climax", "key_events": ["d"]},
        ]
        result = build_context_injection(previous_chapter_summaries=summaries)
        assert "previous_summaries" in result
        # Should only contain last 3
        assert "Start" not in result["previous_summaries"]
        assert "Middle" in result["previous_summaries"]
        assert "Build" in result["previous_summaries"]
        assert "Climax" in result["previous_summaries"]

    def test_unresolved_clues(self):
        clues = [
            {"clue_id": "c1", "description": "mystery key", "importance": "high"},
            {"clue_id": "c2", "description": "hidden door", "importance": "medium"},
        ]
        result = build_context_injection(unresolved_clues=clues)
        assert "unresolved_clues" in result
        assert "c1" in result["unresolved_clues"]
        assert "mystery key" in result["unresolved_clues"]

    def test_full_bundle(self):
        world = {"world_name": "Full World"}
        chars = [
            {"character_id": "p1", "name": "Prot", "personality": "brave",
             "motivation": "win", "role_type": "protagonist",
             "current_state": {"emotional_state": "hopeful"}},
        ]
        summaries = [{"chapter_number": 1, "one_line": "Beginning", "key_events": []}]
        clues = [{"clue_id": "c1", "description": "test", "importance": "low"}]

        result = build_context_injection(
            world=world,
            characters=chars,
            current_chapter_characters=["p1"],
            previous_chapter_summaries=summaries,
            unresolved_clues=clues,
        )
        assert "world_context" in result
        assert "character_context" in result
        assert "previous_summaries" in result
        assert "unresolved_clues" in result


# ======================================================================
# Helper utilities
# ======================================================================


class TestSafeJsonSnippet:
    def test_normal_dict(self):
        result = _safe_json_snippet({"a": 1, "b": "hello"})
        parsed = json.loads(result)
        assert parsed["a"] == 1

    def test_long_string_truncation(self):
        result = _safe_json_snippet({"text": "x" * 3000})
        parsed = json.loads(result)
        assert len(parsed["text"]) <= 2100  # 2000 + "..."
        assert parsed["text"].endswith("...")

    def test_nested_dicts(self):
        result = _safe_json_snippet(
            {"a": {"b": {"c": {"d": {"e": {"f": {"g": {"h": "deep"}}}}}}}}
        )
        # Should not raise
        assert "..." in result


class TestCompactWorld:
    def test_full_world(self):
        world = {
            "world_name": "Test",
            "tagline": "A test world",
            "description": "A very detailed description",
            "rules": ["Rule 1", "Rule 2"],
            "magic_system": {"name": "Magic"},
            "technology_level": "medieval",
        }
        result = _compact_world_for_prompt(world)
        assert "Test" in result
        assert "A test world" in result
        assert "Magic" in result
        assert "medieval" in result

    def test_minimal_world(self):
        result = _compact_world_for_prompt({})
        assert "Unknown" in result


class TestCompactCharacters:
    def test_multiple_characters(self):
        chars = [
            {"character_id": "a", "name": "Alpha", "role_type": "protagonist",
             "personality": "brave and bold", "motivation": "save the world"},
            {"character_id": "b", "name": "Beta", "role_type": "antagonist",
             "personality": "cunning", "motivation": "power"},
        ]
        result = _compact_characters_for_prompt(chars)
        assert "Alpha" in result
        assert "protagonist" in result
        assert "Beta" in result
        assert "antagonist" in result

    def test_empty_list(self):
        assert _compact_characters_for_prompt([]) == ""
