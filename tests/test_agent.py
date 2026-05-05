"""
Unit tests for NovelAgent (src/agent/novel_agent.py).

Covers:
  - extract_json() standalone function
  - NovelAgent instantiation, config merging, state initialisation
  - All 5 pipeline phases (with mocked API client)
  - Quality review retry loop
  - Clue and character-state tracking
  - Checkpoint persistence
  - Cost tracking
  - End-to-end run() integration
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import MagicMock, patch, ANY

import pytest

from src.agent.novel_agent import NovelAgent, extract_json, _to_json_str
from src.models.novel import Novel, NovelStatus, Volume
from src.models.chapter import Chapter, ChapterStatus
from src.services.api_client import ClaudeClient, GenerationResult, TokenUsage
from src.services.file_service import FileService

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_client():
    """Return a MagicMock whose generate() returns a GenerationResult."""
    client = MagicMock(spec=ClaudeClient)
    # Convenience: set default return
    client.generate.return_value = GenerationResult(
        text='{"ok": true}',
        model="claude-sonnet",
        usage=TokenUsage(input_tokens=100, output_tokens=50),
        stop_reason="end_turn",
        latency_ms=500,
    )
    client.generate_chapter.return_value = GenerationResult(
        text="Chapter content here.",
        model="claude-sonnet",
        usage=TokenUsage(input_tokens=200, output_tokens=300),
        stop_reason="end_turn",
        latency_ms=800,
    )
    return client


@pytest.fixture
def mock_file_service(tmp_path):
    """Return a MagicMock for FileService that writes to tmp_path."""
    fs = MagicMock(spec=FileService)
    fs._root = tmp_path / "output"
    fs._root.mkdir(parents=True, exist_ok=True)
    # Delegate save_chapter to a real method for easy inspection
    def _save_chapter(novel, chapter):
        path = fs._root / "chapters" / f"chapter_{chapter.chapter_number:03d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(chapter.model_dump_json(indent=2), encoding="utf-8")
        return path

    def _export_full_novel(novel):
        path = fs._root / "export" / f"{novel.title}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {novel.title}\n\nFULL NOVEL\n", encoding="utf-8")
        return path

    fs.save_chapter.side_effect = _save_chapter
    fs.export_full_novel.side_effect = _export_full_novel
    return fs


@pytest.fixture
def base_novel():
    """Return a minimal Novel for testing."""
    return Novel(title="Test Novel", genre="fantasy")


@pytest.fixture
def agent(base_novel, mock_client, mock_file_service):
    """Return a fully initialised NovelAgent."""
    return NovelAgent(
        novel=base_novel,
        client=mock_client,
        file_service=mock_file_service,
    )


# ===================================================================
# extract_json() standalone
# ===================================================================


class TestExtractJson:
    """Tests for the extract_json() helper."""

    def test_plain_json(self):
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_json_with_fence(self):
        text = '```json\n{"b": 2}\n```'
        assert extract_json(text) == {"b": 2}

    def test_json_with_generic_fence(self):
        text = '```\n{"c": 3}\n```'
        assert extract_json(text) == {"c": 3}

    def test_whitespace_robust(self):
        text = '\n  \n  {"x": "y"}  \n'
        assert extract_json(text) == {"x": "y"}

    def test_raises_on_empty(self):
        with pytest.raises(ValueError, match="Empty response"):
            extract_json("")

    def test_raises_on_non_json(self):
        with pytest.raises(ValueError):
            extract_json("not json at all")

    def test_nested_complex(self):
        payload = {
            "name": "test",
            "items": [1, 2, 3],
            "nested": {"deep": True},
        }
        text = json.dumps(payload)
        assert extract_json(text) == payload

    def test_prefers_fenced_block(self):
        # Text outside fence should be ignored
        text = 'Prefix\n```json\n{"real": 1}\n```\nSuffix {"fake": 2}'
        assert extract_json(text) == {"real": 1}


# ===================================================================
# NovelAgent — initialisation
# ===================================================================


class TestNovelAgentInit:

    def test_instantiation(self, base_novel, mock_client, mock_file_service):
        agent = NovelAgent(base_novel, mock_client, mock_file_service)
        assert agent.novel is base_novel
        assert agent.client is mock_client
        assert agent.fs is mock_file_service
        assert agent.requirements == {}
        assert agent.characters == []
        assert agent.chapter_summaries == []
        assert agent.unresolved_clues == []
        assert agent.total_cost_usd == 0.0

    def test_config_merging(self, base_novel, mock_client, mock_file_service):
        custom = {"quality": {"min_accept_score": 9, "temperature_creative": 0.5}}
        agent = NovelAgent(base_novel, mock_client, mock_file_service, config=custom)
        assert agent.cfg["quality"]["min_accept_score"] == 9
        assert agent.cfg["quality"]["temperature_creative"] == 0.5
        # Defaults preserved
        assert agent.cfg["quality"]["max_rewrite_attempts"] == 3

    def test_empty_config_uses_defaults(self, base_novel, mock_client, mock_file_service):
        agent = NovelAgent(base_novel, mock_client, mock_file_service, config={})
        assert agent.cfg["quality"]["min_accept_score"] == 7


# ===================================================================
# Phase 1 — Requirements Analysis
# ===================================================================


class TestRequirementsAnalysis:

    def test_analyze_returns_dict(self, agent, mock_client):
        mock_client.generate.return_value = GenerationResult(
            text=json.dumps({
                "title": "Starfall",
                "genre": "sci-fi",
                "target_chapters": 10,
                "target_word_count": 15000,
                "style": "third-person cinematic",
                "premise": "A dying star holds the key.",
                "themes": ["sacrifice", "hope"],
                "audience": "adult",
            }),
            model="claude-sonnet",
            usage=TokenUsage(input_tokens=80, output_tokens=60),
            stop_reason="end_turn",
            latency_ms=400,
        )
        reqs = agent._analyze_requirements("Write a sci-fi story about a dying star")
        assert reqs["title"] == "Starfall"
        assert reqs["target_chapters"] == 10

    def test_apply_requirements_updates_novel(self, agent):
        agent.requirements = {
            "title": "New Title",
            "genre": "mystery",
            "target_chapters": 8,
            "target_word_count": 12000,
            "style": "noir first-person",
        }
        agent._apply_requirements_to_novel()
        assert agent.novel.title == "New Title"
        assert agent.novel.genre == "mystery"
        assert agent.novel.target_chapters == 8
        assert agent.novel.target_word_count == 12000
        assert agent.novel.style == "noir first-person"

    def test_apply_empty_requirements_is_noop(self, agent):
        original_title = agent.novel.title
        agent._apply_requirements_to_novel()
        assert agent.novel.title == original_title


# ===================================================================
# Phase 2 — World Building
# ===================================================================


class TestWorldBuilding:

    def test_build_world_returns_dict(self, agent, mock_client):
        world_json = {
            "world_name": "Eldoria",
            "description": "A realm of fractured time.",
            "locations": [{"name": "Clockwork City"}],
            "factions": [],
            "magic_system": {"type": "soft", "description": "Time magic"},
            "technology_level": "steampunk",
        }
        mock_client.generate.return_value = GenerationResult(
            text=json.dumps(world_json),
            model="claude-sonnet",
            usage=TokenUsage(input_tokens=120, output_tokens=100),
            stop_reason="end_turn",
            latency_ms=600,
        )
        world = agent._build_world({"genre": "fantasy"})
        assert world["world_name"] == "Eldoria"

    def test_build_world_tracks_cost(self, agent, mock_client):
        world_json = '{"world_name":"test","locations":[],"factions":[]}'
        mock_client.generate.return_value = GenerationResult(
            text=world_json,
            model="claude-sonnet",
            usage=TokenUsage(input_tokens=50, output_tokens=20),
            stop_reason="end_turn",
            latency_ms=300,
        )
        agent._build_world({})
        assert agent.total_cost_usd > 0


# ===================================================================
# Phase 3 — Character Design
# ===================================================================


class TestCharacterDesign:

    def test_design_returns_list(self, agent, mock_client):
        chars_json = {
            "characters": [
                {"character_id": "hero_1", "name": "Kael", "role_type": "protagonist"},
                {"character_id": "ant_1", "name": "Morgoth", "role_type": "antagonist"},
            ]
        }
        mock_client.generate.return_value = GenerationResult(
            text=json.dumps(chars_json),
            model="claude-sonnet",
            usage=TokenUsage(input_tokens=100, output_tokens=90),
            stop_reason="end_turn",
            latency_ms=500,
        )
        chars = agent._design_characters({}, {})
        assert len(chars) == 2
        assert chars[0]["character_id"] == "hero_1"

    def test_design_unwraps_list_directly(self, agent, mock_client):
        mock_client.generate.return_value = GenerationResult(
            text=json.dumps([{"character_id": "lone", "name": "Solo"}]),
            model="claude-sonnet",
            usage=TokenUsage(input_tokens=50, output_tokens=30),
            stop_reason="end_turn",
            latency_ms=200,
        )
        chars = agent._design_characters({}, {})
        assert len(chars) == 1
        assert chars[0]["name"] == "Solo"


# ===================================================================
# Phase 4 — Plot Outline
# ===================================================================


class TestPlotOutline:

    def test_plan_outline_returns_dict(self, agent, mock_client):
        outline_json = {
            "three_act_structure": {},
            "chapters": [
                {"title": "The Beginning", "goal": "Introduce hero"},
                {"title": "The End", "goal": "Climax"},
            ],
            "unresolved_clues": [{"id": "clue_1", "description": "Mystery box"}],
        }
        mock_client.generate.return_value = GenerationResult(
            text=json.dumps(outline_json),
            model="claude-sonnet",
            usage=TokenUsage(input_tokens=200, output_tokens=180),
            stop_reason="end_turn",
            latency_ms=700,
        )
        outline = agent._plan_outline({}, {}, [])
        assert len(outline["chapters"]) == 2
        assert len(agent.unresolved_clues) == 1
        assert agent.unresolved_clues[0]["id"] == "clue_1"


# ===================================================================
# Phase 5 — Chapter Writing with Review Loop
# ===================================================================


class TestChapterWriting:

    def test_write_chapter_happy_path(self, agent, mock_client):
        # Chapter content response
        mock_client.generate_chapter.return_value = GenerationResult(
            text="It was a dark and stormy night...",
            model="claude-sonnet",
            usage=TokenUsage(input_tokens=300, output_tokens=500),
            stop_reason="end_turn",
            latency_ms=900,
        )
        # Quality review response (passes)
        mock_client.generate.return_value = GenerationResult(
            text=json.dumps({"overall_score": 8.5, "issue_tags": []}),
            model="claude-haiku",
            usage=TokenUsage(input_tokens=100, output_tokens=40),
            stop_reason="end_turn",
            latency_ms=300,
        )

        plan = {"title": "Prologue", "goal": "Set the mood"}
        context = {
            "chapter_number": 1,
            "chapter_title": "Prologue",
            "chapter_goal": "Set the mood",
            "target_word_count": 1000,
            "world": {},
            "characters": [],
            "previous_summaries": [],
            "unresolved_clues": [],
            "style": "atmospheric",
            "genre": "horror",
        }
        content = agent._write_chapter_with_review(1, plan, context)
        assert "dark and stormy" in content

    def test_write_chapter_retry_on_bad_review(self, agent, mock_client):
        # First write
        chapter_ok = GenerationResult(
            text="Good version",
            model="claude-sonnet",
            usage=TokenUsage(input_tokens=300, output_tokens=500),
            stop_reason="end_turn",
            latency_ms=900,
        )

        # Review fails (score 5)
        review_fail = GenerationResult(
            text=json.dumps({"overall_score": 5.0, "issue_tags": ["pacing"]}),
            model="claude-haiku",
            usage=TokenUsage(input_tokens=100, output_tokens=40),
            stop_reason="end_turn",
            latency_ms=300,
        )

        # Review passes (score 8)
        review_pass = GenerationResult(
            text=json.dumps({"overall_score": 8.0, "issue_tags": []}),
            model="claude-haiku",
            usage=TokenUsage(input_tokens=100, output_tokens=40),
            stop_reason="end_turn",
            latency_ms=300,
        )

        # Sequence: write → fail review → rewrite → pass review
        mock_client.generate_chapter.side_effect = [chapter_ok, chapter_ok]
        mock_client.generate.side_effect = [review_fail, review_pass]

        content = agent._write_chapter_with_review(1, {"title": "Test"}, {"chapter_number": 1})
        assert content == "Good version"
        assert mock_client.generate_chapter.call_count == 2
        assert mock_client.generate.call_count == 2

    def test_write_chapter_keeps_best_on_exhausted_retries(self, agent, mock_client):
        """When all retries fail quality check, keep the highest-scored version."""
        chapter_best = GenerationResult(
            text="Best version (score 6.5)",
            model="claude-sonnet",
            usage=TokenUsage(input_tokens=300, output_tokens=500),
            stop_reason="end_turn",
            latency_ms=900,
        )
        chapter_worse = GenerationResult(
            text="Worse version (score 4)",
            model="claude-sonnet",
            usage=TokenUsage(input_tokens=300, output_tokens=500),
            stop_reason="end_turn",
            latency_ms=900,
        )

        review_best = GenerationResult(
            text=json.dumps({"overall_score": 6.5}),
            model="claude-haiku",
            usage=TokenUsage(input_tokens=100, output_tokens=40),
            stop_reason="end_turn",
            latency_ms=300,
        )
        review_worse = GenerationResult(
            text=json.dumps({"overall_score": 4.0}),
            model="claude-haiku",
            usage=TokenUsage(input_tokens=100, output_tokens=40),
            stop_reason="end_turn",
            latency_ms=300,
        )
        review_worse2 = GenerationResult(
            text=json.dumps({"overall_score": 4.5}),
            model="claude-haiku",
            usage=TokenUsage(input_tokens=100, output_tokens=40),
            stop_reason="end_turn",
            latency_ms=300,
        )

        # 3 attempts, all fail
        mock_client.generate_chapter.side_effect = [chapter_best, chapter_worse, chapter_worse]
        mock_client.generate.side_effect = [review_best, review_worse, review_worse2]

        content = agent._write_chapter_with_review(1, {"title": "Test"}, {"chapter_number": 1})
        # Should keep best version (score 6.5)
        assert "Best version" in content

    def test_write_all_chapters_integration(self, agent, mock_client, mock_file_service):
        """Simulate writing 2 chapters end-to-end."""
        # Phase 1-4: set up state
        agent.requirements = {"title": "Test", "genre": "fantasy", "target_chapters": 2, "target_word_count": 2000}
        agent.world = {"world_name": "TestWorld", "locations": []}
        agent.characters = [{"character_id": "hero", "name": "Aria"}]
        agent.outline = {
            "chapters": [
                {"title": "Ch1", "goal": "Opening"},
                {"title": "Ch2", "goal": "Closing"},
            ]
        }
        agent.novel.target_chapters = 2
        agent.novel.target_word_count = 2000

        # Mock: chapter writing (success)
        mock_client.generate_chapter.return_value = GenerationResult(
            text="Chapter text here.",
            model="claude-sonnet",
            usage=TokenUsage(input_tokens=200, output_tokens=300),
            stop_reason="end_turn",
            latency_ms=800,
        )
        # Mock: quality review (pass)
        mock_client.generate.return_value = GenerationResult(
            text=json.dumps({"overall_score": 8.0}),
            model="claude-haiku",
            usage=TokenUsage(input_tokens=80, output_tokens=30),
            stop_reason="end_turn",
            latency_ms=200,
        )

        plans = [
            {"title": "Ch1", "goal": "Opening"},
            {"title": "Ch2", "goal": "Closing"},
        ]
        agent._write_all_chapters(plans)

        # Check chapters were created
        assert len(agent.chapters) == 2
        assert agent.novel.current_chapter == 2
        assert len(agent.chapter_summaries) == 2

    def test_write_all_chapters_empty_plans(self, agent):
        """Should be a no-op with a warning."""
        agent._write_all_chapters([])
        assert agent.novel.volumes == []  # No volume created


# ===================================================================
# Phase 6 — Chapter Summary
# ===================================================================


class TestChapterSummary:

    def test_summarize_returns_dict(self, agent, mock_client):
        summary_json = {
            "chapter_number": 3,
            "one_line": "The hero discovers the truth.",
            "one_paragraph": "Longer summary here...",
            "key_events": ["event_1"],
            "character_state_changes": {"hero": "enlightened"},
            "new_clues": ["clue_x"],
            "resolved_clues": ["clue_y"],
        }
        mock_client.generate.return_value = GenerationResult(
            text=json.dumps(summary_json),
            model="claude-haiku",
            usage=TokenUsage(input_tokens=100, output_tokens=60),
            stop_reason="end_turn",
            latency_ms=250,
        )
        summary = agent._summarize_chapter("content", 3)
        assert summary["chapter_number"] == 3
        assert summary["one_line"] == "The hero discovers the truth."


# ===================================================================
# Phase 7 — Quality Review
# ===================================================================


class TestQualityReview:

    def test_review_returns_dict(self, agent, mock_client):
        review_json = {
            "overall_score": 7.5,
            "category_scores": {
                "plot_logic": 8,
                "style_consistency": 7,
                "character_voice": 7,
                "pacing": 8,
            },
            "issue_tags": [],
        }
        mock_client.generate.return_value = GenerationResult(
            text=json.dumps(review_json),
            model="claude-haiku",
            usage=TokenUsage(input_tokens=80, output_tokens=50),
            stop_reason="end_turn",
            latency_ms=200,
        )
        review = agent._review_chapter("text", 1, {"chapter_number": 1})
        assert review["overall_score"] == 7.5


# ===================================================================
# State management — Clues & Characters
# ===================================================================


class TestStateManagement:

    def test_update_clues_adds_and_removes(self, agent):
        agent.unresolved_clues = [
            {"id": "a", "status": "active"},
            {"id": "b", "status": "active"},
        ]
        agent._update_clues(new_ids=["c"], resolved_ids=["a"])
        ids = {c["id"] for c in agent.unresolved_clues}
        assert ids == {"b", "c"}

    def test_update_clues_no_duplicates(self, agent):
        agent.unresolved_clues = [{"id": "x", "status": "active"}]
        agent._update_clues(new_ids=["x"], resolved_ids=[])
        assert len(agent.unresolved_clues) == 1

    def test_update_character_states(self, agent):
        agent.characters = [
            {"character_id": "hero", "name": "Aria", "current_state": {"description": "confused"}}
        ]
        changes = {"hero": "emboldened"}
        agent._update_character_states(changes)
        assert agent.characters[0]["current_state"]["description"] == "emboldened"
        assert len(agent.characters[0]["state_history"]) == 1
        assert agent.characters[0]["state_history"][0]["description"] == "confused"

    def test_update_character_states_empty(self, agent):
        agent.characters = [{"character_id": "x", "current_state": {}}]
        agent._update_character_states({})
        assert "state_history" not in agent.characters[0]


# ===================================================================
# Checkpoints
# ===================================================================


class TestCheckpoints:

    def test_save_checkpoint_writes_file(self, agent, tmp_path):
        agent.cfg["checkpoints"]["dir"] = str(tmp_path / "ckpts")
        agent.cfg["checkpoints"]["enabled"] = True
        agent.requirements = {"title": "Test"}
        agent._save_checkpoint("test_ckpt")
        path = tmp_path / "ckpts" / "test_ckpt.json"
        assert path.exists()
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["requirements"] == {"title": "Test"}

    def test_checkpoint_disabled_does_nothing(self, agent, tmp_path):
        agent.cfg["checkpoints"]["enabled"] = False
        agent.cfg["checkpoints"]["dir"] = str(tmp_path / "no_ckpts")
        agent._save_checkpoint("should_not_exist")
        assert not (tmp_path / "no_ckpts").exists()


# ===================================================================
# Cost tracking
# ===================================================================


class TestCostTracking:

    def test_track_cost_accumulates(self, agent):
        result = GenerationResult(
            text="ok",
            model="claude",
            usage=TokenUsage(input_tokens=500, output_tokens=200),
            stop_reason="end_turn",
            latency_ms=100,
        )
        agent._track_cost(result)
        assert agent.total_cost_usd > 0
        first = agent.total_cost_usd
        agent._track_cost(result)
        assert agent.total_cost_usd == pytest.approx(first * 2)

    def test_track_cost_handles_none_usage(self, agent):
        result = GenerationResult(
            text="ok",
            model="claude",
            usage=None,
            stop_reason="end_turn",
            latency_ms=100,
        )
        agent._track_cost(result)
        assert agent.total_cost_usd == 0.0


# ===================================================================
# Full Pipeline Integration
# ===================================================================


class TestFullPipeline:

    def test_run_complete_pipeline(self, agent, mock_client):
        """End-to-end test with all phases mocked."""
        # Track the calls to build responses dynamically
        call_count = [0]

        def generate_side_effect(prompt, **kwargs):
            call_count[0] += 1
            c = call_count[0]
            # Phase 1: requirements
            if "Extract the structured" in (prompt or ""):
                return GenerationResult(
                    text=json.dumps({
                        "title": "The Final Test",
                        "genre": "mystery",
                        "target_chapters": 3,
                        "target_word_count": 3000,
                        "style": "noir",
                        "premise": "A detective's last case.",
                        "themes": ["justice"],
                        "audience": "adult",
                    }),
                    model="claude-sonnet",
                    usage=TokenUsage(input_tokens=50, output_tokens=40),
                    stop_reason="end_turn",
                    latency_ms=200,
                )
            # Phase 2: world
            if c == 2:
                return GenerationResult(
                    text=json.dumps({"world_name": "Noir City", "locations": [], "factions": []}),
                    model="claude-sonnet",
                    usage=TokenUsage(input_tokens=50, output_tokens=30),
                    stop_reason="end_turn",
                    latency_ms=200,
                )
            # Phase 3: characters
            if c == 3:
                return GenerationResult(
                    text=json.dumps({"characters": [{"character_id": "detective", "name": "Sam", "role_type": "protagonist"}]}),
                    model="claude-sonnet",
                    usage=TokenUsage(input_tokens=50, output_tokens=30),
                    stop_reason="end_turn",
                    latency_ms=200,
                )
            # Phase 4: outline
            if c == 4:
                return GenerationResult(
                    text=json.dumps({
                        "chapters": [
                            {"title": "Ch1", "goal": "Intro"},
                            {"title": "Ch2", "goal": "Conflict"},
                            {"title": "Ch3", "goal": "Resolution"},
                        ]
                    }),
                    model="claude-sonnet",
                    usage=TokenUsage(input_tokens=80, output_tokens=60),
                    stop_reason="end_turn",
                    latency_ms=300,
                )
            # Phase 6: chapter summary (check for summary-specific phrase)
            if "key_events" in (prompt or ""):
                return GenerationResult(
                    text=json.dumps({
                        "chapter_number": 1,
                        "one_line": "Summary.",
                        "new_clues": [],
                        "resolved_clues": [],
                        "character_state_changes": {},
                    }),
                    model="claude-haiku",
                    usage=TokenUsage(input_tokens=40, output_tokens=20),
                    stop_reason="end_turn",
                    latency_ms=100,
                )
            # Phase 7: quality review (called after each chapter write)
            return GenerationResult(
                text=json.dumps({"overall_score": 8.0, "issue_tags": []}),
                model="claude-haiku",
                usage=TokenUsage(input_tokens=40, output_tokens=20),
                stop_reason="end_turn",
                latency_ms=100,
            )

        mock_client.generate.side_effect = generate_side_effect
        mock_client.generate_chapter.side_effect = lambda *a, **kw: GenerationResult(
            text="Once upon a time in Noir City...",
            model="claude-sonnet",
            usage=TokenUsage(input_tokens=100, output_tokens=150),
            stop_reason="end_turn",
            latency_ms=500,
        )

        result = agent.run("Write a noir mystery about a detective's last case.")

        assert result.title == "The Final Test"
        assert result.status == NovelStatus.COMPLETED
        assert len(agent.chapters) == 3
        assert result.current_chapter == 3
        assert agent.total_cost_usd > 0

    def test_run_export_is_called(self, agent, mock_client, mock_file_service):
        """Verify export_full_novel is called at the end."""
        call_count = [0]

        def gen_side(prompt, **kw):
            call_count[0] += 1
            c = call_count[0]
            if "Extract the structured" in (prompt or ""):
                return GenerationResult(
                    text=json.dumps({"title": "X", "genre": "fantasy", "target_chapters": 1, "target_word_count": 1000}),
                    model="c", usage=TokenUsage(10, 5), stop_reason="end_turn", latency_ms=10,
                )
            if c == 2:
                return GenerationResult(
                    text='{"world_name":"W","locations":[],"factions":[]}',
                    model="c", usage=TokenUsage(10, 5), stop_reason="end_turn", latency_ms=10,
                )
            if c == 3:
                return GenerationResult(
                    text='[{"character_id":"a","name":"A","role_type":"protagonist"}]',
                    model="c", usage=TokenUsage(10, 5), stop_reason="end_turn", latency_ms=10,
                )
            if c == 4:
                return GenerationResult(
                    text='{"chapters":[{"title":"C1","goal":"G"}]}',
                    model="c", usage=TokenUsage(10, 5), stop_reason="end_turn", latency_ms=10,
                )
            return GenerationResult(
                text='{"overall_score":8,"chapter_number":1,"one_line":"ok","new_clues":[],"resolved_clues":[],"character_state_changes":{}}',
                model="c", usage=TokenUsage(10, 5), stop_reason="end_turn", latency_ms=10,
            )

        mock_client.generate.side_effect = gen_side
        mock_client.generate_chapter.side_effect = lambda *a, **kw: GenerationResult(
            text="Story text.", model="c", usage=TokenUsage(10, 5), stop_reason="end_turn", latency_ms=10,
        )

        agent.run("story")

        mock_file_service.export_full_novel.assert_called_once_with(agent.novel)


# ===================================================================
# _to_json_str helper
# ===================================================================


class TestToJsonStr:

    def test_serializes_dict(self):
        s = _to_json_str({"a": 1})
        assert '"a": 1' in s

    def test_serializes_list(self):
        s = _to_json_str([1, 2, 3])
        assert "1,\n  2,\n  3" in s
