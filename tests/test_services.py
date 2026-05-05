"""
Unit tests for the service layer (Phase 3.3).

Tests:
    - ClaudeClient: generation, retry logic, token tracking
    - FileService: directory init, chapter save/load, checkpoint
    - Config loading helpers
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.services.api_client import (
    ClaudeClient,
    TokenUsage,
    _should_retry,
)
from src.services.file_service import (
    FileService,
    _default_config,
    load_config,
    load_env,
)
from src.models.novel import Novel, NovelGenre, NovelStatus
from src.models.chapter import Chapter, ChapterSummary

# ======================================================================
# Helper: build mock Anthropic response & errors
# ======================================================================


def _make_mock_response(text: str, input_tokens: int = 100, output_tokens: int = 50):
    """Build a mock Anthropic response object."""
    content_block = MagicMock()
    content_block.type = "text"
    content_block.text = text

    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    usage.cache_read_input_tokens = 0
    usage.cache_creation_input_tokens = 0

    resp = MagicMock()
    resp.content = [content_block]
    resp.usage = usage
    resp.stop_reason = "end_turn"
    return resp


def _make_mock_error(error_cls):
    """Build a mock Anthropic error that can be raised.

    In anthropic >= 0.25, errors require `message`, and optionally
    `response` and `body`.  We pass a mock response with reasonable
    attributes.
    """
    mock_response = MagicMock()
    mock_response.status_code = 429
    mock_body = {"error": {"type": "rate_limit_error", "message": "too fast"}}

    try:
        return error_cls(
            "Mock error",
            response=mock_response,   # type: ignore[arg-type]
            body=mock_body,
        )
    except TypeError:
        # Fallback for older signatures
        return error_cls("Mock error")


# ======================================================================
# TokenUsage
# ======================================================================


class TestTokenUsage:
    def test_token_usage_defaults(self):
        tu = TokenUsage()
        assert tu.input_tokens == 0
        assert tu.output_tokens == 0
        assert tu.total_tokens == 0

    def test_token_usage_calculation(self):
        tu = TokenUsage(input_tokens=1000, output_tokens=500)
        assert tu.total_tokens == 1500
        assert tu.total_cost_usd == pytest.approx(0.0105, rel=1e-4)

    def test_token_usage_zero_cost(self):
        tu = TokenUsage()
        assert tu.total_cost_usd == 0.0


# ======================================================================
# _should_retry
# ======================================================================


class TestShouldRetry:
    def test_rate_limit_retryable(self):
        from anthropic import RateLimitError
        assert _should_retry(_make_mock_error(RateLimitError))

    def test_timeout_retryable(self):
        from anthropic import APITimeoutError
        assert _should_retry(_make_mock_error(APITimeoutError))

    def test_internal_server_retryable(self):
        from anthropic import InternalServerError
        assert _should_retry(_make_mock_error(InternalServerError))

    def test_value_error_not_retryable(self):
        assert not _should_retry(ValueError("bad argument"))


# ======================================================================
# ClaudeClient
# ======================================================================


class TestClaudeClient:
    def test_client_initialization(self):
        client = ClaudeClient(api_key="sk-test")
        assert client.default_model == "claude-sonnet-4-20250514"
        assert client.summary_model == "claude-haiku-4-20250514"
        assert client.total_calls == 0
        assert client.total_usage.total_tokens == 0

    def test_generate_success(self):
        client = ClaudeClient(api_key="sk-test")
        client._client = MagicMock()
        client._client.messages.create.return_value = _make_mock_response(
            "Hello, world!", input_tokens=10, output_tokens=3
        )

        result = client.generate("Say hello")

        assert result.text == "Hello, world!"
        assert result.model == "claude-sonnet-4-20250514"
        assert result.usage.input_tokens == 10
        assert result.usage.output_tokens == 3
        assert result.stop_reason == "end_turn"
        assert result.latency_ms > 0
        assert client.total_calls == 1
        assert client.total_usage.total_tokens == 13

    def test_generate_with_system_prompt(self):
        client = ClaudeClient(api_key="sk-test")
        client._client = MagicMock()
        client._client.messages.create.return_value = _make_mock_response("ok")

        result = client.generate("hi", system_prompt="You are a helpful assistant.")

        call_args = client._client.messages.create.call_args
        assert call_args[1]["system"] == "You are a helpful assistant."
        assert result.text == "ok"

    def test_generate_custom_model_and_temp(self):
        client = ClaudeClient(api_key="sk-test")
        client._client = MagicMock()
        client._client.messages.create.return_value = _make_mock_response("custom")

        result = client.generate(
            "test",
            model="claude-haiku-4-20250514",
            temperature=0.3,
            max_tokens=512,
        )

        call_args = client._client.messages.create.call_args
        assert call_args[1]["model"] == "claude-haiku-4-20250514"
        assert call_args[1]["temperature"] == 0.3
        assert call_args[1]["max_tokens"] == 512

    def test_generate_chapter_uses_higher_max_tokens(self):
        client = ClaudeClient(api_key="sk-test")
        client._client = MagicMock()
        client._client.messages.create.return_value = _make_mock_response("chapter text")

        client.generate_chapter("Write chapter 1")

        call_args = client._client.messages.create.call_args
        assert call_args[1]["max_tokens"] == 8192

    def test_generate_summary_uses_haiku_and_low_temp(self):
        client = ClaudeClient(api_key="sk-test")
        client._client = MagicMock()
        client._client.messages.create.return_value = _make_mock_response("summary")

        client.generate_summary("Long text to summarize...")

        call_args = client._client.messages.create.call_args
        assert call_args[1]["model"] == "claude-haiku-4-20250514"
        assert call_args[1]["temperature"] == 0.3
        assert call_args[1]["max_tokens"] == 1024

    def test_retry_on_failure_then_succeed(self):
        client = ClaudeClient(
            api_key="sk-test",
            max_retries=3,
            base_delay_seconds=0.01,
        )
        client._client = MagicMock()

        from anthropic import RateLimitError
        client._client.messages.create.side_effect = [
            _make_mock_error(RateLimitError),
            _make_mock_response("finally!"),
        ]

        result = client.generate("test")
        assert result.text == "finally!"
        assert client._client.messages.create.call_count == 2

    def test_retry_exhausted_raises(self):
        client = ClaudeClient(
            api_key="sk-test",
            max_retries=2,
            base_delay_seconds=0.01,
        )
        client._client = MagicMock()
        from anthropic import RateLimitError
        err = _make_mock_error(RateLimitError)
        client._client.messages.create.side_effect = err

        with pytest.raises(RateLimitError):
            client.generate("test")
        # Tried 3 times (initial + 2 retries)
        assert client._client.messages.create.call_count == 3

    def test_reset_usage(self):
        client = ClaudeClient(api_key="sk-test")
        client._client = MagicMock()
        client._client.messages.create.return_value = _make_mock_response(
            "ok", input_tokens=100, output_tokens=50
        )

        client.generate("test 1")
        assert client.total_calls == 1
        assert client.total_usage.total_tokens == 150

        client.reset_usage()
        assert client.total_calls == 0
        assert client.total_usage.total_tokens == 0

    def test_session_cost_tracking(self):
        client = ClaudeClient(api_key="sk-test")
        client._client = MagicMock()
        client._client.messages.create.return_value = _make_mock_response(
            "ok", input_tokens=10000, output_tokens=5000
        )

        client.generate("expensive call")
        # (10000/1M)*3 + (5000/1M)*15 = 0.03 + 0.075 = 0.105
        assert client.session_cost_usd == pytest.approx(0.105, rel=1e-4)

    def test_repr(self):
        client = ClaudeClient(api_key="sk-test")
        r = repr(client)
        assert "ClaudeClient" in r
        assert "calls=0" in r

    def test_chat_multi_turn(self):
        client = ClaudeClient(api_key="sk-test")
        client._client = MagicMock()
        client._client.messages.create.return_value = _make_mock_response("fine")

        result = client.chat(
            messages=[
                {"role": "user", "content": "Write a story"},
                {"role": "assistant", "content": "Once upon a time..."},
                {"role": "user", "content": "Continue"},
            ],
            system_prompt="You are a storyteller.",
        )
        assert result.text == "fine"
        call_args = client._client.messages.create.call_args
        assert len(call_args[1]["messages"]) == 3


# ======================================================================
# Config helpers (isolated from real env)
# ======================================================================


class TestConfigHelpers:
    def test_load_config_missing_file_returns_defaults(self, tmp_path):
        cfg = load_config(tmp_path / "nonexistent.yaml")
        assert "model" in cfg
        assert cfg["model"]["temperature"] == 0.8
        assert cfg["output"]["dir"] == "./output"

    def test_load_config_real_file(self, tmp_path):
        import yaml
        cfg_path = tmp_path / "test_config.yaml"
        cfg_path.write_text(
            yaml.dump({"model": {"temperature": 0.5}}), encoding="utf-8"
        )
        cfg = load_config(cfg_path)
        assert cfg["model"]["temperature"] == 0.5

    def test_default_config_structure(self):
        cfg = _default_config()
        assert "model" in cfg
        assert "writing" in cfg
        assert "output" in cfg
        assert cfg["writing"]["min_chapter_words"] == 2000

    def test_load_env_raises_without_key(self, monkeypatch, tmp_path):
        import dotenv
        monkeypatch.setenv("ANTHROPIC_API_KEY", "")
        # Prevent load_dotenv from finding parent .env
        monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **kw: None)
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            load_env()

    def test_load_env_from_file(self, monkeypatch, tmp_path):
        # Prevent load_dotenv from picking up the real .env in parent dirs
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)

        # Patch load_dotenv to load from our tmp_path file
        from dotenv import load_dotenv as real_load_dotenv
        monkeypatch.setattr(
            "src.services.file_service.load_dotenv",
            lambda p, **kw: real_load_dotenv(tmp_path / ".env"),
        )
        env_path = tmp_path / ".env"
        env_path.write_text("ANTHROPIC_API_KEY=sk-test-key-123\n")
        key = load_env(env_path)
        assert key == "sk-test-key-123"

    def test_load_env_with_custom_base_url(self, monkeypatch, tmp_path):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)

        from dotenv import load_dotenv as real_load_dotenv
        monkeypatch.setattr(
            "src.services.file_service.load_dotenv",
            lambda p, **kw: real_load_dotenv(tmp_path / ".env"),
        )
        env_path = tmp_path / ".env"
        env_path.write_text(
            "ANTHROPIC_API_KEY=sk-x\nANTHROPIC_BASE_URL=https://custom.api/v1\n"
        )
        key = load_env(env_path)
        assert key == "sk-x"


# ======================================================================
# FileService
# ======================================================================


class TestFileService:
    def test_init_creates_root(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        assert root.exists()

    def test_init_novel_directory(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        novel = Novel(title="Test Novel", author="Tester")

        novel_dir = fs.init_novel_directory(novel)
        assert novel_dir.exists()
        assert (novel_dir / "chapters").exists()
        assert (novel_dir / "context").exists()

    def test_novel_dir_auto_creates(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        novel = Novel(title="Auto Create")

        d = fs.novel_dir(novel)
        assert d.exists()
        assert d.name == "auto_create"

    def test_save_and_load_metadata(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        novel = Novel(
            title="元数据测试",
            genre=NovelGenre.XIANXIA,
            target_chapters=50,
        )

        fs.save_metadata(novel)
        loaded = fs.load_metadata(novel)
        assert loaded.title == "元数据测试"
        assert loaded.genre == NovelGenre.XIANXIA
        assert loaded.target_chapters == 50

    def test_save_and_load_chapter(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        novel = Novel(title="章节测试")

        ch = Chapter(
            chapter_number=3,
            title="The Journey Begins",
            content="It was a dark and stormy night. The hero set forth...",
            word_count=12,
        )

        out_path = fs.save_chapter(novel, ch)
        assert out_path.exists()
        assert out_path.name == "ch_003.md"

        # Verify content
        text = out_path.read_text(encoding="utf-8")
        assert "# Chapter 3: The Journey Begins" in text
        assert "dark and stormy night" in text
        assert "Chapter 3 | 12 words | draft" in text

        # Load back
        loaded = fs.load_chapter(novel, 3)
        assert loaded is not None
        assert loaded.chapter_number == 3
        assert "dark and stormy night" in loaded.content
        assert loaded.word_count > 0

    def test_load_nonexistent_chapter(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        novel = Novel(title="No Chapters Yet")
        assert fs.load_chapter(novel, 99) is None

    def test_save_and_load_world(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        novel = Novel(title="World Test")

        world_data = {
            "world_name": "仙元大陆",
            "magic_system": {"name": "修仙体系", "levels": ["练气", "筑基"]},
        }
        fs.save_world(novel, world_data)

        loaded = fs.load_world(novel)
        assert loaded is not None
        assert loaded["world_name"] == "仙元大陆"
        assert loaded["magic_system"]["levels"] == ["练气", "筑基"]

    def test_load_nonexistent_world(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        novel = Novel(title="Empty")
        assert fs.load_world(novel) is None

    def test_save_and_load_characters(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        novel = Novel(title="Character Test")

        chars = [
            {"character_id": "hero", "name": "Lin Feng"},
            {"character_id": "mentor", "name": "Old Man"},
        ]
        fs.save_characters(novel, chars)

        loaded = fs.load_characters(novel)
        assert loaded is not None
        assert len(loaded) == 2
        assert loaded[0]["name"] == "Lin Feng"

    def test_save_and_load_checkpoint(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        novel = Novel(title="Checkpoint Test")
        novel.current_chapter = 12
        novel.status = NovelStatus.CHAPTER_WRITING

        ctx = {
            "agent_state": "writing",
            "last_prompt": "Write chapter 13...",
            "token_budget_remaining": 50000,
        }

        fs.save_checkpoint(novel, ctx)

        checkpoint = fs.load_checkpoint(novel)
        assert checkpoint is not None
        assert checkpoint["current_chapter"] == 12
        assert checkpoint["context"]["agent_state"] == "writing"
        assert checkpoint["context"]["token_budget_remaining"] == 50000

    def test_load_nonexistent_checkpoint(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        novel = Novel(title="No Checkpoint")
        assert fs.load_checkpoint(novel) is None

    def test_export_full_novel(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        novel = Novel(title="Export Test", author="AI Author")
        novel.current_chapter = 2

        fs.save_chapter(
            novel,
            Chapter(chapter_number=1, title="Start", content="Content of ch1.", word_count=3),
        )
        fs.save_chapter(
            novel,
            Chapter(chapter_number=2, title="Middle", content="Content of ch2.", word_count=3),
        )

        export_path = fs.export_full_novel(novel)
        assert export_path.exists()

        text = export_path.read_text(encoding="utf-8")
        assert "# Export Test" in text
        assert "AI Author" in text
        assert "Content of ch1" in text
        assert "Content of ch2" in text

    def test_chapter_filename_format(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        assert fs.chapter_filename(1) == "ch_001.md"
        assert fs.chapter_filename(10) == "ch_010.md"
        assert fs.chapter_filename(999) == "ch_999.md"

    def test_save_metadata_updates_timestamp(self, tmp_path):
        root = tmp_path / "output"
        fs = FileService(root)
        novel = Novel(title="Timestamp Test")
        ts_before = novel.updated_at

        import time
        time.sleep(0.001)
        fs.save_metadata(novel)
        assert novel.updated_at > ts_before


# ======================================================================
# Integration: FileService + Novel lifecycle
# ======================================================================

class TestFileServiceIntegration:
    def test_full_novel_pipeline_filesystem(self, tmp_path):
        """Simulate a novel pipeline using FileService."""
        root = tmp_path / "output"
        fs = FileService(root)

        # 1. Create novel
        novel = Novel(
            title="完整流水线测试",
            genre=NovelGenre.FANTASY,
            target_chapters=3,
        )
        fs.init_novel_directory(novel)

        # 2. Save metadata after each phase
        novel.status = NovelStatus.WORLD_BUILDING
        fs.save_metadata(novel)
        fs.save_world(novel, {"world_name": "Test World"})

        novel.status = NovelStatus.CHARACTER_DESIGN
        fs.save_characters(novel, [{"name": "Hero"}, {"name": "Villain"}])

        # 3. Write chapters
        for i in range(1, 4):
            ch = Chapter(
                chapter_number=i,
                title=f"Chapter {i}",
                content=f"Content of chapter {i}." * 100,
                word_count=400,
            )
            fs.save_chapter(novel, ch)
            novel.current_chapter = i
            novel.status = NovelStatus.CHAPTER_WRITING

        novel.status = NovelStatus.COMPLETED
        fs.save_metadata(novel)

        # 4. Verify structure
        novel_dir = fs.novel_dir(novel)
        assert (novel_dir / "metadata.json").exists()
        assert (novel_dir / "world.json").exists()
        assert (novel_dir / "characters.json").exists()
        assert (novel_dir / "chapters" / "ch_001.md").exists()
        assert (novel_dir / "chapters" / "ch_002.md").exists()
        assert (novel_dir / "chapters" / "ch_003.md").exists()

        # 5. Load metadata and verify
        loaded = fs.load_metadata(novel)
        assert loaded.status == NovelStatus.COMPLETED
        assert loaded.current_chapter == 3

        # 6. Export
        export_path = fs.export_full_novel(novel)
        full_text = export_path.read_text(encoding="utf-8")
        assert "Content of chapter 1" in full_text
        assert "Content of chapter 3" in full_text
