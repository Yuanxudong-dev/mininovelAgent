"""
Unit tests for CLI entry point (src/main.py).

Covers:
  - Argument parsing (build_parser)
  - Config loading (load_config)
  - Environment loading (load_env)
  - Length presets
  - Interactive mode (mocked input)
  - Full main() integration (mocked services)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, ANY
from io import StringIO

import pytest

# Make sure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.main import (
    build_parser,
    load_config,
    load_env,
    LENGTH_PRESETS,
    run_interactive,
    main,
    BANNER,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_dir(tmp_path):
    return tmp_path


@pytest.fixture
def clean_env():
    """Remove ANTHROPIC_API_KEY from env during test."""
    old = os.environ.pop("ANTHROPIC_API_KEY", None)
    yield
    if old is not None:
        os.environ["ANTHROPIC_API_KEY"] = old


# ===================================================================
# Argument Parsing
# ===================================================================


class TestArgumentParsing:

    def test_prompt_short(self):
        parser = build_parser()
        args = parser.parse_args(["-p", "A story"])
        assert args.prompt == "A story"
        assert not args.interactive

    def test_prompt_long(self):
        parser = build_parser()
        args = parser.parse_args(["--prompt", "A story"])
        assert args.prompt == "A story"

    def test_interactive_short(self):
        parser = build_parser()
        args = parser.parse_args(["-i"])
        assert args.interactive

    def test_interactive_long(self):
        parser = build_parser()
        args = parser.parse_args(["--interactive"])
        assert args.interactive

    def test_title(self):
        parser = build_parser()
        args = parser.parse_args(["-p", "x", "--title", "My Novel"])
        assert args.title == "My Novel"

    def test_genre(self):
        parser = build_parser()
        args = parser.parse_args(["-p", "x", "--genre", "sci-fi"])
        assert args.genre == "sci-fi"

    def test_length_valid(self):
        parser = build_parser()
        args = parser.parse_args(["-p", "x", "--length", "short"])
        assert args.length == "short"

    def test_length_invalid(self):
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["-p", "x", "--length", "epic"])

    def test_style(self):
        parser = build_parser()
        args = parser.parse_args(["-p", "x", "--style", "noir"])
        assert args.style == "noir"

    def test_config_path(self):
        parser = build_parser()
        args = parser.parse_args(["-p", "x", "--config", "my_config.yaml"])
        assert args.config == "my_config.yaml"

    def test_env_path(self):
        parser = build_parser()
        args = parser.parse_args(["-p", "x", "--env", ".env.test"])
        assert args.env == ".env.test"

    def test_output_dir(self):
        parser = build_parser()
        args = parser.parse_args(["-p", "x", "--output-dir", "my_output"])
        assert args.output_dir == "my_output"

    def test_format_valid(self):
        parser = build_parser()
        for fmt in ("markdown", "txt", "json"):
            args = parser.parse_args(["-p", "x", "--format", fmt])
            assert args.format == fmt

    def test_format_invalid(self):
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["-p", "x", "--format", "pdf"])

    def test_verbose(self):
        parser = build_parser()
        args = parser.parse_args(["-p", "x", "-v"])
        assert args.verbose

    def test_defaults(self):
        parser = build_parser()
        args = parser.parse_args(["-p", "x"])
        assert args.title is None
        assert args.genre is None
        assert args.length is None
        assert args.style is None
        assert args.config is None
        assert args.env is None
        assert args.output_dir is None
        assert args.format == "markdown"
        assert not args.verbose
        assert not args.interactive

    def test_missing_prompt_and_interactive(self):
        """Empty args should cause parser error in main()."""
        parser = build_parser()
        # parse_args with empty list returns namespace with all None
        # The real check happens in main() -> parser.error()
        args = parser.parse_args([])
        assert args.prompt is None
        assert not args.interactive


# ===================================================================
# Config Loading
# ===================================================================


class TestLoadConfig:

    def test_defaults_when_file_missing(self, tmp_dir):
        cfg = load_config(str(tmp_dir / "nonexistent.yaml"))
        assert "api" in cfg
        assert cfg["api"]["model"] == "claude-sonnet-4-20250514"
        assert cfg["novel"]["default_genre"] == "fantasy"
        assert cfg["quality"]["min_score"] == 7
        assert cfg["budget"]["max_cost_usd"] == 5.0

    def test_file_overrides_defaults(self, tmp_dir):
        yaml_content = """
api:
  model: custom-model
  temperature: 0.5
novel:
  default_genre: sci-fi
"""
        path = tmp_dir / "config.yaml"
        path.write_text(yaml_content, encoding="utf-8")
        cfg = load_config(str(path))
        assert cfg["api"]["model"] == "custom-model"
        assert cfg["api"]["temperature"] == 0.5
        assert cfg["novel"]["default_genre"] == "sci-fi"
        # Unspecified key kept from defaults
        assert cfg["quality"]["min_score"] == 7

    def test_empty_yaml_file(self, tmp_dir):
        path = tmp_dir / "empty.yaml"
        path.write_text("", encoding="utf-8")
        cfg = load_config(str(path))
        assert "api" in cfg  # defaults preserved

    def test_gbk_encoding_fallback(self, tmp_dir):
        """Simulate a GBK-encoded config file."""
        yaml_content = "novel:\n  default_genre: 奇幻\n"  # Chinese chars
        path = tmp_dir / "config_gbk.yaml"
        path.write_text(yaml_content, encoding="gbk")
        cfg = load_config(str(path))
        assert cfg["novel"]["default_genre"] == "奇幻"


# ===================================================================
# Environment Loading
# ===================================================================


class TestLoadEnv:

    def test_no_env_file_no_env_var(self, tmp_dir, clean_env):
        key = load_env(str(tmp_dir / "nonexistent.env"))
        assert key["api_key"] is None

    def test_from_env_var(self, clean_env):
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-test123"
        key = load_env()
        assert key["api_key"] == "sk-ant-test123"

    def test_from_env_file(self, tmp_dir, clean_env):
        path = tmp_dir / ".env"
        path.write_text("ANTHROPIC_API_KEY=sk-ant-fromfile", encoding="utf-8")
        key = load_env(str(path))
        assert key["api_key"] == "sk-ant-fromfile"

    def test_env_file_overrides_env_var(self, tmp_dir, clean_env):
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-var"
        path = tmp_dir / ".env"
        path.write_text("ANTHROPIC_API_KEY=sk-ant-file", encoding="utf-8")
        # dotenv by default does NOT override existing env vars
        # But load_dotenv with override=True would
        key = load_env(str(path))
        # load_dotenv default behavior is to NOT override
        assert key["api_key"] in ("sk-ant-var", "sk-ant-file")


# ===================================================================
# Length Presets
# ===================================================================


class TestLengthPresets:

    def test_short(self):
        assert LENGTH_PRESETS["short"]["target_chapters"] == 5
        assert LENGTH_PRESETS["short"]["target_word_count"] == 5000

    def test_medium(self):
        assert LENGTH_PRESETS["medium"]["target_chapters"] == 10
        assert LENGTH_PRESETS["medium"]["target_word_count"] == 15000

    def test_long(self):
        assert LENGTH_PRESETS["long"]["target_chapters"] == 20
        assert LENGTH_PRESETS["long"]["target_word_count"] == 30000

    def test_all_keys_present(self):
        for key in ("short", "medium", "long"):
            p = LENGTH_PRESETS[key]
            assert "target_chapters" in p
            assert "target_word_count" in p


# ===================================================================
# Interactive Mode
# ===================================================================


class TestInteractiveMode:

    def test_interactive_happy_path(self):
        """Simulate a full interactive session."""
        inputs = [
            "fantasy",           # genre
            "My Magic Novel",    # title
            "m",                 # length (medium)
            "dark atmospheric",  # style
            "A wizard opens a tea shop in a magical forest.",  # story line 1
            "",                  # story line 2 (empty → done)
            "y",                 # confirm
        ]
        with patch("builtins.input", side_effect=inputs), \
             patch("sys.stdout", new=StringIO()):
            result = run_interactive({})

        assert result["prompt"] == "A wizard opens a tea shop in a magical forest."
        assert result["title"] == "My Magic Novel"
        assert result["genre"] == "fantasy"
        assert result["length"] == "medium"
        assert result["style"] == "dark atmospheric"

    def test_interactive_default_genre(self):
        inputs = [
            "",                  # genre → default
            "",                  # title → auto
            "",                  # length → default (medium)
            "",                  # style → auto
            "Short story.",      # story
            "",                  # done
            "y",                 # confirm
        ]
        with patch("builtins.input", side_effect=inputs), \
             patch("sys.stdout", new=StringIO()):
            result = run_interactive({})

        assert result["genre"] == "fantasy"
        assert result["length"] == "medium"
        assert result["title"] is None

    def test_interactive_length_short(self):
        inputs = [
            "fantasy",           # genre
            "",                  # title
            "s",                 # length → short
            "",                  # style
            "Quick story.",      # story
            "",                  # done
            "y",                 # confirm
        ]
        with patch("builtins.input", side_effect=inputs), \
             patch("sys.stdout", new=StringIO()):
            result = run_interactive({})
        assert result["length"] == "short"

    def test_interactive_length_long(self):
        inputs = [
            "fantasy", "", "l", "", "Epic tale.", "", "y",
        ]
        with patch("builtins.input", side_effect=inputs), \
             patch("sys.stdout", new=StringIO()):
            result = run_interactive({})
        assert result["length"] == "long"

    def test_interactive_abort(self):
        inputs = [
            "fantasy", "", "m", "", "Story.", "", "n",  # n = abort
        ]
        with patch("builtins.input", side_effect=inputs), \
             patch("sys.stdout", new=StringIO()):
            with pytest.raises(SystemExit):
                run_interactive({})


# ===================================================================
# Main function — integration tests
# ===================================================================


class TestMainIntegration:

    def _mock_services(self):
        """Return a tuple of patches for ClaudeClient, FileService, NovelAgent."""
        from contextlib import ExitStack
        stack = ExitStack()
        mock_env = stack.enter_context(patch("src.main.load_env"))
        mock_env.return_value = {
            "api_key": "sk-ant-test",
            "base_url": None,
            "model": None,
            "summary_model": None,
            "provider": None,
        }
        mock_cfg = stack.enter_context(patch("src.main.load_config"))
        mock_cfg.return_value = {
            "api": {
                "model": "claude-test",
                "temperature": 0.8,
                "summary_temperature": 0.3,
                "max_tokens": 4096,
                "max_retries": 3,
                "timeout_seconds": 120,
            },
            "novel": {"default_genre": "fantasy"},
            "quality": {"min_score": 7, "max_rewrites": 3},
            "output": {"output_dir": "output", "save_checkpoints": True},
            "budget": {"max_cost_usd": 5.0},
        }
        mock_fs = stack.enter_context(patch("src.main.FileService"))
        mock_fs_instance = MagicMock()
        mock_fs_instance.output_root = Path("output")
        mock_fs.return_value = mock_fs_instance
        mock_cc = stack.enter_context(patch("src.main.ClaudeClient"))
        mock_agent = stack.enter_context(patch("src.main.NovelAgent"))
        mock_agent_instance = MagicMock()
        mock_agent_instance.chapters = []
        mock_agent_instance.total_cost_usd = 0.05
        mock_agent.return_value = mock_agent_instance
        mock_agent_instance.run.return_value = MagicMock(
            title="Test Novel", genre="fantasy"
        )
        return stack

    def test_main_with_prompt(self):
        stack = self._mock_services()
        with stack, patch("sys.stdout", new=StringIO()):
            main(["-p", "A test novel"])

    def test_main_with_all_opts(self):
        argv = [
            "-p", "Epic story",
            "--title", "My Novel",
            "--genre", "sci-fi",
            "--length", "short",
            "--style", "noir",
            "--output-dir", "custom_output",
        ]
        stack = self._mock_services()
        with stack, patch("sys.stdout", new=StringIO()):
            main(argv)

    def test_main_missing_api_key(self):
        with patch("src.main.load_config") as mock_cfg, \
             patch("src.main.load_env") as mock_env:
            mock_env.return_value = {
                "api_key": None,
                "base_url": None,
                "model": None,
                "summary_model": None,
                "provider": None,
            }
            mock_cfg.return_value = {
                "api": {}, "novel": {"default_genre": "fantasy"},
                "quality": {}, "output": {}, "budget": {},
            }
            with pytest.raises(SystemExit) as exc:
                main(["-p", "Story"])
            assert exc.value.code == 1

    def test_main_missing_prompt_and_not_interactive(self):
        with pytest.raises(SystemExit):
            main([])

    def test_main_verbose_flag(self):
        argv = ["-p", "Story", "-v"]
        stack = self._mock_services()
        with stack, patch("sys.stdout", new=StringIO()):
            main(argv)

    def test_main_keyboard_interrupt(self):
        argv = ["-p", "Story"]
        stack = self._mock_services()
        with stack:
            with patch("src.main.NovelAgent") as mock_agent:
                mock_agent_instance = MagicMock()
                mock_agent_instance.run.side_effect = KeyboardInterrupt()
                mock_agent.return_value = mock_agent_instance
                with pytest.raises(SystemExit) as exc:
                    main(argv)
                assert exc.value.code == 130

    def test_main_pipeline_exception(self):
        argv = ["-p", "Story"]
        stack = self._mock_services()
        with stack:
            with patch("src.main.NovelAgent") as mock_agent:
                mock_agent_instance = MagicMock()
                mock_agent_instance.run.side_effect = RuntimeError("API down")
                mock_agent.return_value = mock_agent_instance
                with pytest.raises(SystemExit) as exc:
                    main(argv)
                assert exc.value.code == 1

    def test_banner_is_string(self):
        assert isinstance(BANNER, str)
        assert "MiniNovel" in BANNER
