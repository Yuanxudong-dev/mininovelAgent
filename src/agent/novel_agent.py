"""
NovelAgent — Core orchestrator for the automated novel writing pipeline.

Phases:
  1. Requirements Analysis  → parse user intent into structured spec
  2. World Building         → create world lore, locations, magic systems
  3. Character Design       → build character roster with arcs
  4. Plot Outline           → three-act structure + chapter plans + clues
  5. Chapter Writing        → write each chapter with full context
  6. Chapter Summary        → structured summary of chapter events
  7. Quality Review         → 8-dimension scoring, auto-rewrite if needed
  8. Export                 → assemble full novel as Markdown
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.services.api_client import ClaudeClient, GenerationResult
from src.services.file_service import FileService
from src.agent.prompts import (
    SYSTEM_PROMPT_WORLD_BUILDER,
    SYSTEM_PROMPT_CHARACTER_DESIGNER,
    SYSTEM_PROMPT_PLOTTER,
    SYSTEM_PROMPT_NOVELIST,
    SYSTEM_PROMPT_SUMMARIZER,
    SYSTEM_PROMPT_REVIEWER,
    build_world_building_prompt,
    build_character_design_prompt,
    build_plot_outline_prompt,
    build_chapter_writing_prompt,
    build_chapter_summary_prompt,
    build_quality_review_prompt,
)
from src.models.novel import Novel, NovelGenre, NovelStatus, Volume
from src.models.chapter import Chapter, ChapterStatus, ChapterSummary, QualityReport
from src.utils.logger import logger

# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "quality": {
        "min_accept_score": 7,
        "max_rewrite_attempts": 3,
        "temperature_creative": 0.8,
        "temperature_analytical": 0.3,
        "max_tokens_creative": 4096,
        "max_tokens_analytical": 2048,
    },
    "checkpoints": {
        "enabled": True,
        "dir": "output/.checkpoints",
    },
}


# ---------------------------------------------------------------------------
# Helper: robust JSON extraction from LLM text
# ---------------------------------------------------------------------------

def _strip_thinking_blocks(text: str) -> str:
    """Remove DeepSeek / ChatGLM / Claude-style thinking / reasoning blocks.

    Supports:
    - 【思考】...【思考结束】 (DeepSeek V3/V4 Chinese)
    - 【思考】...【思考完成】 (variant)
    -  <think>...</think> (ChatGLM / Qwen)
    -  <thinking>...</thinking> (Claude extended)
    -  <thought>...</thought> (generic)
    -  <reasoning>...</reasoning> (generic)
    -  <!-- ... --> at beginning of text
    """
    import re as _re2

    cleaned = text

    # Explicit paired tags (including newlines inside)
    for tag in ("think", "thinking", "thought", "reasoning"):
        cleaned = _re2.sub(
            rf"<{tag}>.*?</{tag}>",
            "",
            cleaned,
            flags=_re2.DOTALL | _re2.IGNORECASE,
        )

    # DeepSeek-style Chinese markers (各种变体)
    cleaned = _re2.sub(
        r"【思考】.*?【思考[结束完成]{1,4}】",
        "",
        cleaned,
        flags=_re2.DOTALL,
    )

    # Lone opening DeepSeek marker up to a blank line
    cleaned = _re2.sub(
        r"【思考】.*?(?:\n\s*\n|$)", "", cleaned, flags=_re2.DOTALL
    )

    # HTML comments
    cleaned = _re2.sub(r"<!--.*?-->", "", cleaned, flags=_re2.DOTALL)

    return cleaned.strip()


def _validate_character_list(chars: list) -> tuple[bool, str]:
    """Return (True, "") if every item is a dict with at minimum 'name' and 'role_type'."""
    if not chars:
        return False, "Empty character list"
    if not isinstance(chars, list):
        return False, f"Not a list (got {type(chars).__name__})"

    required = {"name", "role_type"}
    for i, c in enumerate(chars):
        if not isinstance(c, dict):
            snip = str(c)[:100]
            return False, f"Character[{i}] is a {type(c).__name__}, not an object: {snip}"
        missing = [f for f in required if f not in c or not c[f]]
        if missing:
            name = c.get("name", "?")
            return False, f"Character[{i}] '{name}' missing fields: {missing}"
    return True, ""


def _build_character_retry_prompt(
    original_prompt: str, bad_output: list, reason: str
) -> str:
    """Build a stronger retry prompt showing the bad output and a concrete example."""
    import json as _json

    example = _json.dumps(
        {
            "name": "孙世祎",
            "role_type": "protagonist",
            "age": "16岁",
            "appearance": "清瘦少年，眼神温和但暗藏执拗",
            "personality": "表面认命但骨子里不甘平庸，逆境中能自我开解",
            "personality_flaws": "缺乏自信，容易过度自责",
            "background": "孤儿出身，被天剑宗外门收留长大，因修炼天赋极差被称为废柴",
            "abilities": "无灵根但拥有万年罕见的剑心体质",
            "motivations": "守护在乎的人，证明自己的价值",
            "relationships": [{"name": "王大壮", "relation": "唯一的好友"}],
            "arc": "废柴杂役→剑心觉醒→剑仙",
        },
        ensure_ascii=False,
        indent=2,
    )

    snippet = _json.dumps(bad_output, ensure_ascii=False, indent=2)[:600]

    return f"""{original_prompt}

===== YOUR LAST OUTPUT WAS REJECTED =====
Reason: {reason}

Bad output received:
{snippet}

REQUIRED FORMAT — each character MUST be a JSON object like this EXAMPLE:
{example}

CRITICAL RULES (repeated):
1. Each character MUST be a {{...}} object, NEVER a plain string
2. Every character object MUST have "name" and "role_type" fields
3. Output ONLY the JSON array — start with '[', end with ']'
4. No markdown, no explanation, no extra text
"""


def _fix_quotes_in_json(text: str) -> str:
    """Fix single-quoted strings, unescaped quotes, and truncated JSON.

    Handles:
    - Single-quoted strings: 'key' → "key"
    - Unescaped quotes inside values: "he said "hello"" → "he said \"hello\""
    - Literal newlines/tabs inside string values
    - Unterminated strings (closes them with ")
    - Unclosed brackets/braces at end of text
    """
    result = []
    i = 0
    n = len(text)

    while i < n:
        c = text[i]

        if c == "'":
            # Single quote — try to convert to double-quoted string
            j = i + 1
            while j < n:
                if text[j] == '\\' and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "'":
                    inner = text[i + 1:j].replace('"', '\\"')
                    result.append('"')
                    result.append(inner)
                    result.append('"')
                    i = j + 1
                    break
                j += 1
            else:
                # No closing single quote — convert to double-quoted, close it
                inner = text[i + 1:n].replace('"', '\\"')
                result.append('"')
                result.append(inner)
                result.append('"')
                i = n
        elif c == '"':
            # Double quote — scan for closing quote, fixing internal issues
            result.append('"')
            i += 1
            while i < n:
                ch = text[i]
                if ch == '\\' and i + 1 < n:
                    result.append(text[i:i + 2])
                    i += 2
                    continue
                if ch == '"':
                    if i + 1 >= n or text[i + 1] in ',:]} \t\n\r':
                        result.append('"')
                        i += 1
                        break
                    else:
                        result.append('\\"')
                        i += 1
                        continue
                elif ch == '\n':
                    result.append('\\n')
                    i += 1
                    continue
                elif ch == '\t':
                    result.append('\\t')
                    i += 1
                    continue
                elif ch == '\r':
                    result.append('\\r')
                    i += 1
                    continue
                else:
                    result.append(ch)
                    i += 1
            else:
                # Hit end of text inside a string — close it
                result.append('"')
        else:
            result.append(c)
            i += 1

    # Close any unclosed brackets/braces at end of truncated text
    openers = {'[': ']', '{': '}'}
    stack = []
    for item in result:
        for ch in item:
            if ch in openers:
                stack.append(openers[ch])
            elif ch in ('}', ']') and stack and stack[-1] == ch:
                stack.pop()
    while stack:
        result.append(stack.pop())

    return ''.join(result)


def _json_loads_safe(text: str) -> Any:
    """Try json.loads, repairing common LLM JSON issues."""
    # Attempt 1: raw
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Attempt 2: trailing commas
    cleaned = re.sub(r",\s*([\]}])", r"\1", text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Attempt 3: remove control characters inside strings
    cleaned2 = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", cleaned)
    try:
        return json.loads(cleaned2)
    except json.JSONDecodeError:
        pass

    # Attempt 4: fix full-width punctuation that AI sometimes uses
    cleaned3 = cleaned2.replace("，", ",").replace("：", ":").replace("。", ".")
    try:
        return json.loads(cleaned3)
    except json.JSONDecodeError:
        pass

    # Attempt 5: strip single-line comments (// ...)
    cleaned4 = re.sub(r"//.*?(?=\n|$)", "", cleaned3)
    try:
        return json.loads(cleaned4)
    except json.JSONDecodeError:
        pass

    # Attempt 6: truncate at last closing brace/bracket, then try quote fix
    for end_char in ("]", "}"):
        idx = cleaned4.rfind(end_char)
        if idx > 0:
            truncated = cleaned4[:idx + 1]
            try:
                return json.loads(truncated)
            except json.JSONDecodeError:
                try:
                    fixed = _fix_quotes_in_json(truncated)
                    return json.loads(fixed)
                except json.JSONDecodeError:
                    continue

    # Attempt 7: quote fix on full text (handles truncated JSON internally)
    try:
        fixed_quotes = _fix_quotes_in_json(cleaned4)
        return json.loads(fixed_quotes)
    except json.JSONDecodeError:
        pass

    raise


def extract_json(text: str, *, prefer_object: bool = False) -> dict:
    """Extract a JSON object from a string that may contain markdown fences.

    Strips thinking/reasoning blocks first (DeepSeek, ChatGLM, Claude).

    Tries, in order:
      1. ```json ... ``` fenced block.
      2. ``` ... ``` fenced block.
      3. Raw text via json.loads.
      4. Find first { ... } span and try json.loads on that.

    Args:
        text: The raw LLM response string.
        prefer_object: When True (for dict-shaped outputs like outline/world),
                       JSON-object spans are tried before array spans.
    """
    # ---- pre-clean: strip reasoning/thinking blocks ----
    text = _strip_thinking_blocks(text)

    if not text or not text.strip():
        raise ValueError("Empty response text – cannot extract JSON")

    # Pattern 1: ```json ... ```
    m = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        return _json_loads_safe(m.group(1))

    # Pattern 2: ``` ... ```
    m = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        return _json_loads_safe(m.group(1))

    # Pattern 3: raw text
    try:
        return _json_loads_safe(text.strip())
    except (json.JSONDecodeError, ValueError):
        pass

    # Patterns 4/5/6: span extraction — order depends on prefer_object
    if prefer_object:
        # Object-first: try object spans (Pattern 6) before array spans (Pattern 4-5)
        # Used for dict-shaped outputs: outline, world, requirements
        last_brace = text.rfind("}")
        if last_brace != -1:
            for start in range(last_brace - 1, -1, -1):
                if text[start] == "{":
                    try:
                        obj = _json_loads_safe(text[start:last_brace+1])
                        if isinstance(obj, dict) and len(obj) >= 1:
                            return obj
                    except (json.JSONDecodeError, ValueError):
                        pass

        # Fall back to array search
        last_bracket = text.rfind("]")
        if last_bracket != -1:
            for start in range(last_bracket - 1, -1, -1):
                if text[start] == "[":
                    try:
                        obj = _json_loads_safe(text[start:last_bracket+1])
                        if isinstance(obj, list) and len(obj) >= 1:
                            return obj
                    except (json.JSONDecodeError, ValueError):
                        pass

        stripped = text.strip()
        if stripped.startswith("["):
            try:
                obj = _json_loads_safe(stripped)
                if isinstance(obj, list) and len(obj) >= 1:
                    return obj
            except (json.JSONDecodeError, ValueError):
                pass
    else:
        # Array-first (original behavior): arrays (Pattern 4-5) before objects (Pattern 6)
        # Used for list-shaped outputs: characters, chapter arrays
        last_bracket = text.rfind("]")
        if last_bracket != -1:
            for start in range(last_bracket - 1, -1, -1):
                if text[start] == "[":
                    try:
                        obj = _json_loads_safe(text[start:last_bracket+1])
                        if isinstance(obj, list) and len(obj) >= 1:
                            return obj
                    except (json.JSONDecodeError, ValueError):
                        pass

        stripped = text.strip()
        if stripped.startswith("["):
            try:
                obj = _json_loads_safe(stripped)
                if isinstance(obj, list) and len(obj) >= 1:
                    return obj
            except (json.JSONDecodeError, ValueError):
                pass

        last_brace = text.rfind("}")
        if last_brace != -1:
            for start in range(last_brace - 1, -1, -1):
                if text[start] == "{":
                    try:
                        obj = _json_loads_safe(text[start:last_brace+1])
                        if isinstance(obj, dict) and len(obj) >= 1:
                            return obj
                    except (json.JSONDecodeError, ValueError):
                        pass

    raise ValueError(
        f"Cannot extract JSON from text ({len(text)} chars). "
        f"First 500 chars: {text[:500]!r}"
    )


def _to_json_str(obj: Any) -> str:
    """Serialize to compact JSON for prompt injection."""
    return json.dumps(obj, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Helper: deep-merge dictionaries
# ---------------------------------------------------------------------------

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*, returning a new dict."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# NovelAgent
# ---------------------------------------------------------------------------

class NovelAgent:
    """Orchestrates the end-to-end novel writing pipeline.

    Usage::

        client = ClaudeClient(api_key="...")
        fs = FileService()
        novel = Novel(title="Untitled", genre="fantasy")
        agent = NovelAgent(novel, client, fs)

        agent.run("Write a story about a lost civilization...")
    """

    def __init__(
        self,
        novel: Novel,
        client: ClaudeClient,
        file_service: FileService,
        config: dict | None = None,
    ):
        """Initialise the agent with a Novel, API client, and file service.

        Args:
            novel: Novel model instance (title / genre may be placeholder).
            client: Configured ClaudeClient for API calls.
            file_service: FileService for saving chapters and export.
            config: Optional overrides for the default configuration.
        """
        self.novel = novel
        self.client = client
        self.fs = file_service
        self.cfg = _deep_merge(DEFAULT_CONFIG, config or {})

        # ---- Runtime state (plain dicts, no Pydantic) ----
        self.requirements: dict = {}
        self.world: dict = {}
        self.characters: list[dict] = []
        self.outline: dict = {}
        self.chapter_summaries: list[dict] = []
        self.unresolved_clues: list[dict] = []
        self.chapters: list[Chapter] = []

        # ---- Rewrite-scratchpad ----
        self._last_review_feedback: dict = {}

        # ---- Cost tracking ----
        self.total_cost_usd: float = 0.0

    # ------------------------------------------------------------------
    # Public API — run the full pipeline
    # ------------------------------------------------------------------

    def run(self, user_input: str) -> Novel:
        """Execute the full novel writing pipeline.

        Args:
            user_input: Free-form description of the desired novel
                        (genre, style, premise, themes, etc.).

        Returns:
            Novel with all chapters populated and status COMPLETED.
        """
        logger.info("=" * 60)
        logger.info("MiniNovel Agent — starting pipeline")
        logger.info(f"Novel: '{self.novel.title}'  |  genre={self.novel.genre}")
        logger.info("=" * 60)

        # ---- Phase 1: Requirements Analysis ----
        logger.info("[Phase 1/5] Analyzing requirements …")
        self.requirements = self._analyze_requirements(user_input)
        self._apply_requirements_to_novel()
        logger.info(
            f"  ✓  title='{self.novel.title}'  chapters={self.novel.target_chapters}  "
            f"words={self.novel.target_word_count}  genre={self.novel.genre}"
        )
        self.novel.status = NovelStatus.REQUIREMENTS_ANALYZED
        self._save_checkpoint("01_requirements")

        # ---- Phase 2: World Building ----
        logger.info("[Phase 2/5] Building world …")
        self.novel.status = NovelStatus.WORLD_BUILDING
        self.world = self._build_world(self.requirements)
        logger.info(
            f"  ✓  world='{self.world.get('world_name', '?')}'  "
            f"locations={len(self.world.get('locations', []))}"
        )
        self._save_checkpoint("02_world")

        # ---- Phase 3: Character Design ----
        logger.info("[Phase 3/5] Designing characters …")
        self.novel.status = NovelStatus.CHARACTER_DESIGN
        self.characters = self._design_characters(self.requirements, self.world)
        logger.info(f"  ✓  {len(self.characters)} characters designed")
        self._save_checkpoint("03_characters")

        # ---- Phase 4: Plot Outline ----
        logger.info("[Phase 4/5] Planning plot outline …")
        self.novel.status = NovelStatus.PLOT_OUTLINE
        self.outline = self._plan_outline(self.requirements, self.world, self.characters)
        if not isinstance(self.outline, dict):
            logger.error(f"Outline phase returned {type(self.outline).__name__} instead of dict — recovering")
            self.outline = {"chapters": self.outline if isinstance(self.outline, list) else []}
        chapter_plans = self.outline.get("chapters", [])
        logger.info(f"  ✓  {len(chapter_plans)} chapters planned")
        self._save_checkpoint("04_outline")

        # Validate chapter plans
        valid_plans = [
            cp for cp in chapter_plans
            if isinstance(cp, dict) and cp.get("title")
        ]
        if not valid_plans:
            logger.error(
                f"No valid chapter plans extracted (got {len(chapter_plans)} raw plans). "
                f"Outline: {str(self.outline)[:500]}",
            )
            if isinstance(chapter_plans, list) and len(chapter_plans) > 0:
                # Attempt recovery: wrap bare strings
                recovered = []
                for i, cp in enumerate(chapter_plans, 1):
                    if isinstance(cp, str):
                        recovered.append({"title": cp, "chapter_number": i})
                    elif isinstance(cp, dict) and "title" not in cp:
                        cp["title"] = cp.get("name", f"Chapter {i}")
                        recovered.append(cp)
                    elif isinstance(cp, dict):
                        recovered.append(cp)
                if recovered:
                    logger.warning(f"Recovered {len(recovered)} chapter plans from raw data")
                    valid_plans = recovered
            if not valid_plans:
                raise RuntimeError(
                    "FATAL: Cannot proceed without valid chapter plans. "
                    "Check the outline phase output."
                )

        # ---- Phase 5: Chapter Writing Loop ----
        logger.info("[Phase 5/5] Writing chapters …")
        self.novel.status = NovelStatus.CHAPTER_WRITING
        self._write_all_chapters(valid_plans)

        # ---- Export ----
        self.novel.status = NovelStatus.COMPLETED
        self.novel.touch()
        path = self._export_novel()
        logger.info(f"✓  Novel exported → {path}")
        logger.info(f"Total API cost: ${self.total_cost_usd:.4f}")

        return self.novel

    # ------------------------------------------------------------------
    # Phase 1 — Requirements Analysis
    # ------------------------------------------------------------------

    def _analyze_requirements(self, user_input: str) -> dict:
        """Distill natural-language user input into structured requirements."""
        prompt = (
            f"The user described their desired novel as follows:\n\n"
            f"{user_input}\n\n"
            "Extract the structured novel specification as JSON."
        )
        system = (
            "You are a senior editor at a publishing house. Your task is to extract "
            "structured novel specifications from the user's free-form description.\n\n"
            "Return ONLY a JSON object with these keys:\n"
            "- title: string — a compelling title\n"
            "- genre: string — primary genre (fantasy, sci-fi, romance, mystery, etc.)\n"
            "- target_chapters: int — number of chapters (5-20 for a mini-novel)\n"
            "- target_word_count: int — total word count (3000-30000 for a mini-novel)\n"
            "- style: string — narrative style, tone, POV\n"
            "- premise: string — 2-3 sentence story premise\n"
            "- themes: list[str] — 2-5 core themes\n"
            "- audience: string — target audience\n\n"
            "If information is missing, make a reasonable guess.\n"
            "Output ONLY the JSON. No markdown, no explanation."
        )
        result = self.client.generate(
            prompt,
            system_prompt=system,
            temperature=self.cfg["quality"]["temperature_analytical"],
        )
        self._track_cost(result)
        return extract_json(result.text, prefer_object=True)

    def _apply_requirements_to_novel(self) -> None:
        """Merge parsed requirements back into the Novel model."""
        req = self.requirements
        if not req:
            return
        if "title" in req:
            self.novel.title = req["title"]
        if "genre" in req:
            try:
                self.novel.genre = NovelGenre(req["genre"].lower().replace("-", "_").replace(" ", "_"))
            except ValueError:
                self.novel.genre = NovelGenre.OTHER
                logger.warning(f"Unknown genre '{req['genre']}', using OTHER")
        if "target_chapters" in req:
            self.novel.target_chapters = req["target_chapters"]
        if "target_word_count" in req:
            self.novel.target_word_count = req["target_word_count"]
        if "style" in req:
            self.novel.style = req["style"]

    # ------------------------------------------------------------------
    # Phase 2 — World Building
    # ------------------------------------------------------------------

    def _build_world(self, requirements: dict) -> dict:
        """Generate world lore from requirements with retry on JSON parse failure."""
        prompt = build_world_building_prompt(requirements)
        max_retries = 3
        for attempt in range(max_retries):
            result = self.client.generate(
                prompt,
                system_prompt=SYSTEM_PROMPT_WORLD_BUILDER,
                temperature=self.cfg["quality"]["temperature_creative"],
                max_tokens=self.cfg["quality"]["max_tokens_creative"],
            )
            self._track_cost(result)
            try:
                data = extract_json(result.text, prefer_object=True)
                # MiMo may return a list of world sections instead of a flat dict
                if isinstance(data, list):
                    merged: dict = {}
                    for item in data:
                        if isinstance(item, dict):
                            merged.update(item)
                    data = merged if merged else {"sections": data}
                return data
            except (ValueError, json.JSONDecodeError) as e:
                logger.warning(f"World building JSON parse failed (attempt {attempt+1}/{max_retries}): {e}")
                # Save raw response for debugging
                debug_path = Path(self.cfg["checkpoints"]["dir"]).parent / ".debug_world_response.txt"
                debug_path.parent.mkdir(parents=True, exist_ok=True)
                debug_path.write_text(result.text, encoding="utf-8")
                logger.warning(f"Raw AI response saved to {debug_path} for inspection")
                if attempt == max_retries - 1:
                    logger.error("World building failed after all retries, using empty world")
                    return {"world_name": "Default World", "description": "A world yet to be described."}
                # Strengthen prompt for retry
                prompt = (
                    f"{prompt}\n\n"
                    f"YOUR PREVIOUS OUTPUT WAS INVALID JSON. Error: {e}\n"
                    f"Output ONLY a valid JSON object starting with '{{' and ending with '}}'. "
                    f"No markdown, no explanation, no text outside the JSON."
                )

    # ------------------------------------------------------------------
    # Phase 3 — Character Design
    # ------------------------------------------------------------------

    def _design_characters(self, requirements: dict, world: dict) -> list[dict]:
        """Generate character roster with validation and retry."""
        prompt = build_character_design_prompt(requirements, world)
        max_retries = 3
        last_data = []
        last_reason = ""

        for attempt in range(max_retries):
            result = self.client.generate(
                prompt,
                system_prompt=SYSTEM_PROMPT_CHARACTER_DESIGNER,
                temperature=self.cfg["quality"]["temperature_creative"],
                max_tokens=self.cfg["quality"]["max_tokens_creative"],
            )
            self._track_cost(result)
            data = extract_json(result.text)

            # Normalise: the prompt may return {"characters": [...]}
            if isinstance(data, dict) and "characters" in data:
                data = data["characters"]
            elif not isinstance(data, list):
                data = [data]

            # ---- validate each character is a proper object ----
            ok, reason = _validate_character_list(data)
            if ok:
                return data

            # prepare retry with stronger formatting help
            last_data = data
            last_reason = reason
            prompt = _build_character_retry_prompt(prompt, data, reason)

        logger.warning(
            f"Character validation failed after {max_retries} attempts: {last_reason}"
        )
        return last_data if isinstance(last_data, list) else [last_data]

    # ------------------------------------------------------------------
    # Phase 4 — Plot Outline
    # ------------------------------------------------------------------

    def _plan_outline(
        self, requirements: dict, world: dict, characters: list[dict]
    ) -> dict:
        """Generate the three-act plot outline with chapter plans, with retry on JSON failure."""
        chapters_count = requirements.get("target_chapters", 12)
        prompt = build_plot_outline_prompt(
            requirements, world, characters,
            total_chapters=chapters_count,
        )
        max_retries = 3
        outline = None

        for attempt in range(max_retries):
            result = self.client.generate(
                prompt,
                system_prompt=SYSTEM_PROMPT_PLOTTER,
                temperature=self.cfg["quality"]["temperature_creative"],
                max_tokens=16384,
            )
            self._track_cost(result)
            try:
                outline = extract_json(result.text, prefer_object=True)
                break
            except (ValueError, json.JSONDecodeError) as e:
                logger.warning(f"Outline JSON parse failed (attempt {attempt+1}/{max_retries}): {e}")
                if attempt == max_retries - 1:
                    logger.error("Outline generation failed after all retries, generating fallback")
                    outline = {"chapters": [
                        {"chapter_number": i, "title": f"Chapter {i}"}
                        for i in range(1, chapters_count + 1)
                    ]}
                else:
                    prompt = (
                        f"{prompt}\n\n"
                        f"YOUR PREVIOUS OUTPUT WAS INVALID JSON. Error: {e}\n"
                        f"Output ONLY a valid JSON object. No markdown, no text outside JSON."
                    )

        # Accept a list response (many models return a bare list of chapter plans)
        if isinstance(outline, list):
            outline = {"chapters": outline}
        elif not isinstance(outline, dict):
            # If outline is a string or something else, force it into a dict
            outline = {"chapters": outline}

        # ── Recovery: LLM may return dict without valid chapter plans ──
        if isinstance(outline, dict):
            chapters_val = outline.get("chapters")
            chapters_valid = (
                isinstance(chapters_val, list)
                and len(chapters_val) > 0
                and all(isinstance(c, dict) for c in chapters_val)
            )
            if not chapters_valid:
                logger.warning(
                    "Outline 'chapters' key missing or invalid — attempting recovery. "
                    f"Keys present: {list(outline.keys())}"
                )
                # 1) Try known alias keys
                all_chapters = []
                for key in ("chapters", "chapter_plans", "acts"):
                    if key in outline:
                        val = outline[key]
                        if isinstance(val, list) and all(isinstance(c, dict) for c in val):
                            all_chapters = val
                            break
                # 2) Collect any list-of-dicts values as potential chapter plans
                if not all_chapters:
                    for key, val in outline.items():
                        if isinstance(val, list) and len(val) > 0 and all(isinstance(c, dict) for c in val):
                            all_chapters.extend(val)
                # 3) Last resort: look for any nested "chapters" inside sub-dicts
                if not all_chapters:
                    for key, val in outline.items():
                        if isinstance(val, dict) and "chapters" in val:
                            nested = val["chapters"]
                            if isinstance(nested, list) and all(isinstance(c, dict) for c in nested):
                                all_chapters = nested
                                break
                outline["chapters"] = all_chapters

        # Seed clue tracking from outline
        if "unresolved_clues" in outline and not self.unresolved_clues:
            self.unresolved_clues = outline.get("unresolved_clues", [])

        # Hard-truncate chapters to target count (AI may ignore the count)
        chapters_list = outline.get("chapters", [])
        if isinstance(chapters_list, list) and len(chapters_list) > chapters_count:
            logger.warning(
                f"Outline has {len(chapters_list)} chapters but target is {chapters_count} — truncating"
            )
            outline["chapters"] = chapters_list[:chapters_count]

        return outline

    # ------------------------------------------------------------------
    # Phase 5 — Chapter Writing Loop
    # ------------------------------------------------------------------

    def _write_all_chapters(self, chapter_plans: list[dict]) -> None:
        """Iterate through chapter plans: write → review → summarise."""
        total = len(chapter_plans)
        if total == 0:
            logger.warning("No chapter plans found — skipping writing phase")
            return

        # Create a volume to hold all chapters
        vol = Volume(
            volume_number=1,
            title=self.novel.title,
            start_chapter=1,
            end_chapter=total,
        )
        self.novel.volumes = [vol]

        for idx, plan in enumerate(chapter_plans):
            ch_num = idx + 1
            logger.info(f"  --- Chapter {ch_num}/{total} ---")

            # Build context bundle
            context = self._build_chapter_context(ch_num, plan)

            # Write (with auto-rewrite on low quality)
            content = self._write_chapter_with_review(ch_num, plan, context)

            chapter = Chapter(
                chapter_number=ch_num,
                title=plan.get("title", f"Chapter {ch_num}"),
                content=content,
                status=ChapterStatus.APPROVED,
            )
            # Ensure word_count is set (validator may not trigger reliably)
            if chapter.word_count == 0 and content:
                stripped = content.replace(" ", "").replace("\n", "").replace("\r", "")
                if len(stripped) > len(content) * 0.5:
                    chapter.word_count = len(stripped)
                else:
                    chapter.word_count = len(content.split())
            self.novel.current_chapter = ch_num

            # Persist chapter to disk
            self.fs.save_chapter(self.novel, chapter)

            # Store chapter in agent
            self.chapters.append(chapter)

            # Summarise → update agent state
            summary = self._summarize_chapter(content, ch_num, plan.get("title", ""))
            self.chapter_summaries.append(summary)

            # Update clue tracker
            new_ids = summary.get("new_clues", [])
            resolved_ids = summary.get("resolved_clues", [])
            self._update_clues(new_ids, resolved_ids)

            # Update character states
            self._update_character_states(summary.get("character_state_changes", {}))

            # Save checkpoint after each chapter
            self._save_checkpoint(f"05_chapter_{ch_num:03d}")

            logger.info(
                f"  ✓  Chapter {ch_num} done — {chapter.word_count} words"
            )

    def _build_chapter_context(self, chapter_num: int, plan: dict) -> dict:
        """Assemble the full context bundle for writing a single chapter."""
        words_per_chapter = self.novel.target_word_count // max(
            self.novel.target_chapters, 1
        )

        return {
            "chapter_number": chapter_num,
            "chapter_title": plan.get("title", f"Chapter {chapter_num}"),
            "chapter_goal": plan.get("goal", ""),
            "target_word_count": words_per_chapter,
            "pov_character": plan.get("pov_character", ""),
            "scene_setting": plan.get("setting", ""),
            "world": self.world,
            "characters": self.characters,
            "previous_summaries": self.chapter_summaries[-3:],
            "unresolved_clues": self.unresolved_clues,
            "style": self.novel.style,
            "genre": str(self.novel.genre),
        }

    def _write_chapter_with_review(
        self, chapter_num: int, plan: dict, context: dict
    ) -> str:
        """Write a chapter, retrying if quality score is below threshold."""
        max_retries = self.cfg["quality"]["max_rewrite_attempts"]
        min_score = self.cfg["quality"]["min_accept_score"]

        # Map context dict to build_chapter_writing_prompt keyword args
        chapter_outline = {
            "chapter_number": context.get("chapter_number", chapter_num),
            "title": context.get("chapter_title", ""),
            "synopsis": plan.get("synopsis", ""),
            "key_events": plan.get("key_events", []),
            "pov_character": context.get("pov_character", ""),
            "tone": plan.get("tone", ""),
            "chapter_goal": context.get("chapter_goal", ""),
        }
        prompt_kwargs = dict(
            chapter_outline=chapter_outline,
            target_words=context.get("target_word_count", 2500),
            writing_style=context.get("style", ""),
            world_context=_to_json_str(context.get("world", {})),
            character_context=_to_json_str(context.get("characters", [])),
            previous_summaries=_to_json_str(context.get("previous_summaries", [])),
            unresolved_clues=_to_json_str(context.get("unresolved_clues", [])),
        )

        best_content = ""
        best_score = 0.0

        for attempt in range(1, max_retries + 1):
            # Build prompt (include review feedback on retry)
            if attempt == 1:
                prompt = build_chapter_writing_prompt(**prompt_kwargs)
            else:
                base = build_chapter_writing_prompt(**prompt_kwargs)
                prompt = (
                    f"{base}\n\n"
                    f"=== REWRITE INSTRUCTIONS (attempt {attempt}) ===\n"
                    f"Rewrite the chapter addressing these issues:\n"
                    f"{_to_json_str(self._last_review_feedback)}\n\n"
                    f"Generate the complete revised chapter below."
                )

            result = self.client.generate_chapter(
                prompt,
                system_prompt=SYSTEM_PROMPT_NOVELIST,
                temperature=self.cfg["quality"]["temperature_creative"],
                max_tokens=self.cfg["quality"]["max_tokens_creative"],
            )
            self._track_cost(result)
            content = result.text

            # Warn if content is suspiciously short or empty
            if not content or len(content.strip()) < 50:
                logger.warning(
                    f"Chapter {chapter_num} attempt {attempt}: "
                    f"content too short ({len(content.strip())} chars), "
                    f"stop_reason={result.stop_reason}"
                )

            # Quality review
            review = self._review_chapter(content, chapter_num, plan)
            score = review.get("overall_score", 0.0)
            logger.info(f"      attempt {attempt} → score={score}/10  (min={min_score})")

            # Keep best
            if score >= best_score:
                best_score = score
                best_content = content

            if score >= min_score:
                return content

            self._last_review_feedback = review

        # Exhausted retries – use best
        logger.warning(
            f"  ⚠  Chapter {chapter_num} max retries exhausted; "
            f"keeping best version (score={best_score}/10)"
        )
        return best_content

    # ------------------------------------------------------------------
    # Phase 6 — Chapter Summary
    # ------------------------------------------------------------------

    def _summarize_chapter(self, content: str, chapter_num: int, chapter_title: str = "") -> dict:
        """Generate a structured summary of a chapter."""
        prompt = build_chapter_summary_prompt(content, chapter_num, chapter_title=chapter_title)
        result = self.client.generate(
            prompt,
            system_prompt=SYSTEM_PROMPT_SUMMARIZER,
            temperature=self.cfg["quality"]["temperature_analytical"],
            max_tokens=self.cfg["quality"]["max_tokens_analytical"],
        )
        self._track_cost(result)
        try:
            summary = extract_json(result.text, prefer_object=True)
        except (ValueError, json.JSONDecodeError) as e:
            logger.warning(f"Chapter {chapter_num} summary JSON extraction failed: {e}")
            summary = {}
        summary.setdefault("chapter_number", chapter_num)
        return summary

    # ------------------------------------------------------------------
    # Phase 7 — Quality Review
    # ------------------------------------------------------------------

    def _review_chapter(
        self, content: str, chapter_num: int, chapter_outline: dict | None = None
    ) -> dict:
        """Score a chapter across multiple quality dimensions."""
        prompt = build_quality_review_prompt(
            chapter_content=content,
            chapter_number=chapter_num,
            chapter_outline=chapter_outline,
            character_context=_to_json_str(self.characters),
            world_context=_to_json_str(self.world),
            previous_summaries=_to_json_str(self.chapter_summaries[-3:]),
        )
        result = self.client.generate(
            prompt,
            system_prompt=SYSTEM_PROMPT_REVIEWER,
            temperature=self.cfg["quality"]["temperature_analytical"],
            max_tokens=self.cfg["quality"]["max_tokens_analytical"],
        )
        self._track_cost(result)
        try:
            return extract_json(result.text, prefer_object=True)
        except (ValueError, json.JSONDecodeError) as e:
            logger.warning(f"Chapter {chapter_num} review JSON extraction failed: {e}")
            return {"overall_score": 7.0, "scores": {}, "issues": [], "requires_rewrite": False}

    # ------------------------------------------------------------------
    # Phase 8 — Export
    # ------------------------------------------------------------------

    def _export_novel(self) -> Path:
        """Assemble all chapters into the final Markdown file."""
        return self.fs.export_full_novel(self.novel)

    # ------------------------------------------------------------------
    # State management helpers
    # ------------------------------------------------------------------

    def _update_clues(
        self, new_ids: list[str], resolved_ids: list[str]
    ) -> None:
        """Track active plot threads across chapters.

        Args:
            new_ids: Clue IDs introduced in this chapter.
            resolved_ids: Clue IDs resolved in this chapter.
        """
        # Remove resolved clues
        self.unresolved_clues = [
            c
            for c in self.unresolved_clues
            if c.get("id", "") not in resolved_ids
        ]
        # Add new clues (avoid duplicates)
        existing = {c.get("id", "") for c in self.unresolved_clues}
        for clue_id in new_ids:
            if clue_id and clue_id not in existing:
                self.unresolved_clues.append({"id": clue_id, "status": "active"})

    def _update_character_states(self, state_changes: dict) -> None:
        """Apply character state changes extracted from a chapter summary."""
        if not state_changes:
            return
        for char in self.characters:
            char_id = char.get("character_id", "")
            if char_id in state_changes:
                prev = char.get("current_state", {})
                char.setdefault("state_history", []).append(prev)
                char["current_state"] = {
                    "description": state_changes[char_id],
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def _save_checkpoint(self, name: str) -> None:
        """Persist agent state to a JSON checkpoint file."""
        if not self.cfg["checkpoints"]["enabled"]:
            return

        ckpt_dir = Path(self.cfg["checkpoints"]["dir"])
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "novel": self.novel.model_dump(mode="json"),
            "requirements": self.requirements,
            "world": self.world,
            "characters": self.characters,
            "outline": self.outline,
            "chapter_summaries": self.chapter_summaries,
            "unresolved_clues": self.unresolved_clues,
            "total_cost_usd": self.total_cost_usd,
        }
        path = ckpt_dir / f"{name}.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.debug(f"  💾 checkpoint → {path}")

    # ------------------------------------------------------------------
    # Cost tracking
    # ------------------------------------------------------------------

    def _track_cost(self, result: GenerationResult) -> None:
        """Accumulate token costs from a generation result.

        Checks against the per-run budget (novel.budget_usd) and warns
        if it is exceeded, raising RuntimeError when the hard limit is
        surpassed.
        """
        if result.usage is None:
            return

        self.total_cost_usd += result.usage.total_cost_usd

        budget = getattr(self.novel, "budget_usd", None)
        if budget is not None and budget > 0:
            warn_at = budget * 0.8
            if self.total_cost_usd >= budget:
                raise RuntimeError(
                    f"Budget exceeded: ${self.total_cost_usd:.4f} >= ${budget:.4f}. "
                    f"Run with --budget <higher-value> to increase the limit."
                )
            if self.total_cost_usd >= warn_at:
                logger.warning(
                    f"⚠ Cost ${self.total_cost_usd:.4f} approaching budget ${budget:.4f} "
                    f"({self.total_cost_usd / budget * 100:.0f}%)"
                )
