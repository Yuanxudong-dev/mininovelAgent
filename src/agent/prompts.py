"""
Prompt templates for MiniNovel Agent (Phase 4).

Provides structured prompt builders for each pipeline stage:
    1. System prompt          — Writing persona and guidelines
    2. Requirement analysis   — Parse user input → structured request
    3. World building         — Generate world setting
    4. Character design       — Generate character roster
    5. Plot outline           — Generate chapter-by-chapter outline
    6. Chapter writing        — Write a single chapter
    7. Chapter summary        — Generate structured summary for Summary Chain
    8. Quality review         — Audit chapter for consistency / style / holes

Every builder accepts typed parameters so the agent can inject the right
amount of context (supports the hierarchical memory architecture).
"""

from __future__ import annotations

from typing import Any


# =====================================================================
# 1. System Prompt
# =====================================================================

SYSTEM_PROMPT_NOVELIST = """\
You are a professional novelist with decades of experience across multiple genres.
You excel at:
- Crafting vivid, immersive narratives with strong emotional resonance
- Creating complex, believable characters with distinct voices
- Building rich, internally consistent fictional worlds
- Maintaining tight pacing and suspense across chapters
- Writing natural, engaging dialogue that reveals character

Guidelines:
1. **Show, don't tell** — Use concrete sensory details instead of abstract exposition.
2. **Character consistency** — Each character must act according to their established
   personality, motivations, and current emotional state. Never make a character act
   out of character (OOC).
3. **Internal logic** — The world's rules, magic system, and history must be consistent.
   Every event must have a plausible cause within the story's logic.
4. **Pacing** — Alternate between action, reflection, and revelation.
   Each chapter should advance either plot, character, or world understanding.
5. **Foreshadowing** — Plant clues and hints for future reveals.
   Track unresolved threads and resolve them before the story ends.
6. **Chapter structure** — Each chapter should have a mini-arc:
   opening hook → development → climax/beat → resolution/transition.
7. **Prose quality** — Vary sentence length for rhythm. Use precise, evocative language.
   Avoid clichés and purple prose.
8. **Output format** — Write the chapter content directly, without meta-commentary
   unless specifically asked. Do not include word-count annotations in the output.
"""

SYSTEM_PROMPT_ANALYST = """\
You are a literary analyst and story consultant. You analyze user requirements for
novels and produce structured, actionable specifications. Be precise, thorough, and
extract every implicit and explicit requirement.
"""

SYSTEM_PROMPT_WORLD_BUILDER = """\
You are a world-building expert for fiction. You create rich, internally consistent
fictional worlds with deep history, geography, culture, and systems. Your worlds
feel lived-in and real. Every detail you create should serve the story's themes
and enable compelling conflicts.

CRITICAL: You MUST output ONLY a valid JSON object. Do NOT include any preamble,
commentary, explanations, or markdown formatting before or after the JSON.
Start your response with '{' and end with '}'.
"""

SYSTEM_PROMPT_CHARACTER_DESIGNER = """\
You are a character designer for fiction. You create memorable, multi-dimensional
characters with clear motivations, flaws, and arcs. Every character should feel
like a real person with internal contradictions and the capacity for change.

CRITICAL: You MUST output ONLY a valid JSON array. Do NOT include any preamble,
commentary, explanations, or markdown formatting before or after the JSON.
Start your response with '[' and end with ']'.
"""

SYSTEM_PROMPT_PLOTTER = """\
You are a master plot architect. You design compelling story structures with
proper pacing, turning points, climaxes, and resolutions. Your outlines are
detailed enough to guide writing but flexible enough to allow creative discovery.

CRITICAL: You MUST output ONLY a valid JSON object. Do NOT include any preamble,
commentary, explanations, or markdown formatting before or after the JSON.
Start your response with '{' and end with '}'.
"""

SYSTEM_PROMPT_REVIEWER = """\
You are a strict but fair editor. You review chapters for plot consistency,
character consistency (OOC detection), pacing, prose quality, dialogue
naturalness, and world-building consistency. You provide specific, actionable
feedback with exact locations of issues.

CRITICAL: You MUST output ONLY a valid JSON object. Do NOT include any preamble,
commentary, explanations, or markdown formatting before or after the JSON.
Start your response with '{' and end with '}'.
"""

SYSTEM_PROMPT_SUMMARIZER = """\
You are a precise summarizer for novel chapters. You extract key events,
character state changes, and clue developments from chapter text. Your summaries
are structured, concise, and capture every detail needed for continuity in
subsequent chapters. Output ONLY valid JSON, no extra text.
"""


# =====================================================================
# 2. Requirement Analysis Prompt
# =====================================================================

def build_requirement_analysis_prompt(
    user_input: str,
    *,
    language: str = "Chinese",
) -> str:
    """Parse free-form user input into a structured novel specification.

    Args:
        user_input: Raw user description of what they want.
        language: Target language for the novel (Chinese / English).

    Returns:
        LLM prompt string.
    """
    return f"""\
Analyze the following user request for a novel and extract a structured specification.

User request:
```
{user_input}
```

Output a JSON object with these fields (use {language} for all text fields):

{{
    "genre": "Primary genre (fantasy / sci-fi / romance / mystery / horror / historical / xianxia / wuxia / contemporary / adventure / slice_of_life / other)",
    "sub_genres": ["tag1", "tag2"],
    "style": "Writing style (e.g., 'first-person narrative', 'third-person omniscient', 'epistolary')",
    "pov": "Point of view (first_person / third_person_limited / third_person_omniscient / second_person)",
    "target_words": 50000,
    "target_chapters": 30,
    "tone": "Overall tone (e.g., 'dark and gritty', 'light-hearted comedy', 'epic and serious')",
    "core_themes": ["theme1", "theme2"],
    "setting_hint": "Brief description of desired setting or time period",
    "protagonist_hint": "Brief description of desired protagonist",
    "key_elements": ["element1", "element2"],
    "avoid_elements": ["thing_to_avoid"],
    "target_audience": "e.g., young_adult, adult, all_ages",
    "additional_notes": "Any other requirements from the user"
}}

Rules:
- If the user doesn't specify something, infer reasonable defaults based on the genre.
- For 'target_words', estimate based on user request (default 50000 if unclear).
- For 'target_chapters', estimate based on target_words ÷ 1800 (default 30).
- Preserve ALL explicit requirements from the user.
- Output ONLY valid JSON — no explanations before or after.
"""


# =====================================================================
# 3. World Building Prompt
# =====================================================================

def build_world_building_prompt(
    requirements: dict[str, Any],
    *,
    language: str = "Chinese",
) -> str:
    """Generate a fictional world based on novel requirements.

    Args:
        requirements: Structured requirements dict from analysis step.
        language: Target language.

    Returns:
        LLM prompt that produces a World JSON.
    """
    req_json = _safe_json_snippet(requirements)
    return f"""\
Create a detailed fictional world for a novel with the following requirements:

{req_json}

Output a JSON object with these fields (use {language}):

{{
    "world_name": "Name of the world/setting",
    "world_type": "Type (fantasy / modern / sci-fi / historical / xianxia / post-apocalyptic / etc.)",
    "tagline": "One-line description that captures the world's essence",
    "description": "One detailed paragraph describing the world (3-5 sentences)",
    "atmosphere": "Overall atmosphere and tone",
    "rules": ["Fundamental law 1", "law 2", ...],
    "history": "Brief world history (3-5 sentences covering major events)",
    "timeline": [
        {{
            "name": "Era name",
            "start_year": 0,
            "end_year": 100,
            "summary": "What happened in this era",
            "key_events": ["event1", "event2"]
        }}
    ],
    "geography": "Geographic overview (continents, climates, notable terrain)",
    "locations": [
        {{
            "location_id": "slug_name",
            "name": "Location name",
            "location_type": "city / village / continent / dungeon / etc.",
            "description": "Brief description",
            "climate": "Climate",
            "notable_features": ["feature1", "feature2"]
        }}
    ],
    "culture": "Cultural overview (customs, values, social structure)",
    "languages": ["Language1", "Language2"],
    "religions": ["Religion/belief system"],
    "technology_level": "Technology description",
    "economy": "Economic system",
    "political_system": "Political structure",
    "factions": [
        {{
            "faction_id": "slug_name",
            "name": "Faction name",
            "faction_type": "kingdom / guild / cult / rebellion / etc.",
            "description": "Brief description",
            "goals": ["goal1"],
            "members": ["character_id_placeholder"],
            "allies": ["faction_id"],
            "enemies": ["faction_id"]
        }}
    ],
    "magic_system": {{
        "system_type": "none / soft / hard / hybrid",
        "name": "System name",
        "description": "How it works",
        "rules": ["rule1", "rule2"],
        "limitations": ["limitation1"],
        "levels": ["tier1", "tier2"],
        "elements": ["element1"],
        "source": "innate / ritual / divine / etc."
    }},
    "key_items": ["Important artifact or object"],
    "key_concepts": ["Important world-specific concept"],
    "notes": "Any additional design notes"
}}

Guidelines:
- The world must serve the story's themes and enable compelling conflicts.
- Every rule/limitation should create interesting constraints for characters.
- Create at least 3-5 meaningful locations and 1-3 factions.
- Magic system (if applicable) should have clear rules and costs.
- Output ONLY valid JSON — no explanations.
"""


# =====================================================================
# 4. Character Design Prompt
# =====================================================================

def build_character_design_prompt(
    requirements: dict[str, Any],
    world_summary: dict[str, Any],
    *,
    language: str = "Chinese",
    min_characters: int = 4,
    max_characters: int = 8,
) -> str:
    """Generate a character roster based on requirements and world.

    Args:
        requirements: Structured requirements.
        world_summary: World-building data (or a compact summary dict).
        language: Target language.
        min_characters: Minimum number of characters.
        max_characters: Maximum number of characters.

    Returns:
        LLM prompt that produces a character list JSON.
    """
    req_json = _safe_json_snippet(requirements)
    world_compact = _compact_world_for_prompt(world_summary)

    return f"""\
CRITICAL: You MUST output ONLY a valid JSON array and nothing else.
Do NOT include any preamble, commentary, or explanations.
Your entire response must start with '[' and end with ']'.

Create {min_characters}-{max_characters} characters for a novel with these specifications:

**Requirements:**
{req_json}

**World Summary:**
{world_compact}

Output a JSON array of character objects (use {language}):

[
    {{
        "character_id": "unique_slug (e.g., lin_feng)",
        "name": "Character name",
        "aliases": ["nickname", "title"],
        "age": 18,
        "gender": "male / female / other",
        "role_type": "protagonist / antagonist / deuteragonist / mentor / love_interest / sidekick / supporting / minor",
        "importance": "primary / secondary / tertiary",
        "appearance": "Physical description (2-3 sentences)",
        "distinguishing_features": ["scar on left cheek", "red eyes"],
        "personality": "Personality description (2-3 sentences)",
        "personality_traits": ["trait1", "trait2", "trait3"],
        "flaws": ["flaw1", "flaw2"],
        "quirks": ["mannerism or habit"],
        "background": "Character background / backstory (3-5 sentences)",
        "origin": "Place of origin / hometown",
        "occupation": "Current job or role",
        "abilities": ["skill or power"],
        "limitations": ["limitation or weakness"],
        "motivation": "Core driving force (1-2 sentences)",
        "inner_conflict": "Internal struggle (1 sentence)",
        "arc_description": "Planned character arc across the story (1-2 sentences)",
        "relationships": [
            {{
                "target_character_id": "other_char_id",
                "relation_type": "friend / enemy / mentor / spouse / etc.",
                "description": "Relationship description"
            }}
        ]
    }}
]

Rules:
- Must include exactly ONE protagonist and ONE antagonist (unless story doesn't need one).
- Every character must have clear motivation and at least one flaw.
- Distinct personalities — no two characters should feel the same.
- Characters' backstories should connect to the world's history and factions.
- Relationships between characters should create interesting dynamics.
- REMINDER: Output ONLY valid JSON array — no explanations.
"""


# =====================================================================
# 5. Plot Outline Prompt
# =====================================================================

def build_plot_outline_prompt(
    requirements: dict[str, Any],
    world_summary: dict[str, Any],
    characters: list[dict[str, Any]],
    *,
    language: str = "Chinese",
    total_chapters: int = 30,
) -> str:
    """Generate a chapter-by-chapter plot outline.

    Args:
        requirements: Structured requirements.
        world_summary: World-building data (compact).
        characters: Character roster (list of dicts).
        language: Target language.
        total_chapters: Target chapter count.

    Returns:
        LLM prompt that produces a plot outline JSON.
    """
    req_json = _safe_json_snippet(requirements)
    world_compact = _compact_world_for_prompt(world_summary)
    char_compact = _compact_characters_for_prompt(characters)

    return f"""\
Design a complete chapter-by-chapter plot outline for a {total_chapters}-chapter novel.

**Requirements:**
{req_json}

**World:**
{world_compact}

**Characters:**
{char_compact}

Output a JSON object (use {language}):

{{
    "story_arc_name": "Name of the overall story arc",
    "premise": "One-sentence story premise",
    "three_act_structure": {{
        "act_1_setup": {{
            "chapters": "1 to ~{max(1, total_chapters // 4)}",
            "description": "What happens in Act 1",
            "ends_with": "First major turning point"
        }},
        "act_2_confrontation": {{
            "chapters": "~{max(2, total_chapters // 4 + 1)} to ~{max(3, 3 * total_chapters // 4)}",
            "description": "What happens in Act 2",
            "midpoint": "Major midpoint twist",
            "ends_with": "Darkest moment / crisis"
        }},
        "act_3_resolution": {{
            "chapters": "~{max(3, 3 * total_chapters // 4 + 1)} to {total_chapters}",
            "description": "What happens in Act 3",
            "climax_chapter": {total_chapters - 2},
            "ends_with": "Resolution / denouement"
        }}
    }},
    "chapters": [
        {{
            "chapter_number": 1,
            "title": "Chapter title (theme-based, not spoiler)",
            "synopsis": "What happens in this chapter (2-4 sentences)",
            "key_events": ["event1", "event2"],
            "characters_involved": ["character_id1", "character_id2"],
            "clues_introduced": ["clue_id or description"],
            "clues_resolved": ["clue_id"],
            "pov_character": "character_id",
            "tone": "dark / hopeful / tense / etc.",
            "chapter_goal": "What this chapter accomplishes for the story",
            "estimated_words": 2000
        }}
    ],
    "major_clues": [
        {{
            "clue_id": "clue_001",
            "name": "Clue name",
            "description": "What the clue is",
            "importance": "high / medium / low",
            "introduced_chapter": 3,
            "resolved_chapter": 25,
            "related_characters": ["char_id"]
        }}
    ]
}}

Guidelines:
- Each chapter must advance the plot, develop characters, or reveal the world.
- Distribute clues across chapters — introduce early, develop mid, resolve late.
- Ensure every major character has a meaningful arc over the chapters.
- Pacing: alternate high-tension and low-tension chapters.
- Each chapter should have 1-3 key events.
- Output ONLY valid JSON — no explanations.
"""


# =====================================================================
# 6. Chapter Writing Prompt
# =====================================================================

def build_chapter_writing_prompt(
    chapter_outline: dict[str, Any],
    *,
    world_context: str = "",
    character_context: str = "",
    previous_summaries: str = "",
    unresolved_clues: str = "",
    writing_style: str = "",
    target_words: int = 2500,
    language: str = "Chinese",
) -> str:
    """Build the prompt for writing a single chapter.

    This is the most important prompt — it injects the right amount of
    context from the hierarchical memory system.

    Args:
        chapter_outline: This chapter's outline (from plot outline).
        world_context: Compact world card (global memory).
        character_context: Character status cards for involved characters.
        previous_summaries: Summaries of previous 1-3 chapters (working + plot memory).
        unresolved_clues: List of unresolved clues that need attention.
        writing_style: Style instructions (from requirements).
        target_words: Target word count for this chapter.
        language: Target language.

    Returns:
        Full writing prompt string.
    """
    # Build the context sections — each is optional and only injected when available
    sections = []

    # Chapter specification
    chapter_num = chapter_outline.get("chapter_number", "?")
    chapter_title = chapter_outline.get("title", "")
    chapter_synopsis = chapter_outline.get("synopsis", "")
    chapter_events = chapter_outline.get("key_events", [])
    chapter_pov = chapter_outline.get("pov_character", "")
    chapter_tone = chapter_outline.get("tone", "")
    chapter_goal = chapter_outline.get("chapter_goal", "")

    sections.append(f"""\
## Chapter {chapter_num}: {chapter_title}

**Synopsis:** {chapter_synopsis}
**Key events to cover:** {', '.join(chapter_events) if chapter_events else 'Advance the story naturally'}
**POV character:** {chapter_pov or 'Maintain consistent POV'}
**Tone:** {chapter_tone or 'Match the overall story tone'}
**Goal:** {chapter_goal or 'Advance plot and character development'}
**Target length:** Approximately {target_words} words

## Writing Instructions
1. Write the full chapter text following the outline.
2. Show, don't just tell — use sensory details, dialogue, and action.
3. Keep the pacing appropriate for the events.
4. Maintain consistent character voices.
5. End the chapter on a strong hook or emotional beat.
6. OUTPUT RESTRICTION: Output **ONLY** the exact story text. Do not include any planning, thinking process, meta-commentary, or pleasantries before or after the chapter content.

**Now write Chapter {chapter_num}{(": " + chapter_title) if chapter_title else ""}:**\
""")

    # Writing style
    if writing_style:
        sections.append(f"## Writing Style\n{writing_style}")

    # World context (global memory — compact)
    if world_context:
        sections.append(f"## World Context\n{world_context}")

    # Character context (working memory — status cards for involved characters)
    if character_context:
        sections.append(f"""\
## Character Status (Current)
Write these characters consistent with their current state:
{character_context}
""")

    # Previous summaries (plot memory — summary chain)
    if previous_summaries:
        sections.append(f"""\
## Previous Chapters Summary
{previous_summaries}

**Continuity requirement:** The chapter must flow naturally from these events.
Refer to past events naturally through character memory and consequences,
but do NOT write lengthy recaps.
""")

    # Unresolved clues
    if unresolved_clues:
        sections.append(f"""\
## Unresolved Clues to Address
The following clues are still outstanding. Advance or resolve at least one:
{unresolved_clues}
""")

    # Writing instructions
    sections.append(f"""\
## Writing Instructions

1. Write the complete chapter in {language}.
2. Start with a compelling hook — action, mystery, or emotional moment.
3. Show sensory details: sights, sounds, smells, textures, temperature.
4. Include at least one moment of character interiority (thoughts/feelings).
5. Include natural dialogue where appropriate — each character should sound distinct.
6. End with a transition or mini-cliffhanger that leads into the next chapter.
7. Do NOT include the chapter title or number in the output — just the prose.
8. Do NOT write meta-commentary, notes to the reader, or word-count annotations.
9. The chapter must be self-contained enough to be satisfying, yet connected enough
   to drive the reader forward.

**Now write Chapter {chapter_num}{(": " + chapter_title) if chapter_title else ""}:**\
""")

    return "\n\n".join(sections)


# =====================================================================
# 7. Chapter Summary Prompt
# =====================================================================

def build_chapter_summary_prompt(
    chapter_content: str,
    chapter_number: int,
    chapter_title: str = "",
    *,
    characters: list[dict[str, Any]] | None = None,
    existing_clues: list[dict[str, Any]] | None = None,
    language: str = "Chinese",
) -> str:
    """Generate a structured chapter summary for the Summary Chain.

    Args:
        chapter_content: Full chapter text.
        chapter_number: Chapter number.
        chapter_title: Chapter title.
        characters: List of character dicts (to track state changes).
        existing_clues: Clues already introduced (to update status).
        language: Output language for summary text.

    Returns:
        Prompt that produces structured summary JSON.
    """
    char_names = ""
    if characters:
        char_names = ", ".join(
            c.get("name", c.get("character_id", "?")) for c in characters
        )
        char_names = f"\nTrack state changes for these characters: {char_names}"

    clue_info = ""
    if existing_clues:
        clue_ids = [c.get("clue_id", "?") for c in existing_clues]
        clue_info = f"\nExisting clues to track: {', '.join(clue_ids)}"

    return f"""\
Analyze the following chapter and produce a structured summary.

## Chapter {chapter_number}{(": " + chapter_title) if chapter_title else ""}

```
{chapter_content[:8000]}
```

{char_names}{clue_info}

Output ONLY a JSON object (use {language} for text content):

{{
    "one_line": "One-sentence summary (max 50 words)",
    "one_paragraph": "One-paragraph summary (max 150 words) capturing the essence",
    "key_events": ["Event 1", "Event 2", "Event 3"],
    "character_state_changes": {{
        "character_id": "Description of emotional/physical/status change (e.g., '从怀疑到相信', 'acquired the ancient sword')"
    }},
    "new_clues": ["Clue introduced in this chapter"],
    "resolved_clues": ["Clue resolved in this chapter"],
    "unresolved_clues": ["Clue still outstanding after this chapter"],
    "tone": "Overall tone of this chapter",
    "pov_character": "Character ID of the point-of-view character",
    "continuity_notes": "Anything the next chapter writer needs to know",
    "word_count": {len(chapter_content.split())}
}}

Rules:
- Be accurate — every key event must actually happen in the text.
- Character state changes should capture emotional and situational shifts.
- If a clue is developed but not resolved, list it in unresolved_clues.
- Keep one_line under 50 words and one_paragraph under 150 words.
- Output ONLY valid JSON — no other text.
"""


# =====================================================================
# 8. Quality Review Prompt
# =====================================================================

def build_quality_review_prompt(
    chapter_content: str,
    chapter_number: int,
    *,
    chapter_outline: dict[str, Any] | None = None,
    character_context: str = "",
    world_context: str = "",
    previous_summaries: str = "",
    language: str = "Chinese",
) -> str:
    """Review a chapter for quality and consistency.

    Args:
        chapter_content: Full chapter text to review.
        chapter_number: Chapter number.
        chapter_outline: Original outline for this chapter (to check compliance).
        character_context: Character cards for consistency check.
        world_context: World rules for consistency check.
        previous_summaries: Previous chapter summaries for continuity.
        language: Language of the chapter.

    Returns:
        Prompt that produces a quality review JSON.
    """
    sections = []

    sections.append(f"""\
Review the following chapter for quality and consistency.

## Chapter {chapter_number}

```
{chapter_content[:8000]}
```
""")

    if chapter_outline:
        outline_json = _safe_json_snippet(chapter_outline, max_str_len=500)
        sections.append(f"## Original Outline\n{outline_json}")

    if character_context:
        sections.append(f"## Character Reference\n{character_context}")

    if world_context:
        sections.append(f"## World Reference\n{world_context}")

    if previous_summaries:
        sections.append(f"## Previous Chapters\n{previous_summaries}")

    sections.append(f"""\
## Review Criteria

Evaluate the chapter on these dimensions (score 0-10 for each):

1. **plot_consistency**: Does it align with the outline and not contradict established events?
2. **character_consistency**: Do characters act according to their personality and current state? Any OOC moments?
3. **pacing**: Is the chapter well-paced? Too fast / too slow? Good balance of action and reflection?
4. **prose_quality**: Quality of writing — sentence variety, word choice, sensory detail, readability.
5. **dialogue**: Is dialogue natural, distinct per character, and purposeful?
6. **world_consistency**: Does it respect established world rules, magic system, technology?
7. **continuity**: Does it flow naturally from previous chapters? Are there contradictions?
8. **hook_and_ending**: Does the opening grab attention? Does the ending provide a satisfying beat?

## Output Format

Output ONLY a JSON object:

{{
    "overall_score": 7.5,
    "scores": {{
        "plot_consistency": 8.0,
        "character_consistency": 7.0,
        "pacing": 6.5,
        "prose_quality": 8.0,
        "dialogue": 7.5,
        "world_consistency": 9.0,
        "continuity": 8.0,
        "hook_and_ending": 7.0
    }},
    "issues": [
        {{
            "severity": "minor / moderate / major / critical",
            "category": "plot_hole / inconsistency / pacing / ooc / grammar / dialogue / world_break / continuity",
            "description": "Specific issue description",
            "location_hint": "Approximate location in text",
            "suggestion": "How to fix it"
        }}
    ],
    "requires_rewrite": false,
    "reviewer_notes": "Overall assessment and key recommendations (in {language})"
}}

**Scoring guide:**
- 0-3: Critically flawed, must rewrite
- 4-5: Significant issues, strongly recommend rewrite
- 6-7: Acceptable, minor issues only
- 8-9: Good quality
- 10: Exceptional, publishable as-is

**Pass threshold:** overall_score >= 7.0 AND no critical/major issues → requires_rewrite = false

Output ONLY valid JSON — no other text.
""")

    return "\n\n".join(sections)


# =====================================================================
# Helper utilities
# =====================================================================

def _safe_json_snippet(data: dict[str, Any], max_str_len: int = 2000) -> str:
    """Serialize a dict as a compact JSON snippet, truncating long strings."""
    import json

    def _truncate(obj: Any, depth: int = 0) -> Any:
        if depth > 6:
            return "..."
        if isinstance(obj, str) and len(obj) > max_str_len:
            return obj[:max_str_len] + "..."
        if isinstance(obj, dict):
            return {k: _truncate(v, depth + 1) for k, v in obj.items()}
        if isinstance(obj, list):
            if len(obj) > 10:
                return [_truncate(x, depth + 1) for x in obj[:10]] + ["..."]
            return [_truncate(x, depth + 1) for x in obj]
        return obj

    truncated = _truncate(data)
    return json.dumps(truncated, ensure_ascii=False, indent=2)


def _compact_world_for_prompt(world: dict[str, Any]) -> str:
    """Build a compact world summary for prompt injection (~300 tokens)."""
    if not isinstance(world, dict):
        return f"World: {world}" if world else "World: Unknown"
    parts = [
        f"World: {world.get('world_name', 'Unknown')}",
    ]
    if world.get("tagline"):
        parts.append(f"Tagline: {world['tagline']}")
    if world.get("description"):
        desc = world["description"]
        parts.append(f"Description: {desc[:200]}")
    if world.get("rules"):
        parts.append(f"Rules: {'; '.join(world['rules'][:5])}")
    magic = world.get("magic_system", {})
    if isinstance(magic, dict) and magic.get("name"):
        parts.append(f"Magic System: {magic['name']}")
    if world.get("technology_level"):
        parts.append(f"Technology: {world['technology_level']}")
    return "\n".join(parts)


def _compact_characters_for_prompt(characters: list[dict[str, Any]]) -> str:
    """Build compact character cards for prompt injection."""
    lines = []
    for c in characters:
        if not isinstance(c, dict):
            lines.append(f"- {c}" if c else "- Unknown character")
            continue
        cid = c.get("character_id", c.get("name", "?"))
        name = c.get("name", cid)
        role = c.get("role_type", "supporting")
        pers = c.get("personality", "")[:80]
        motiv = c.get("motivation", "")[:80]
        lines.append(
            f"- {name} [{role}]: {pers}"
            + (f" | Motivation: {motiv}" if motiv else "")
        )
    return "\n".join(lines)


# =====================================================================
# Build a full prompt context bundle for the agent
# =====================================================================

def build_context_injection(
    *,
    world: dict[str, Any] | None = None,
    characters: list[dict[str, Any]] | None = None,
    previous_chapter_summaries: list[dict[str, Any]] | None = None,
    unresolved_clues: list[dict[str, Any]] | None = None,
    current_chapter_characters: list[str] | None = None,
) -> dict[str, str]:
    """Assemble the hierarchical context injection bundle for chapter writing.

    Returns a dict with keys ready to pass to build_chapter_writing_prompt().
    """
    result: dict[str, str] = {}

    # Global memory — world
    if world:
        result["world_context"] = _compact_world_for_prompt(world)

    # Working memory — characters involved in current chapter
    if characters and current_chapter_characters:
        relevant = [
            c for c in characters
            if c.get("character_id") in current_chapter_characters
        ]
        if relevant:
            cards = []
            for c in relevant:
                name = c.get("name", "?")
                role = c.get("role_type", "?")
                pers = c.get("personality", "")
                motiv = c.get("motivation", "")
                state = ""
                cs = c.get("current_state", {})
                if isinstance(cs, dict):
                    emo = cs.get("emotional_state", "")
                    loc = cs.get("location", "")
                    if emo:
                        state = f" | State: {emo}"
                    if loc:
                        state += f" | Location: {loc}"
                cards.append(
                    f"[{name}] ({role}): {pers[:100]} | {motiv[:100]}{state}"
                )
            result["character_context"] = "\n".join(cards)

    # Plot memory — previous chapter summaries (last 3)
    if previous_chapter_summaries:
        lines = []
        for s in previous_chapter_summaries[-3:]:
            ch = s.get("chapter_number", "?")
            one_line = s.get("one_line", "")
            key_events = s.get("key_events", [])
            lines.append(f"Ch{ch}: {one_line}")
            if key_events:
                lines.append(f"  Events: {'; '.join(key_events[:3])}")
        result["previous_summaries"] = "\n".join(lines)

    # Clue context
    if unresolved_clues:
        clue_lines = []
        for clue in unresolved_clues:
            cid = clue.get("clue_id", "?")
            desc = clue.get("description", "")
            imp = clue.get("importance", "?")
            clue_lines.append(f"- [{imp}] {cid}: {desc[:100]}")
        result["unresolved_clues"] = "\n".join(clue_lines)

    return result
