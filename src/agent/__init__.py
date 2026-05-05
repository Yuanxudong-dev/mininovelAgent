"""
Agent module for MiniNovel Agent.

Exports:
    Prompt builders (all 8 types)
    System prompts (8 role-specific system prompts)
    Context injection helper
"""

from .prompts import (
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
)

__all__ = [
    # System prompts
    "SYSTEM_PROMPT_NOVELIST",
    "SYSTEM_PROMPT_ANALYST",
    "SYSTEM_PROMPT_WORLD_BUILDER",
    "SYSTEM_PROMPT_CHARACTER_DESIGNER",
    "SYSTEM_PROMPT_PLOTTER",
    "SYSTEM_PROMPT_REVIEWER",
    "SYSTEM_PROMPT_SUMMARIZER",
    # Prompt builders
    "build_requirement_analysis_prompt",
    "build_world_building_prompt",
    "build_character_design_prompt",
    "build_plot_outline_prompt",
    "build_chapter_writing_prompt",
    "build_chapter_summary_prompt",
    "build_quality_review_prompt",
    # Helpers
    "build_context_injection",
]
