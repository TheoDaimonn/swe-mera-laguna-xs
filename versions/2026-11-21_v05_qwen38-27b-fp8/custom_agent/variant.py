"""Build variant of the agent.

submission.yaml carries only `agent` and `model`, so per-submission behaviour
is selected here. scripts/make_submission.sh rewrites ACTIVE in the packed copy.
"""

from __future__ import annotations

from typing import Any

PRESETS: dict[str, dict[str, Any]] = {
    # v0.4: tool-call recovery from text, whitespace-tolerant str_replace,
    # syntax check after every edit, elision of old tool outputs before
    # dropping turns.
    "v04": {
        "text_tool_calls": True,
        "fuzzy_edit": True,
        "auto_check": True,
        "elide_outputs": True,
        "profile_overrides": {},
    },
    # v0.4 with lighter thinking, as insurance against the 30-minute limit
    # when 10 tasks share 3 GPUs.
    "v04-fast": {
        "text_tool_calls": True,
        "fuzzy_edit": True,
        "auto_check": True,
        "elide_outputs": True,
        "profile_overrides": {
            "qwen38-27b-fp8": {
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
                "phase_kwargs": {},
            },
            "ornith-1.5-122b-nvfp4": {
                "phase_kwargs": {"explore": {"enable_thinking": False}},
            },
        },
    },
    # v0.4 plus one review call with a fresh context at the first submit:
    # the reviewer sees only the issue, the diff and recent command outputs.
    "v05-review": {
        "text_tool_calls": True,
        "fuzzy_edit": True,
        "auto_check": True,
        "elide_outputs": True,
        "fresh_review": True,
        "profile_overrides": {},
    },
    # v0.3 behaviour.
    "v03": {
        "text_tool_calls": False,
        "fuzzy_edit": False,
        "auto_check": False,
        "elide_outputs": False,
        "profile_overrides": {},
    },
}

ACTIVE = "v05-review"
VARIANT: dict[str, Any] = PRESETS[ACTIVE]


def feature(name: str) -> bool:
    return bool(VARIANT.get(name))
