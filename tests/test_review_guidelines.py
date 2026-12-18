"""Copilot's review instructions carry the current "Review guidelines" of AGENTS.md.

Codex and the plugin's reviewers read the section in ``AGENTS.md``; Copilot
reads ``.github/instructions/code-review.instructions.md``. A stale copy
gives Copilot different rules from the other reviewers.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


pytestmark = pytest.mark.docs


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "review_guidelines.py"
if not SCRIPT.is_file() or not (ROOT / "AGENTS.md").is_file():
    # A built distribution ships tests/ without the repository root.
    pytest.skip("scripts/review_guidelines.py is not present", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("review_guidelines", SCRIPT)
assert _spec is not None and _spec.loader is not None
review_guidelines = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(review_guidelines)

AGENTS = "# AGENTS.md\n\n## Review guidelines\n\n- one rule\n\n## Next\n\nother\n"


def test_copy_is_current() -> None:
    assert review_guidelines.main(check=True) == 0, (
        ".github/instructions/code-review.instructions.md is stale: run "
        "`uv run poe review-guidelines` and commit it."
    )


def test_section_stops_at_the_next_heading() -> None:
    assert review_guidelines.section(AGENTS) == "## Review guidelines\n\n- one rule"


def test_missing_heading_raises() -> None:
    with pytest.raises(ValueError, match="Review guidelines"):
        review_guidelines.section("# AGENTS.md\n")


def test_render_replaces_only_the_block() -> None:
    first = review_guidelines.render(AGENTS, "intro\n")
    changed = AGENTS.replace("one rule", "two rules")
    second = review_guidelines.render(changed, first.replace("intro", "kept"))
    assert second.startswith("kept\n")
    assert "two rules" in second
    assert "one rule" not in second


def test_render_creates_a_missing_file() -> None:
    text = review_guidelines.render(AGENTS, None)
    assert text.startswith('---\napplyTo: "**"\n---')
    assert "- one rule" in text
