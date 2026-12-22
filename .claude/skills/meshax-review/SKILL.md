---
name: meshax-review
description: Review a change or pull request in this repository against its own rules — CODE_REVIEW.md, the contracts in .claude/rules/code.md, reuse of what the package already provides, and numerical correctness (signs, conservation, both backends, gradients, doctest accuracy). Use when asked to review a diff, branch or PR in this repo.
---

# Review a change

1. **Get the diff** as `CODE_REVIEW.md` describes, or from the PR. Note which modules, tests and docs it touches.
2. **Reuse** — run the `reuse-reviewer` subagent on the diff: a second edge table, area formula or flux sum is the main way a package drifts from itself.
3. **Correctness** — run the `correctness-reviewer` subagent in parallel with step 2: signs, conservation, padding, both backends, gradients, the sphere, edge meshes, test tolerances.
4. **Contracts** — for each module touched, the rules under "The contracts" in `.claude/rules/code.md`: operators over `ControlVolumes`, schemes as frozen dataclasses, `check_orthogonal` where it is needed, extras imported inside the function, exceptions with two bases.
5. **Checklist** — the rest of `CODE_REVIEW.md` (public API, API page and `docs/api/index.md` row, capability index, MyST prose, tests and tiers), skipping what ruff, ty or the tests already enforce.
6. **House style** — the `python-style` review checklist if the skill is installed, otherwise "House style" in `.claude/rules/code.md`: docstring layout with a Unicode equation, comments above the line with the equation above each mathematical line, descriptive names, maths in the `eman-style-math` notation, `cyclopts` and `loguru` in new CLIs and scripts.
7. **Verify claims** — for anything you flag as a bug, run it (`uv run python -c "..."`) and report what it printed.

Report in the format `CODE_REVIEW.md` gives (overview, suggestions with priority, file, lines and a concrete change, summary).
