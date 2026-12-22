# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Template markers.** A `<!-- template-example: … -->` (or `# template-example: …`) comment marks a passage about the bundled example package; after adoption, rewrite it from the new code with the `adopt-template` skill.
- **Personal skills** from [jejagents](https://github.com/jejjohnson/jejagents), when installed in `~/.claude/skills/`, set the house style: `python-style` for any Python, `eman-style-math` for any maths, `code-sketch` for pseudocode, `eman-prose-tech` for prose in the maintainer's voice, `report` and then `gh-issue` to file an issue. Where a skill and the rules here disagree, the rules win.
- **Subagents** (`.claude/agents/`), both read-only, both used by `mypackage-review`; run them on any diff that adds code, once, before the pull request:
  - `reuse-reviewer`: does the diff re-implement something in `docs/api/capabilities.md` or a shared private helper?
  - `correctness-reviewer`: validation at the boundary, mutation of inputs, the fit / apply lifecycle, numeric edge cases, error types and messages, doctest accuracy, test tolerances (a general reviewer tuned to the example: replace it with one for your domain).
- **Partial test runs** need `--no-cov` (`addopts` turns coverage on and its 90 % gate fails any subset).
- **GitHub.** GraphQL is blocked in Claude sessions, so issues, sub-issue and blocked-by links go through REST (`gh api repos/...`, as `gh-issue`, `link-gh-issues` and `.github/scripts/link-issues.sh` do). When the `gh` CLI is unavailable, use the GitHub MCP tools for the same operations (PRs, issues, review threads, check runs).
- **Commits.** No `Co-Authored-By: Claude` trailer and no "Generated with Claude Code" line, unless the maintainer asks.
