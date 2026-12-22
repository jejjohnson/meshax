# AGENTS.md

Standing instructions for **every** coding agent working in this repository (Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth: `CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

> **This repository is a template.** Passages that describe the bundled example package, `mypackage`, start with a `<!-- template-example: … -->` comment (`# template-example: …` in code and config). Each marker covers the section it opens, down to the next heading of the same level, unless it names a smaller scope. Marked passages are true of the example and must be rewritten from your own code when you adopt the template (the `adopt-template` skill walks through it; `grep -rn "template-example" .` lists them). Everything unmarked, here and in `.claude/rules/`, is a permanent rule.

## What this repo is

<!-- template-example: describe your package and its module map. -->

An opinionated Python package template (Python 3.12+, uv, ruff, ty, pytest, mystmd and MkDocs, release-please) that ships a real worked example, `mypackage`: a **dependency-free** library of descriptive statistics, smoothing filters and composable transforms over one-dimensional numeric series, with an `argparse` console script. It exists so every tool here has real code to operate on: mkdocstrings renders its docstrings, ty checks its annotations, the coverage gate measures its branches, and every docstring example runs as a doctest.

People build on a package like this, so **the package is a library of primitives**: new code composes what is here, and anything genuinely new lands where the next person will find and reuse it.

It is one package, `src/mypackage/`. The public API is `mypackage.__all__`, re-exported from `src/mypackage/__init__.py`, plus the `mypackage.cli` module (`main`, `build_parser`). Imports only point down this table:

| Module | Owns |
|---|---|
| `_typing.py` | PEP 695 `type Series = Sequence[float]`; the runtime-checkable `Transform` and `Fittable` protocols |
| `exceptions.py` | `MypackageError` and its subclasses `ValidationError` (also a `ValueError`), `EmptySeriesError`, `NotFittedError` (also a `RuntimeError`) |
| `utils.py` | The boundary validators `as_floats`, `require_non_empty`, `require_positive`; the generic `Window[T]` ring buffer; `timer` / `Elapsed` |
| `stats.py` | `summarize` → frozen `Summary`, `quantile`, `zscores`, streaming `RunningStats` (Welford) |
| `smoothing.py` | `moving_average`, `exponential_moving_average`, `median_filter`, the `Padding` boundary strategies |
| `transforms.py` | `Standardize`, `MinMaxScale` (fitted), `Clip`, `MovingAverage` (stateless), `Pipeline`, `chain` |
| `cli.py` | The `mypackage` console script (`summarize`, `smooth` subcommands), wired through `[project.scripts]` |

### Boundaries

<!-- template-example: this list only; replace it with your runtime dependencies, who builds on the package, and what it must never import. -->

- **No runtime dependencies** (`dependencies = []` in `pyproject.toml`): everything is the standard library. A new runtime dependency needs discussion; an optional one goes behind an extra and an in-function import that names the extra when it is missing.
- **The CLI is a thin shell.** `cli.py` parses arguments and formats output; the computation lives in the library modules, which never import `cli`.

Whatever the package, dependencies point one way. When other projects build on it, list them here and keep their imports working: a rename or removal of a public name goes through a deprecation (the old name keeps working with a `DeprecationWarning` that names the replacement for at least one release).

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | What it is built on, Reuse before you write, The contracts, House style: Python |
| `src/**`, `scripts/**`, `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/maths.md`](.claude/rules/maths.md) | Maths notation |
| `tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Prose and diagrams, Documentation |

## Reuse before you write

Before writing a helper, a validator, a statistic, a filter or a transform, find out whether it exists:

1. **Search the capability index.** [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every public name once, at its public home, grouped by the module that defines it, with a one-line summary. It is generated (`uv run poe capabilities`) and checked by `tests/test_capabilities.py`, so it is current.
2. **Search the private helpers** in the table of `.claude/rules/code.md`: several invariants live in exactly one place each.
3. **If it is missing, add it to the module that owns the concept**, at the lowest layer every caller can reach, not inline in the one caller you have today; a helper two modules need goes into `utils.py`.
4. **One object, one name.** A name means one thing across the package and its submodules (`tests/test_capabilities.py`); a deliberate exception is listed with its reason in `ALLOWED_SHARED_NAMES` in `scripts/capabilities.py`.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`. `adopt-template` turns a fresh copy of the template into your project. The maintainer's personal skills ([jejagents](https://github.com/jejjohnson/jejagents)) carry the house style in full; where one disagrees with a rule here, the rule wins.

<!-- template-example: this paragraph only; the plugin describes the example package. -->

Downstream users get the package's guidance through the Claude Code plugin in `plugins/mypackage/` (published by `.claude-plugin/marketplace.json`) and `docs/llms.txt` (copied to the site root by `ROOT_FILES` in `scripts/build_docs.py`); see `docs/agents.md`. When the public API or the headline usage changes, update `plugins/mypackage/skills/series-analysis-with-mypackage/` too: `tests/test_plugin_skill.py` runs its worked example, checks the numbers its prose quotes, and checks that every `mp.X` / `mypackage.X` it and the plugin reviewer name still exists.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`, `ls` and other non-Python commands need no `uv run`.

```bash
uv run poe                  # list every task (they live in [tool.poe.tasks] in pyproject.toml)
uv run poe install          # uv sync --all-groups + pre-commit hooks
uv run poe test             # the unit tier: unmarked tests + doctests, no coverage
uv run poe test-docs        # the docs tier: tests that read a README, a page or a notebook
uv run poe test-extended    # the slow and integration tests (CI runs them after the merge)
uv run poe test-cov         # every test with coverage and the 90 % gate
uv run poe lint             # ruff check .   (entire repo)
uv run poe format           # ruff format . && ruff check --fix .
uv run poe typecheck        # ty check src/mypackage scripts (what CI runs)
uv run poe check            # lint + format-check + typecheck + test-cov
uv run poe capabilities     # regenerate docs/api/capabilities.md
uv run poe docs             # build both docs halves into public/ and check every link
uv run poe docs-check       # strict validation of both halves, no themed render
uv run poe docs-api         # Zensical API reference only (zensical build --strict)
uv run poe docs-serve       # build, then serve public/ at :8000
uv run poe precommit        # every pre-commit hook on every file
uv run poe build            # wheel + sdist into dist/
```

Extra arguments after a task name are passed to its command (`uv run poe test tests/test_stats.py -k summarize`).

`addopts` turns coverage on, and a partial run never reaches the 90 % gate, so pass `--no-cov` when running part of the suite:

```bash
uv run pytest --no-cov tests/test_stats.py::TestSummarize::test_known_values -v
```

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test` and `uv run poe test-docs`: zero failures (doctests included).
2. `uv run --group lint ruff check .`: the **entire** repo, which includes `tests/`, `scripts/` and the code cells of `docs/notebooks/*.ipynb`. Never lint a subdirectory: `ruff check src/mypackage/` misses errors CI catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (`ty check src/mypackage scripts`, as CI runs it).
5. After changing a public API: `uv run poe capabilities`, and the `docs/api` page.
6. After changing docs, docstrings, `mkdocs.yml` or `docs/myst.yml`: `uv run poe docs` (or at least `uv run poe docs-api` when only docstrings changed).
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Review guidelines

Every reviewer reads this section: the geostack plugin's `review` skill and its seven reviewers, this repository's own reviewers in `.claude/agents/`, Codex, and GitHub Copilot, which gets a copy in `.github/instructions/code-review.instructions.md` (`uv run poe review-guidelines` writes it; a test fails when it is stale). When a review misses something that a later review or a person catches, add it here with the PR linked.

### Stack-wide checks

The same in every repository of the stack; the plugin's reviewers hold the full checklists.

- Reuse: nothing the diff adds re-implements a name in this repository, its dependencies or a lower layer of the stack.
- Behaviour: no caller gets a different result unless the PR says so; edge cases (empty, length one, `None`, batch shapes, dtypes, `jit` / `vmap` / `grad`) are handled.
- Numerics: the code matches its maths term by term, uses the stable forms (`logsumexp`, `log1p`, solves over inverses), and keeps gradients finite.
- Tests: each new name, branch and error has a test that would fail on a wrong answer, checked against a known value, and light enough for every push.
- Docs: docstrings, comments and pages say what the code does, in the `style-python` and `style-math` styles, and the PR body's claims are true of the diff.
- Style: names, typing, module layout, errors and JAX idioms match the neighbouring code; nothing a linter already reports.
- API and boundaries: a removed or renamed public name is marked breaking; imports point down the stack; every import is declared.

<!-- template-example: one bullet under each heading below shows the form; replace them with this repository's own. -->

### Commands a reviewer may run

- `uv run poe check` runs lint, format, types and every test with the coverage gate; a single file runs with `uv run pytest tests/test_<module>.py -o addopts=`.

### Conventions no linter sees

- Smoothers never mutate their input and return a new list (`SMOOTHERS` in `tests/test_smoothing.py`).

### Known traps

- A fitted transform used before `fit` must raise `NotFittedError`, never return its input unchanged.

### Do not flag

- Removing or renaming a public name without a deprecation window: the stack takes breaking changes with `!` and a `BREAKING CHANGE:` footer instead.

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push to main", "merge to main"). Work on a feature branch and commit locally; never run `git push` unless asked. "Merge the branch" means push the feature branch, not merge into `main`. Confirm before any action that affects a shared branch.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) with a lowercase subject (`feat(stats): add …`); CI validates PR titles (`conventional-commits.yml`). Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- **No AI attribution.** No `Co-Authored-By:` trailer for an AI on any commit and no "Generated with …" line in a PR description, unless the maintainer asks for one; keep human co-authors' trailers. The one standing request is the PR template's short "Who did the work" section, which names the model and harness when an agent did the work and is deleted otherwise.
- **PR descriptions are for a human who did not watch the work:** why first, a small before/after table, what stays the same, one or two bullets on how it was tested. Label behaviour as "Today (bug): …" and "After this PR: …". Link review comments rather than naming reviewers.
- Write one `Closes #N` line per issue.
- Releases are cut by release-please (`release-please-config.json`): it bumps the version and writes `CHANGELOG.md` from the `feat`, `fix`, `perf` and `revert` commits; don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** An agent called for a small follow-up tends to write a fresh description scoped to its own work and silently discard the rest: read the existing description first and only append checklist items or update their status. Change the title only to fix a Conventional Commits violation.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the label taxonomy and epic model in [`docs/contributing.md`](docs/contributing.md).
- After you fix a review comment, resolve its thread. Fix it in code and push the fix first; do not post a reply. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed); track work in GitHub issues. Draft a whole wave of issues from `docs/templates/wave-backlog.md` (see `docs/contributing.md`).
