---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## What it is built on

<!-- template-example: one row per library your package uses, with the rule it brings. -->

Each foundation brings a rule. Breaking one runs fine on your example and fails in someone else's pipeline or in CI.

| Foundation | The package uses it for | The rule it brings |
|---|---|---|
| **Python ≥ 3.12 standard library** | PEP 695 `type` aliases and generics (`class Window[T]`), `typing.Self`, `enum.StrEnum`, `math.fsum`, `statistics.median` | No runtime dependency for what the standard library already does. |
| **`dataclasses`** | `Summary`, every transform, `RunningStats`, `Elapsed` | `slots=True` always; `frozen=True` for values and stateless objects; a fitted transform keeps what it learned in `init=False` fields with a trailing underscore (`mean_`) defaulting to `None`; validation in `__post_init__`. |
| **`typing.Protocol`** (`runtime_checkable`) | `Transform`, `Fittable` | Structural, not nominal: no base class, no registry. `isinstance` only checks that the attribute exists, so code that relies on a protocol also checks the attribute is callable (as `Pipeline.__post_init__` does). |
| **`argparse`** | `mypackage.cli` | Output goes to the injected streams, `main` returns an exit status instead of calling `sys.exit`. |
| **pytest + `--doctest-modules`** | The suite and every docstring `Examples:` block | An example's expected output is what the code prints; a stale example is a failing test. |

## Reuse before you write

<!-- template-example: this table maps hand-rolled code to the example's names; rebuild it for your package. -->

| You are about to write… | Use instead |
|---|---|
| `[float(v) for v in series]`, an emptiness check, an `if window <= 0` guard | `as_floats`, `require_non_empty`, `require_positive` (`mypackage.utils`); they raise `ValidationError` / `EmptySeriesError` with the uniform `'name' must …` message |
| A mean, variance, min / max or median loop | `summarize` (→ `Summary`, with `std`, `spread`, `to_dict()`); `quantile`; `zscores`; one value at a time, `RunningStats` |
| `math.fsum(values) / len(values)` that must survive overflow | `stats._mean` (rescales by a power of two when the sum overflows) |
| A rolling mean, rolling median or exponential smoother | `moving_average`, `median_filter`, `exponential_moving_average` |
| Padding a series at its ends | the `Padding` strategies (`edge`, `zero`, `reflect`, `none`) through `smoothing._pad`, `_reflect_index`; `_validate_window`, `_as_padding` for the arguments |
| A `collections.deque(maxlen=…)` buffer | `Window[T]` |
| `(x - mean) / std`, min–max scaling, clamping | `Standardize` (with `inverse`), `MinMaxScale`, `Clip` |
| A list of steps applied in order, a base class for "things with `apply`" | `Pipeline`, `chain`, a pipeline composed with the `or` operator (`Pipeline.__or__`); satisfy the `Transform` protocol structurally |
| A new exception for bad input or a missing `fit` | `ValidationError`, `EmptySeriesError`, `NotFittedError` |
| `time.perf_counter()` bookkeeping | `timer()` → `Elapsed` |
| Reading numbers from a file or stdin for the CLI, a non-negative-int option | `cli._read_values` (finite values only), `cli._non_negative_int` |

## The contracts

<!-- template-example: the contracts below are the example's extension points; replace them with your package's. -->

Everything composes because it keeps these contracts; the tests in "What enforces them" (`.claude/rules/tests.md`) check most of them.

### 1. Public functions

- **Validate once, at the boundary.** A public function coerces and checks its inputs through the `utils` validators (`require_non_empty(series)`, `require_positive(window, name="window")`) and raises `ValidationError` (or `EmptySeriesError`) whose message names the argument: `'window' must be a positive integer, got 0`. Internal helpers assume well-formed data.
- **Pure.** Return a **new** `list[float]` and never mutate the input (the `SMOOTHERS` tests in `tests/test_smoothing.py`, `test_does_not_mutate_input` in the stats and transforms tests). Any `collections.abc.Sequence` of numbers is accepted (`Series`).
- **Honest numerics.** `math.fsum` for sums; an overflow becomes `inf`, not an exception, when the true result is not representable (see `summarize`); degenerate input (a constant series to standardise, `ddof` ≥ the count) raises `ValidationError` rather than returning `nan`.
- **Documented.** Google-style docstring in the `python-style` layout: a one-line summary, the defining equation in Unicode (`eman-style-math`, no `$…$` in docstrings), `Algorithm:` for a function that implements a method, `Args:` (meaning and symbol, no type), `Returns:`, `Raises:` and an executable `Examples:` block.

### 2. Transforms

- A transform satisfies `Transform`: `apply(series) -> list[float]`, returning a new list. No base class.
- **Stateless** (`Clip`, `MovingAverage`): `@dataclass(frozen=True, slots=True)`; `fit` returns `self` unchanged; `fit_apply` is `apply`.
- **Fitted** (`Standardize`, `MinMaxScale`): `@dataclass(slots=True)`; learned state in `init=False` trailing-underscore fields defaulting to `None`; `fit(series)` validates, sets them and returns `self` (so it chains); `apply` before `fit` raises `NotFittedError("<Name> is not fitted; call .fit(series) first")`, never a silent identity; `fit_apply` is `fit(series).apply(series)`.
- Constructor arguments that can be checked without data are validated in `__post_init__` (`ValidationError`), as `MinMaxScale`, `Clip` and `MovingAverage` do; the rest are checked by `fit`.
- `Pipeline` fits each step on the previous step's output, calls `fit` only when the step has a callable one, and rejects a step without a callable `apply`; `|` returns a new pipeline.

### 3. The CLI

- A subcommand is a subparser in `build_parser()` plus a `_run_<name>(args, out, stdin) -> int` handler registered in the `handlers` dict in `main`.
- Write only to the injected `out` stream; read numbers through `_read_values`; validate options with an `argparse` `type=` (as `_non_negative_int` does), so a bad option is a usage error (exit 2).
- Library errors propagate as `MypackageError`, which `main` reports as `error: …` on `err` with exit status 1 (`EXIT_ERROR`); `OSError` likewise. Never call `sys.exit` or `print` in a handler.

### 4. Exceptions

- Every error derives from `MypackageError` **and** the closest standard-library exception, so `except ValueError` keeps working. A new error goes into `exceptions.py`, is exported, and joins the parametrised lists in `tests/test_exceptions.py`.

### The public API

- Export a public name from its module's `__all__` and from `src/mypackage/__init__.py` (import and `__all__`); both stay sorted (ruff's `RUF022` and `test_all_is_sorted_and_unique` agree on the order).
- A new module declares a sorted `__all__`, joins `SUBMODULES` in `tests/test_public_api.py`, and gets its own page in `docs/api/` (a `::: mypackage.<module>` block), a `nav` entry in `mkdocs.yml` and a row in `docs/api/index.md`; a name on an existing module's page is picked up by its `:::` block.
- Run `uv run poe capabilities` after any public API change.
- Link prose to the API by the **top-level** name (``[`summarize`](xref:api#mypackage.summarize)``), see "Documentation" in `.claude/rules/docs.md`.

## House style: Python

`python-style` is the house style. Its general rules hold in every package built from this template:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

Its JAX/Equinox rules apply when the package uses JAX: logic under `pkg/_src/` with public modules that only re-export, jaxtyping with the shared dim vocabulary, einx instead of `axis=` / `.T` / `reshape` / `[:, None]`, lineax for solves, arrays in `eqx.Module`s with `__check_init__` and `eqx.error_if`, `key` keyword-only and last, no silent dtype casts, `get_config()` / `from_config()`, and the four tests per public forward function (closed-form oracle, hypothesis properties, gradient check, transform invariance).

<!-- template-example: this paragraph only; it records where the stdlib example departs from python-style on purpose. -->

The bundled example is pure standard library, so it keeps `dataclasses` (`slots=True`) where `python-style` uses `eqx.Module`, makes every error inherit the closest standard-library exception as well as the package base (an open question in `python-style`, settled here), and lets doctests print exact floats such as `2.5`.

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. For a repo script they are in the `dev` group already; for a package CLI they are runtime dependencies and need the usual discussion. Two exceptions remain: the example's `mypackage` CLI uses `argparse` to keep the package dependency-free (`template-example`), and `scripts/capabilities.py` still uses `argparse` and `print`; move it over when you next change it (`scripts/build_docs.py` shows the pattern: a `cyclopts.App` with `@app.default`, and `loguru` for every message).
