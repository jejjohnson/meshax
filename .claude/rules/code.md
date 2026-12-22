---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## What it is built on

| Foundation | The package uses it for | The rule it brings |
|---|---|---|
| **pipekit-array** (`pipekit_array.arrays`) | `namespace_of`, `constants_like`, `register_record` | A field picks the backend. Geometry is NumPy and is moved to the field's backend and dtype with `metric_like`. |
| **einx** | Sums, products and rearranges on both backends | No `axis=`, `.T` or `reshape`. It fails on an axis of length 0: guard it. |
| **Frozen dataclasses** | Meshes, geometry, schemes, conditions | They become JAX pytrees through `register_record` when JAX is imported; the topology is a static, hashed field. |
| **geophysix, functax** | The Earth's radius; the icosphere | No radius typed by hand. |
| **gaussx, lineax** | `meshax.solvers` | The solver argument is any gaussx strategy; the matrix is a tagged lineax operator. |
| **SciPy** | Delaunay, `splu` | Host only, behind the `scipy` extra. |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| A dictionary of edges, a list of neighbours, a sign per edge | `Topology` (`edge_vertices`, `edge_cells`, `cell_edges`, `cell_edge_sign`, `vertex_edges`, `vertex_edge_sign`, `vertex_neighbours`) |
| A branch on vertex or cell in an operator | `control_volumes(geometry, at)` and its `outflow` |
| Triangle areas, cotangents, edge lengths, dual areas | the fields of `MeshGeometry`; `double_area`, `flat_cell_area` |
| A sum of fluxes over the faces of a volume | `divergence`; the difference across a face, `face_difference` |
| A check of a field's length or of a tag | `check_length`, `check_tags` |
| A sparse stiffness matrix | `solvers.stiffness_operator`, or `stiffness_apply` without a matrix |
| The number of islands, connected parts | `boundary_loops`, `quality`, `connected_components` |

## The contracts

### 1. Operators

- `name(field, geometry, *, at)`, with leading batch axes, and a result in the field's backend and dtype.
- Written once over `ControlVolumes` when it serves both places. A tendency is a `divergence` of something, so its area sum is zero in a closed basin.
- Signs: a flux is positive from c⁻ to c⁺ at cells and from tail to head at vertices; `stiffness_apply` is −∇² integrated over the dual cells.

### 2. Schemes

- A `Reconstruction`, `GradientRule` or `Limiter` is a frozen dataclass that subclasses its abstract base and holds its parameters as fields. It never sees the boundary conditions: `advect` replaces the transport on boundary faces.
- A division that can meet 0 / 0 has its denominator replaced first (`xp.where` inside the division), so that a gradient stays finite.

### 3. Geometry and dual rules

- A `DualRule` gives the centre weights of a triangle and the share of its area per corner. `orthogonal` says if the dual face is perpendicular to the edge; an operator that needs that calls `check_orthogonal`.

### 4. Exceptions

- Every error derives from `MeshaxError` and the closest standard-library exception, and joins the lists in `tests/test_exceptions.py`. The message names the argument.

### The public API

- Logic lives in `_src/`. A public name is exported from `src/meshax/__init__.py` (or `build.py`, `solvers.py`), in a sorted `__all__`, and gets a `:::` line on its page in `docs/api/` and its place in the table of `docs/api/index.md`.
- A new public module joins `SUBMODULES` in `tests/test_public_api.py` and the `nav` of `mkdocs.yml`.
- Run `uv run poe capabilities` after a public API change.

## House style: Python

`python-style` is the house style. Its general rules hold here:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

Its JAX/Equinox rules apply when the package uses JAX: logic under `pkg/_src/` with public modules that only re-export, jaxtyping with the shared dim vocabulary, einx instead of `axis=` / `.T` / `reshape` / `[:, None]`, lineax for solves, arrays in `eqx.Module`s with `__check_init__` and `eqx.error_if`, `key` keyword-only and last, no silent dtype casts, `get_config()` / `from_config()`, and the four tests per public forward function (closed-form oracle, hypothesis properties, gradient check, transform invariance).

One departure: structures are frozen dataclasses registered as pytrees, not `eqx.Module`s, because the base install has no JAX.

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. For a repo script they are in the `dev` group already; for a package CLI they are runtime dependencies and need the usual discussion. One exception remains: `scripts/capabilities.py` still uses `argparse` and `print`; move it over when you next change it (`scripts/build_docs.py` shows the pattern: a `cyclopts.App` with `@app.default`, and `loguru` for every message).
