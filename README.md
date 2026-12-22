<div align="center">

# meshax

**Triangle meshes of the sea and conservative finite-volume operators on them, on the array API: NumPy, or JAX when it is installed.**

[![Tests](https://github.com/jejjohnson/meshax/actions/workflows/ci.yml/badge.svg)](https://github.com/jejjohnson/meshax/actions/workflows/ci.yml)
[![Lint](https://github.com/jejjohnson/meshax/actions/workflows/lint.yml/badge.svg)](https://github.com/jejjohnson/meshax/actions/workflows/lint.yml)
[![Type Check](https://github.com/jejjohnson/meshax/actions/workflows/typecheck.yml/badge.svg)](https://github.com/jejjohnson/meshax/actions/workflows/typecheck.yml)
[![Docs](https://github.com/jejjohnson/meshax/actions/workflows/pages.yml/badge.svg)](https://jejjohnson.github.io/meshax/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

📖 [Documentation](https://jejjohnson.github.io/meshax/) ·
🚀 [Quickstart](https://jejjohnson.github.io/meshax/quickstart/) ·
📚 [API reference](https://jejjohnson.github.io/meshax/reference/) ·
🧭 [Design](https://jejjohnson.github.io/meshax/design/)

</div>

---

A coastline does not follow a grid. On a regular grid an island is a staircase, and a fine cell in one strait means a fine cell everywhere. A triangle mesh follows the coast and puts its resolution where it is needed, at the price of the bookkeeping: which cells share an edge, which way each edge points, which edges are coast. meshax holds that bookkeeping as data, with the operators that respect it. It is the unstructured twin of [gridax](https://github.com/jejjohnson/gridax).

Its central object is a control volume, a triangle or the dual cell around a vertex, and what passes through its faces:

```math
\frac{\mathrm{d} \bar{x}_i}{\mathrm{d} t} = -\frac{1}{w_i} \sum_{e \in \partial i} \sigma_{ie} F_e \hat{x}_e
```

Here $`\bar{x}_i`$ is the average of a tracer over control volume $`i`$ and $`w_i`$ its area. $`F_e`$ is the area flux through face $`e`$, $`\sigma_{ie} = \pm 1`$ says if that flux leaves the volume, and $`\hat{x}_e`$ is the value that the face carries. What leaves one volume enters the next, so the total over a closed basin is constant to rounding.

```python
# Shapes: N_v vertices, N_e edges, N_c cells, and N_w control volumes
# (geometry, streamfunction and tracer as in the quickstart below)

# F_e = ψ_a − ψ_b, the area flux through each edge
flux = mx.area_flux_from_streamfunction(streamfunction, geometry)
# dx̄/dt = −(1/w) ∑_e ± F_e x̂_e
tendency = mx.advect(tracer, flux, geometry, at="cell", scheme=mx.Muscl())
# ∑ w dx̄/dt, zero to rounding
budget = mx.area_sum(tendency, geometry, at="cell")
```

None of it needs JAX. The operators are written against the array API through [pipekit-array](https://github.com/jejjohnson/pipekit), so one function runs on NumPy arrays and traces under `jax.jit`. The sphere comes from [geophysix](https://github.com/jejjohnson/geophysix), the icosphere from [functax](https://github.com/jejjohnson/functax), and the elliptic solves are [gaussx](https://github.com/jejjohnson/gaussx) solvers on [lineax](https://github.com/patrick-kidger/lineax) operators.

<p align="center"><img src="docs/assets/readme/quickstart.png" alt="Left: a triangle mesh of a square sea with a round island, with small triangles along both coasts and larger ones offshore. Right: the tracer patch of the quickstart after twenty days, drawn out by the current along the coasts, over its starting place." width="100%"></p>

## 🌟 Highlights

- 🏝️ **Coasts as data**: `select_cells` cuts a mesh to the sea, `clean` removes puddles and pinched corners, and `tag_edges` names the open boundaries, so a boundary condition is given per name.
- 📐 **Two places for a field**: every operator takes `at="vertex"` or `at="cell"`, and the vertex cells are the median dual (any mesh) or the Voronoi dual (acute meshes and the sphere).
- 🌊 **Transport that keeps its total**: `advect` with `Centred`, `Upwind` or `Muscl`, the last with a choice of gradient and limiter.
- 🧮 **The cotangent Laplacian**: `laplacian`, `diffuse` and `stiffness_apply` at vertices are the linear finite-element stiffness matrix, symmetric and zero on a constant.
- 🔁 **Potential vorticity to streamfunction**: `solve_helmholtz` solves with conjugate gradients on any device or with a stored SciPy factor on a CPU, and reverse mode costs one more solve.
- 🌍 **The plane and the sphere**: `plane_geometry` and `sphere_geometry` give the same record, so an operator does not know which one it is on.
- 🗺️ **Meshes in one call**: `meshax.build` makes nested lattices that follow a spacing, triangulates and smooths them.

## 📐 One geometry record, two control volumes

| | `at="vertex"` | `at="cell"` |
|---|---|---|
| Control volume | the dual cell around a vertex, area $`w_v`$ | the triangle, area $`A_c`$ |
| Face | the dual face, between the centres of the two triangles | the edge itself |
| Flux of a streamfunction | `dual_flux_from_streamfunction` | `area_flux_from_streamfunction` |
| Laplacian | $`-\mathbf{G} \mathbf{x} / \mathbf{w}`$, the cotangent weights, on any mesh | two-point fluxes, on an orthogonal (Voronoi) geometry only |
| Boundary | through the vertices of the coast | through the edges of the coast |
| Reach for it when | the model inverts an elliptic equation, such as quasi-geostrophy | a tracer must stay in bounds, or data are cell averages |

## 📥 Install

meshax needs Python 3.12 or newer. It is not on PyPI yet, so install it from this repository. The base install brings in NumPy, einx, jaxtyping, geophysix and pipekit, and never imports JAX. Two extras add the rest: `scipy` for `meshax.build` and the host factorisation, `jax` for `meshax.solvers` and `icosphere`.

```bash
uv add "meshax[jax,scipy] @ git+https://github.com/jejjohnson/meshax"
```

Its siblings are not on PyPI either, and uv reads `[tool.uv.sources]` only from the project it installs. Copy the `[tool.uv.sources]` and `override-dependencies` tables of our [`pyproject.toml`](pyproject.toml) into yours.

## 🌊 Quickstart: a warm patch carried round an island

We carry a patch of tracer round a square sea with a round island in it for twenty days, and check that the total stays fixed. The streamfunction $`\psi`$ is zero on both coasts, so no water crosses them, and $`F_e`$ is its difference along an edge. It needs the `scipy` extra for the mesh.

```python
import numpy as np

import meshax as mx

# Shapes: N_v = 1924 vertices, N_e edges, N_c triangles

SIDE, RADIUS = 3.0e5, 4.0e4


def distance_to_land(points):
    # metres to the island or the outer coast, negative on land
    island = np.linalg.norm(points - SIDE / 2.0, axis=1) - RADIUS
    coast = np.minimum(points, SIDE - points).min(axis=1) - 1.0e4
    return np.minimum(island, coast)


# --- the mesh: 5 km near the coasts, 10 km offshore ---
spacing = mx.build.Graded(5.0e3, 1.0e4, band=2.0e4, distance=distance_to_land)
covering = mx.build.triangulate(mx.build.lattice((0.0, 0.0, SIDE, SIDE), spacing))
sea = distance_to_land(mx.cell_centroids(covering)) > 0.0
mesh = mx.clean(mx.select_cells(covering, sea, boundary_tag="coast"))
geometry = mx.plane_geometry(mesh)

# --- the current, along both coasts ---
# ψ_v = Ψ (1 − exp(−d_v / L)), and zero on the coasts
offshore = distance_to_land(mesh.vertices)
streamfunction = 1.5e4 * (1.0 - np.exp(-offshore / 3.0e4)) * mesh.interior
# F_e = ψ_a − ψ_b, the area flux through each edge in m² s⁻¹
flux = mx.area_flux_from_streamfunction(streamfunction, geometry)

# --- twenty days of transport ---
# a warm patch west of the island
to_patch = np.linalg.norm(geometry.cell_centre - [6.0e4, 1.5e5], axis=1)
start = np.exp(-0.5 * (to_patch / 1.5e4) ** 2)
time_step = 1800.0
tracer = start
for _ in range(960):
    # ∂x/∂t = −∇·(v x), with the two-stage scheme of Heun
    first = mx.advect(tracer, flux, geometry, at="cell", scheme=mx.Muscl())
    ahead = tracer + time_step * first
    second = mx.advect(ahead, flux, geometry, at="cell", scheme=mx.Muscl())
    tracer = tracer + 0.5 * time_step * (first + second)

# ∑_c A_c (x_c(20 days) − x_c(0)) / ∑_c A_c x_c(0)
gained = mx.area_sum(tracer - start, geometry, at="cell")
drift = gained / mx.area_sum(start, geometry, at="cell")
print(len(mx.boundary_loops(mesh)), abs(drift) < 1e-14, tracer.min() > -1e-15)
```

This prints `2 True True`. The mesh has two coastlines, the tracer total moved by less than one part in 10¹⁴ over 960 steps, and no triangle went below zero beyond rounding. The same lines run on JAX arrays, under `jax.jit`.

A real coast goes in by replacing `distance_to_land`. The [quasi-geostrophic guide](https://jejjohnson.github.io/meshax/quasi-geostrophic/) adds the elliptic solve and steps a model with it.

## 🔬 What else is in the box

| Area | Symbols | Notes |
|---|---|---|
| Mesh | `TriMesh`, `from_triangles`, `icosphere`, `cell_centroids` | Vertices and a hashable, static topology |
| Coast | `select_cells`, `clean`, `tag_edges`, `boundary_loops` | Land is not stored |
| Geometry | `plane_geometry`, `sphere_geometry`, `MeshGeometry`, `MedianDual`, `VoronoiDual`, `quality` | Every length, area and weight, once |
| Operators | `divergence`, `gradient`, `cell_gradient`, `curl`, `laplacian`, `stiffness_apply`, `area_sum`, `area_mean`, `courant_number` | One function per operation |
| Transport | `advect`, `diffuse`, `reconstruct`, `Centred`, `Upwind`, `Muscl`, `GreenGauss`, `LeastSquares`, `BarthJespersen`, `Venkatakrishnan`, `Unlimited` | The value that a face carries is a choice |
| Boundary conditions | `Wall`, `Outflow`, `Dirichlet` | One per edge tag |
| `meshax.build` | `Graded`, `lattice`, `triangulate`, `smooth` | On the host, with SciPy |
| `meshax.solvers` | `helmholtz_operator`, `stiffness_operator`, `solve_helmholtz`, `solve_poisson`, `HostLU` | With JAX |

## 📖 Documentation

- **[Quickstart](https://jejjohnson.github.io/meshax/quickstart/)**: the example above in steps, with open boundaries and the choice of scheme.
- **[Quasi-geostrophic model](https://jejjohnson.github.io/meshax/quasi-geostrophic/)**: potential vorticity, its inversion and the time step, with gradients.
- **[Design](https://jejjohnson.github.io/meshax/design/)**: the ten decisions behind the package, and what is left out.
- **[API reference](https://jejjohnson.github.io/meshax/reference/)** and the **[capability index](https://jejjohnson.github.io/meshax/reference/capabilities/)**.

## 🧩 Ecosystem

| Concern | Owner |
|---|---|
| Structured grids, WENO, Riemann fluxes | [gridax](https://github.com/jejjohnson/gridax) |
| Fields on a mesh as an expansion (P1, icosphere) | [functax](https://github.com/jejjohnson/functax) |
| Gaussian processes on a mesh | [kernellib](https://github.com/jejjohnson/kernellib) |
| Linear solvers | [gaussx](https://github.com/jejjohnson/gaussx) |
| Time stepping | [integrix](https://github.com/jejjohnson/integrix) |
| Physical constants and the Earth | [geophysix](https://github.com/jejjohnson/geophysix) |

meshax is a GeoNumerics package: models import it, and it imports no model. Core libraries never import it; they take `mesh.vertices` and `mesh.cell_vertices` as plain arrays.

## 🌳 Repository layout

```
src/meshax/          ← the public modules: build, solvers, exceptions
src/meshax/_src/     ← the code, one concept per file
tests/               ← closed forms, convergence, conservation, gradients
docs/                ← prose (MyST), with docs/api/ for the reference
```

## ⚙️ Development

```bash
uv run poe install     # every dependency group, and the git hooks
uv run poe test        # the unit tier, with the docstring examples
uv run poe check       # lint, format, types and every test with coverage
uv run poe docs-serve  # build and preview the site
```

[`AGENTS.md`](AGENTS.md) has the rules for people and coding agents alike.

## 🎓 References

- Barth and Jespersen (1989). The design and application of upwind schemes on unstructured meshes. *AIAA 89-0366*.
- Venkatakrishnan (1995). Convergence to steady state solutions of the Euler equations on unstructured grids with limiters. *Journal of Computational Physics* 118.

## 📄 License

MIT, see [LICENSE](LICENSE).
