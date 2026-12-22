---
name: discretise-with-meshax
description: Discretise on a triangle mesh with meshax — cut a mesh to a coastline, measure it, advect and diffuse a tracer, take gradients and curls, and turn potential vorticity into a streamfunction, on NumPy or JAX. Use when a task needs an unstructured or coastal mesh, a finite-volume operator on triangles, a cotangent Laplacian or an elliptic solve on a mesh.
---

# Discretise with meshax

`import meshax as mx`. For a regular grid use gridax instead.

## Rules

1. **Order of work**: points → triangulate → `mx.select_cells` → `mx.clean` → `mx.tag_edges` → `mx.plane_geometry`, once, then operators in the time loop.
2. **Say where a field lives**: `at="vertex"` (dual cells; elliptic models) or `at="cell"` (triangles; bounded tracers).
3. **The flux matches the place**: `mx.dual_flux_from_streamfunction` for vertices, `mx.area_flux_from_streamfunction` for cells. It is an area flux in m² s⁻¹.
4. **Signs**: `mx.stiffness_apply` is −∇² integrated over the dual cells, so ∇²ψ − ψ/L² = q has the right-hand side `-geometry.vertex_area * q`.
5. **Boundary conditions go per tag**; a tag that is not named is a wall.
6. meshax returns tendencies. Take the time step from integrix.

## Worked example

```python
import numpy as np

import meshax as mx
from meshax import build, solvers

# --- a square sea of 100 km with an island in the middle ---
points = build.lattice((0.0, 0.0, 1.0e5, 1.0e5), 5.0e3)
covering = build.triangulate(points)
from_middle = np.linalg.norm(mx.cell_centroids(covering) - 5.0e4, axis=1)
mesh = mx.clean(mx.select_cells(covering, from_middle > 1.5e4, boundary_tag="coast"))
geometry = mx.plane_geometry(mesh)
n_coasts = len(mx.boundary_loops(mesh))

# --- potential vorticity to streamfunction, ψ = 0 on the coasts ---
vorticity = 1.0e-5 * np.exp(-mesh.vertices[:, 0] / 3.0e4)
operator = solvers.helmholtz_operator(
    geometry, shift=1.0 / 2.0e4**2, boundary={"coast": mx.Dirichlet(0.0)}
)
streamfunction = solvers.solve_helmholtz(
    operator, -geometry.vertex_area * vorticity, solver=solvers.HostLU()
)

# --- carry the vorticity with its own current ---
flux = mx.dual_flux_from_streamfunction(np.asarray(streamfunction), geometry)
tendency = mx.advect(vorticity, flux, geometry, at="vertex", scheme=mx.Muscl())
budget = mx.area_sum(tendency, geometry, at="vertex")
scale = mx.area_sum(np.abs(tendency), geometry, at="vertex")
```

There are 2 coasts, the streamfunction is negative where the vorticity is positive, and the budget is zero to rounding.

## Do not write it, use meshax

| You are about to write… | Use |
|---|---|
| a dictionary of edges, a list of neighbours | the tables of `mx.TriMesh` |
| triangle areas, cotangents, dual cells | `mx.plane_geometry`, `mx.sphere_geometry` |
| a loop that sums fluxes over triangles | `mx.divergence`, `mx.advect`, `mx.diffuse` |
| a gradient on a mesh | `mx.gradient`, `mx.LeastSquares`, `mx.cell_gradient` |
| a limiter | `mx.BarthJespersen`, `mx.Venkatakrishnan` in `mx.Muscl` |
| a sparse matrix and `spsolve` | `solvers.solve_helmholtz`, `solvers.solve_poisson` |
| a check of the mesh | `mx.quality` |

Every public name: <https://jejjohnson.github.io/meshax/reference/capabilities/>.
