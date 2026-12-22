# Design

meshax was designed before it was written, on the [meshax design page](https://claude.ai/artifact/UE3KojsXC4V3ne7MmXxquU) (private to the maintainer). This page keeps what the code follows: the ten decisions, where the code departs from the page, and what is left for later.

## The ten decisions

| | Question | What the package does |
|---|---|---|
| D1 | Which layer? | GeoNumerics, beside gridax. Models import it, and it imports no model. |
| D2 | Who owns the mesh type? | meshax. Core libraries take `mesh.vertices` and `mesh.cell_vertices` as plain arrays. |
| D3 | Who owns triangle geometry? | functax has the mass and stiffness matrices of a triangle in JAX. meshax keeps the measures per edge that a finite-volume scheme needs, in NumPy, and a test compares the two. |
| D4 | One package or several? | One, with the extras `jax` and `scipy`. |
| D5 | Vertices or cells? | Vertices first, because the Laplacian lives there. Cells wherever the same code serves both. |
| D6 | Which dual? | A `DualRule`: `MedianDual` by default, on any mesh, and `VoronoiDual` on request, for diffusion on acute meshes and the sphere. |
| D7 | Import gridax? | Not until a Riemann flux is needed. |
| D8 | How are meshes made? | Nested lattices that follow a spacing, triangulated by SciPy. No meshing library. |
| D9 | What came first? | Building, masks and quality, then a quasi-geostrophic model as the acceptance test. |
| D10 | Which elliptic solver? | Both: conjugate gradients by default, a SciPy factor on the host on request. |

## Where the code departs from the page

- **One form per operation.** The page had a function on arrays and one on the geometry for each operation. We keep the second, with `at="vertex"` or `at="cell"`.
- **The connectivity is its own static record**, hashed by its content, so new vertex coordinates do not recompile a jitted function.
- **einx is a base dependency.** It no longer loads JAX.
- **The solver argument takes any gaussx solver**, since gaussx gained a sparse Cholesky after the page was written.
- **`smooth` keeps the topology**, so the result need not be Delaunay; `quality` says if it matters.

## What it does not do

- **Accuracy.** `GreenGauss` at cells converges on average but not at every cell: on an icosphere the worst cell stays 16 % off. `LeastSquares` is the default for that reason.
- **The Voronoi dual.** Use the median dual to advect at vertices. With the Voronoi dual the total is still kept and the error falls on average, but the worst vertex of an icosphere stays 11 % off.
- **Bounds.** At vertices the limited scheme can undershoot by a percent or two on a coast. At cells a positive field stays positive up to a Courant number of 1/3 per stage.
- **Islands.** The streamfunction on an island is a value the caller gives; the condition on the circulation around it is not there.

Left for later: shallow water (velocities normal to an edge, the Coriolis term, Riemann fluxes), wetting and drying, periodic meshes, remapping between meshes, multigrid, other polygons than triangles, and pipekit operators.
