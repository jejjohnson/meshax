# API Reference

```python
import meshax as mx
```

The operators, the mesh and the geometry are at the top level. `meshax.build` and `meshax.solvers` are modules of their own, because each needs an extra. The [capability index](capabilities.md) lists every public name on one page.

| Page | Contents |
|---|---|
| [Mesh and coast](mesh.md) | `TriMesh`, `from_triangles`, `icosphere`, `cell_centroids`, `select_cells`, `clean`, `tag_edges`, `boundary_loops` |
| [Geometry](geometry.md) | `plane_geometry`, `sphere_geometry`, `MeshGeometry`, `DualRule`, `MedianDual`, `VoronoiDual`, `quality`, `MeshQuality` |
| [Operators](operators.md) | `divergence`, `gradient`, `cell_gradient`, `curl`, `laplacian`, `stiffness_apply`, `area_flux_from_streamfunction`, `dual_flux_from_streamfunction`, `courant_number`, `area_sum`, `area_mean` |
| [Transport](schemes.md) | `advect`, `diffuse`, `reconstruct`, `Reconstruction`, `Centred`, `Upwind`, `Muscl`, `GradientRule`, `LeastSquares`, `GreenGauss`, `Limiter`, `BarthJespersen`, `Venkatakrishnan`, `Unlimited`, `EdgeCondition`, `Wall`, `Outflow`, `Dirichlet` |
| [Building meshes](build.md) | `Graded`, `lattice`, `triangulate`, `smooth` |
| [Solvers](solvers.md) | `EllipticOperator`, `helmholtz_operator`, `stiffness_operator`, `solve_helmholtz`, `solve_poisson`, `HostLU` |
| [Exceptions](exceptions.md) | `MeshaxError` and its subclasses |

## Package overview

::: meshax
    options:
      members: false
      show_root_heading: false
      show_source: false
