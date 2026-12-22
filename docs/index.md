# meshax

> Triangle meshes of the sea and conservative finite-volume operators on them, on NumPy or JAX.

A coastline does not follow a grid. meshax holds a triangle mesh that does, with every length, area and sign that a finite-volume model needs, and the operators that use them. It is the unstructured twin of [gridax](https://jejjohnson.github.io/gridax/).

```{mermaid}
graph LR
    P["points<br/>build.lattice"] --> T["TriMesh<br/>build.triangulate"]
    T --> C["the sea<br/>select_cells, clean, tag_edges"]
    C --> G["MeshGeometry<br/>plane_geometry, sphere_geometry"]
    G --> O["advect, diffuse,<br/>gradient, curl"]
    G --> S["solvers<br/>solve_helmholtz"]
    O --> M["your model"]
    S --> M
```

```{figure} assets/readme/quickstart.png
:alt: Left, a triangle mesh of a square sea with a round island, finer along both coasts. Right, a tracer patch after twenty days, drawn out by the current, over its starting place.

The mesh of the [quickstart](guide/quickstart.md), and its tracer after twenty days.
```

## Installation

```bash
uv add "meshax[jax,scipy] @ git+https://github.com/jejjohnson/meshax"
```

The base install runs on NumPy alone. The `scipy` extra adds `meshax.build` and the host factorisation, and the `jax` extra adds `meshax.solvers` and `icosphere`. The siblings are not on PyPI, so a project that uses meshax also copies the `[tool.uv.sources]` and `override-dependencies` tables of [`pyproject.toml`](https://github.com/jejjohnson/meshax/blob/main/pyproject.toml).

## Four rules

1. **What leaves a volume enters the next.** Every tendency is a sum of fluxes over faces, so the total of a field in a closed basin is constant to rounding.
2. **A mesh is data.** Structures are frozen records of arrays, and JAX pytrees once JAX is imported. The topology is static, so changing the vertices does not recompile.
3. **The caller chooses the backend and the precision.** NumPy in, NumPy out; JAX in, JAX out; float32 stays float32.
4. **A coast has a name.** Boundary conditions are given per edge tag, and a tag that is not named is a wall.

## Where to go next

| I want to… | Start here |
|---|---|
| Carry a tracer round an island | [Quickstart](guide/quickstart.md) |
| Step a quasi-geostrophic model, and differentiate it | [Quasi-geostrophic model](guide/quasi_geostrophic.md) |
| Learn triangle meshes step by step, next to grids and spectral methods | [Boxes, triangles and waves](https://jejjohnson.github.io/gridax/tutorials/), a series hosted by gridax |
| Know why it is built this way | [Design](design.md) |
| Find a function | [Capability index](https://jejjohnson.github.io/meshax/reference/capabilities/) |
