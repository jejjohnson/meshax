# Quickstart

We carry a warm patch of water round a square sea with an island in it. The steps are the ones of any model on a mesh: make the mesh, cut it to the sea, measure it, and step a tendency.

## A tracer round an island

A tracer $x$ that a current $\vect{v}$ carries follows

$$
\frac{\mathrm{d} \bar{x}_i}{\mathrm{d} t} = -\frac{1}{w_i} \sum_{e \in \partial i} \sigma_{ie} F_e \hat{x}_e
$$

where $\bar{x}_i$ is its average over control volume $i$ (here a triangle), $w_i$ the area of the volume, $F_e$ the area flux through face $e$ in m² s⁻¹, $\sigma_{ie} = \pm 1$ the side it leaves from, and $\hat{x}_e$ the value that the face carries.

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

It prints `2 True True`: two coastlines (the outer coast and the island), a total that is constant to rounding, and no triangle below zero.

1. **The mesh.** [`Graded`](xref:api#meshax.build.Graded) asks for 5 km within 20 km of a coast and 10 km elsewhere, and [`lattice`](xref:api#meshax.build.lattice) lays nested lattices that follow it. [`triangulate`](xref:api#meshax.build.triangulate) covers the whole square.
2. **The sea.** [`select_cells`](xref:api#meshax.select_cells) keeps the triangles whose centre is in the water, and [`clean`](xref:api#meshax.clean) drops puddles and corners where two basins touch at a point. Land is not stored.
3. **The geometry.** [`plane_geometry`](xref:api#meshax.plane_geometry) measures every length, area and weight once.
4. **The current.** The flux through an edge is the difference of the streamfunction along it, so the current is non-divergent to rounding and does not cross a coast where $\psi$ is constant.
5. **The step.** [`advect`](xref:api#meshax.advect) returns a tendency. The time step is yours: here Heun's, or any of [integrix](https://github.com/jejjohnson/integrix)'s.

[`courant_number`](xref:api#meshax.courant_number) says if the step is short enough. Here its largest value is 0.55.

## Vertices or triangles

Every operator takes `at="vertex"` or `at="cell"`. Use vertices when the model solves an elliptic equation, because the cotangent Laplacian lives there, and triangles when a tracer must stay in bounds. At vertices the limited scheme can undershoot by a percent or two on a coast: a coastal vertex sits on the rim of its own dual cell and has neighbours on one side only.

The flux has to match the place: [`area_flux_from_streamfunction`](xref:api#meshax.area_flux_from_streamfunction) goes through the edges (triangles), [`dual_flux_from_streamfunction`](xref:api#meshax.dual_flux_from_streamfunction) through the dual faces (vertices).

## Which scheme

| Scheme | Order | Reach for it when |
|---|---|---|
| [`Centred`](xref:api#meshax.Centred) | 2 | the field is smooth, or a separate diffusion removes the noise |
| [`Upwind`](xref:api#meshax.Upwind) | 1 | you want the most robust answer and accept a smeared one |
| [`Muscl`](xref:api#meshax.Muscl) | 2 where smooth | a tracer has fronts |

`Muscl` takes a gradient rule ([`LeastSquares`](xref:api#meshax.LeastSquares) by default) and a limiter. [`BarthJespersen`](xref:api#meshax.BarthJespersen) is strict; [`Venkatakrishnan`](xref:api#meshax.Venkatakrishnan) is smooth, which suits a gradient taken through the model.

## An open boundary

Name the open edges, then say what comes in. The block continues the one above, and lets water with tracer 1 in from the west and out to the east.

```python
# --- name the western and the eastern edge ---
mesh = mx.tag_edges(mesh, lambda middle: middle[:, 0] < 2.0e4, tag="west")
mesh = mx.tag_edges(mesh, lambda middle: middle[:, 0] > 2.8e5, tag="east")
geometry = mx.plane_geometry(mesh)
# a uniform eastward current of 0.1 m s⁻¹: ψ = −U y
through = mx.area_flux_from_streamfunction(-0.1 * mesh.vertices[:, 1], geometry)
inflow = {"west": mx.Dirichlet(1.0), "east": mx.Outflow()}
tendency = mx.advect(
    np.zeros(mesh.n_cells),
    through,
    geometry,
    at="cell",
    scheme=mx.Upwind(),
    boundary=inflow,
)
# what comes in per second, U times the length of the western edge
print(round(float(mx.area_sum(tendency, geometry, at="cell")), -2))
```

It prints `28100.0`, in m² s⁻¹: 0.1 m s⁻¹ over the 281 km of the western edge.

A tag that is not named is a [`Wall`](xref:api#meshax.Wall), and the flux through it is ignored. At vertices an open boundary needs one argument more, `boundary_flux`, because the dual faces do not touch the coast.

## On JAX

Pass JAX arrays and the same functions trace. A `MeshGeometry` is a pytree with a static topology, so it goes through `jax.jit` as an argument.
