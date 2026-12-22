# A quasi-geostrophic model

A quasi-geostrophic sea carries its potential vorticity $q$, and the current comes from $q$ by an elliptic solve. We build that model from three calls of meshax and a time step of [integrix](https://github.com/jejjohnson/integrix), on the kind of mesh of the [quickstart](quickstart.md). A longer version, with ten days of eddies and the adjoint against finite differences, is the acceptance test of the package (`tests/test_quasi_geostrophic.py`).

## The equations

$$
\frac{\partial q}{\partial t} + \nabla \cdot (\vect{v} (q + \beta y)) = A_h \nabla^2 q
$$

$$
\nabla^2 \psi - \frac{\psi}{L_d^2} = q
$$

with the streamfunction $\psi$ in m² s⁻¹, the current $\vect{v} = \vect{k} \times \nabla \psi$, the northward gradient $\beta$ of the Coriolis parameter, the deformation radius $L_d$ and the viscosity $A_h$. We set $\psi = 0$ on every coast. (On a real island $\psi$ is a constant that the circulation around it decides; that condition is not in meshax yet.)

On the mesh the inversion is a symmetric linear system, one row per vertex:

$$
\left( \mat{G} + \frac{\mat{W}}{L_d^2} \right) \gvect{\psi} = -\mat{W} \vect{q}
$$

where $\mat{G}$ of shape $(N_v, N_v)$ holds the cotangent weights and the diagonal $\mat{W}$ the areas of the dual cells.

## The model

```python
import jax
import jax.numpy as jnp
import numpy as np
from integrix import march

import meshax as mx
from meshax import build, solvers


jax.config.update("jax_enable_x64", True)

# Shapes: N_v vertices

SIDE = 3.0e5
DEFORMATION_RADIUS = 1.5e4
BETA = 1.7e-11
VISCOSITY = 50.0


def is_sea(points):
    # outside a round island of 40 km in the middle
    return np.linalg.norm(points - SIDE / 2.0, axis=1) > 4.0e4


covering = build.triangulate(build.lattice((0.0, 0.0, SIDE, SIDE), 1.0e4))
sea = is_sea(mx.cell_centroids(covering))
mesh = mx.clean(mx.select_cells(covering, sea, boundary_tag="coast"))
geometry = mx.plane_geometry(mesh)

# G + W / L_d², with ψ = 0 on the coast
operator = solvers.helmholtz_operator(
    geometry,
    shift=1.0 / DEFORMATION_RADIUS**2,
    boundary={"coast": mx.Dirichlet(0.0)},
)


def right_side(time, vorticity, args):
    # (G + W / L_d²) ψ = −W q
    streamfunction = solvers.solve_helmholtz(
        operator, -geometry.vertex_area * vorticity, solver=solvers.HostLU()
    )
    flux = mx.dual_flux_from_streamfunction(streamfunction, geometry)
    # q + β y
    carried = vorticity + BETA * mesh.vertices[:, 1]
    # −∇·(v (q + β y))
    transport = mx.advect(carried, flux, geometry, at="vertex", scheme=mx.Centred())
    # A_h ∇²q
    mixing = mx.diffuse(vorticity, geometry, at="vertex", diffusivity=VISCOSITY)
    return transport + mixing


def forecast(vorticity, n_steps=96):
    # two days, half an hour at a time
    return march.run(march.RK3SSP(), right_side, 0.0, vorticity, 1800.0, n_steps)


# --- one eddy west of the island ---
# ψ = Ψ exp(−r² / (2 L²)), then q = ∇²ψ − ψ / L_d²
to_eddy = np.linalg.norm(mesh.vertices - np.array([7.0e4, 1.5e5]), axis=1)
psi = 4.0e3 * np.exp(-0.5 * (to_eddy / 2.0e4) ** 2) * mesh.interior
start = mx.laplacian(psi, geometry, at="vertex") - psi / DEFORMATION_RADIUS**2
final = forecast(jnp.asarray(start))

moved = mx.area_sum(final - start, geometry, at="vertex")
scale = mx.area_sum(np.abs(start), geometry, at="vertex")
print(bool(abs(moved) < 1e-12 * scale))
```

It prints `True`: the total potential vorticity is the one we began with.

## The solver

`solve_helmholtz` uses conjugate gradients unless told otherwise, and runs on any device. On a CPU, [`HostLU`](xref:api#meshax.solvers.HostLU) factorises the matrix once with SciPy and reuses the factor. On a mesh of 22 617 vertices we timed one solve on a CPU:

| Solver | Time per solve |
|---|---|
| conjugate gradients with a Jacobi preconditioner (the default) | 66 to 87 ms |
| gaussx's sparse Cholesky | 153 ms, after 1 s for the factor |
| `HostLU` | 5 ms |

Any gaussx solver can be passed.

## A gradient

A model like this is used as the prior of a short assimilation window, so what matters is the gradient of a misfit with respect to the initial state. Reverse mode goes through the solve at the cost of one more solve with the same matrix.

```python
def misfit(vorticity):
    # 𝒥 = ½ ∑_v w_v (q_v(2 days) / 10⁻⁵ s⁻¹)²
    scaled = forecast(vorticity) / 1.0e-5
    return 0.5 * mx.area_sum(scaled**2, geometry, at="vertex")


sensitivity = jax.grad(misfit)(jnp.asarray(start))
print(sensitivity.shape == (mesh.n_vertices,))
```
