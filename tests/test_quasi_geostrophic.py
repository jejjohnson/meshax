"""The acceptance test of the design: a quasi-geostrophic sea with islands.

    ∂q/∂t + ∇·(v (q + f)) = A_h ∇²q,   ∇²ψ − ψ/L_d² = q,   v = k × ∇ψ

The model is a user's: meshax gives the operators, integrix the time step.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from integrix import march
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

import meshax as mx
from meshax import solvers


pytestmark = pytest.mark.integration

DEFORMATION_RADIUS = 15.0e3
VISCOSITY = 50.0
BETA = 1.7e-11
TIME_STEP = 1800.0


def tendency(
    vorticity: Any, geometry: mx.MeshGeometry, invert: Callable[[Any], Any]
) -> Any:
    """∂q/∂t, the same lines on NumPy and on JAX."""
    # (G + W / L_d²) ψ = −W q
    streamfunction = invert(-geometry.vertex_area * vorticity)
    flux = mx.dual_flux_from_streamfunction(streamfunction, geometry)
    # Q = q + β y
    total = vorticity + BETA * (geometry.mesh.vertices[:, 1] - 1.6e5)
    transport = mx.advect(total, flux, geometry, at="vertex", scheme=mx.Centred())
    return transport + mx.diffuse(
        vorticity, geometry, at="vertex", diffusivity=VISCOSITY
    )


@pytest.fixture(scope="module")
def operator(basin_geometry: mx.MeshGeometry) -> solvers.EllipticOperator:
    """The inversion, with ψ = 0 on every coast."""
    with jax.enable_x64(True):
        return solvers.helmholtz_operator(
            basin_geometry,
            shift=1.0 / DEFORMATION_RADIUS**2,
            boundary={"coast": mx.Dirichlet(0.0)},
        )


@pytest.fixture(scope="module")
def eddies(basin_geometry: mx.MeshGeometry) -> np.ndarray:
    """The potential vorticity of a few eddies of 0.2 m s⁻¹."""
    mesh = basin_geometry.mesh
    rng = np.random.default_rng(0)
    centres = rng.uniform(4.0e4, 2.8e5, size=(12, 2))
    strengths = rng.choice([-4.0e3, 4.0e3], size=12)
    distance = np.linalg.norm(mesh.vertices[:, None] - centres[None], axis=2)
    psi = (strengths * np.exp(-0.5 * (distance / 2.0e4) ** 2)).sum(axis=1)
    psi = psi * mesh.interior
    stretching = psi / DEFORMATION_RADIUS**2
    return mx.laplacian(psi, basin_geometry, at="vertex") - stretching


def run(
    initial: Any,
    geometry: mx.MeshGeometry,
    operator: solvers.EllipticOperator,
    n_steps: int,
) -> jax.Array:
    """The model on JAX, with the host factorisation."""

    def right_side(time: Any, vorticity: Any, args: Any) -> Any:
        del time, args
        return tendency(
            vorticity,
            geometry,
            lambda source: solvers.solve_helmholtz(
                operator, source, solver=solvers.HostLU()
            ),
        )

    return march.run(
        march.RK3SSP(), right_side, 0.0, jnp.asarray(initial), TIME_STEP, n_steps
    )


def test_the_time_step_is_stable(
    basin_geometry: mx.MeshGeometry,
    operator: solvers.EllipticOperator,
    eddies: np.ndarray,
) -> None:
    psi = solvers.solve_helmholtz(operator, -basin_geometry.vertex_area * eddies)
    flux = mx.dual_flux_from_streamfunction(psi, basin_geometry)
    number = mx.courant_number(flux, basin_geometry, TIME_STEP, at="vertex")
    assert 0.02 < number.max() < 1.0


def test_the_total_vorticity_is_kept_for_ten_days(
    basin_geometry: mx.MeshGeometry,
    operator: solvers.EllipticOperator,
    eddies: np.ndarray,
) -> None:
    final = np.asarray(run(eddies, basin_geometry, operator, 480))
    assert np.isfinite(final).all()
    drift = mx.area_sum(final - eddies, basin_geometry, at="vertex")
    scale = mx.area_sum(np.abs(eddies), basin_geometry, at="vertex")
    assert abs(drift) < 1e-13 * scale
    # and it moved
    assert np.abs(final - eddies).max() > 0.1 * np.abs(eddies).max()


def test_numpy_and_jax_run_the_same_model(
    basin_geometry: mx.MeshGeometry,
    operator: solvers.EllipticOperator,
    eddies: np.ndarray,
) -> None:
    # the matrix, from nothing but the NumPy operators
    mesh, area = basin_geometry.mesh, basin_geometry.vertex_area
    inside = np.flatnonzero(mesh.interior)
    full = mx.stiffness_apply(np.eye(mesh.n_vertices), basin_geometry)
    full = full + np.diag(area) / DEFORMATION_RADIUS**2
    factor = splu(csc_matrix(full[np.ix_(inside, inside)]))

    def invert(source: np.ndarray) -> np.ndarray:
        psi = np.zeros_like(source)
        psi[inside] = factor.solve(source[inside])
        return psi

    def rate(vorticity: np.ndarray) -> np.ndarray:
        found = tendency(vorticity, basin_geometry, invert)
        assert isinstance(found, np.ndarray)
        return found

    vorticity = eddies
    for _ in range(24):
        # the three-stage scheme of Shu and Osher
        first = vorticity + TIME_STEP * rate(vorticity)
        second = 0.75 * vorticity + 0.25 * (first + TIME_STEP * rate(first))
        third = second + TIME_STEP * rate(second)
        vorticity = vorticity / 3.0 + 2.0 / 3.0 * third
    on_jax = run(eddies, basin_geometry, operator, 24)
    np.testing.assert_allclose(on_jax, vorticity, atol=1e-12 * np.abs(eddies).max())


def test_the_adjoint_of_a_run(
    basin_geometry: mx.MeshGeometry,
    operator: solvers.EllipticOperator,
    eddies: np.ndarray,
) -> None:
    """Reverse mode through 24 steps against a centred difference of the cost."""

    @jax.jit
    def cost(initial: jax.Array) -> jax.Array:
        final = run(initial, basin_geometry, operator, 24)
        return 0.5 * mx.area_sum((final / 1e-5) ** 2, basin_geometry, at="vertex")

    initial = jnp.asarray(eddies)
    rng = np.random.default_rng(1)
    direction = jnp.asarray(1e-5 * rng.normal(size=eddies.shape))
    slope = jax.grad(cost)(initial) @ direction
    step = 1e-4
    ahead, behind = (cost(initial + s * step * direction) for s in (1.0, -1.0))
    np.testing.assert_allclose(slope, (ahead - behind) / (2.0 * step), rtol=1e-7)
