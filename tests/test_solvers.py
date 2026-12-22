"""The elliptic operators and solves: round trips, conditions and adjoints."""

from __future__ import annotations

from typing import Any

import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.test_util import check_grads

import meshax as mx
from meshax import build, solvers


# 1 / L_d² for a deformation radius of 15 km
SHIFT = 1.0 / 15.0e3**2

SOLVERS = {"cg": None, "lu": solvers.HostLU()}
COAST = {"coast": mx.Dirichlet(0.0)}


@pytest.fixture(params=SOLVERS)
def solver(request: pytest.FixtureRequest) -> Any:
    """Each way to solve."""
    return SOLVERS[request.param]


@pytest.fixture(scope="module")
def small() -> mx.MeshGeometry:
    """A mesh of 86 vertices, for dense comparisons and finite differences."""
    points = build.lattice((0.0, 0.0, 8.0, 8.0), 1.0)
    return mx.plane_geometry(build.triangulate(points, boundary_tag="coast"))


def dense(geometry: mx.MeshGeometry) -> np.ndarray:
    """G as a matrix, one column per unit vector."""
    return mx.stiffness_apply(np.eye(geometry.mesh.n_vertices), geometry)


class TestOperators:
    def test_stiffness_is_the_matrix_of_stiffness_apply(
        self, small: mx.MeshGeometry
    ) -> None:
        found = solvers.stiffness_operator(small).matrix.as_matrix()
        np.testing.assert_allclose(found, dense(small), atol=1e-14)

    def test_dirichlet_leaves_the_interior_block(self, small: mx.MeshGeometry) -> None:
        operator = solvers.helmholtz_operator(small, shift=0.3, boundary=COAST)
        full = dense(small) + 0.3 * np.diag(small.vertex_area)
        inside = np.flatnonzero(small.mesh.interior)
        np.testing.assert_array_equal(operator.free, inside)
        np.testing.assert_allclose(
            operator.matrix.as_matrix(), full[np.ix_(inside, inside)], atol=1e-14
        )
        assert lx.is_positive_semidefinite(operator.matrix)

    def test_a_shift_per_vertex(self, small: mx.MeshGeometry) -> None:
        shift = np.linspace(0.1, 1.0, small.mesh.n_vertices)
        operator = solvers.helmholtz_operator(small, shift=shift)
        full = dense(small) + np.diag(small.vertex_area * shift)
        np.testing.assert_allclose(operator.matrix.as_matrix(), full, atol=1e-14)

    def test_refusals(self, small: mx.MeshGeometry) -> None:
        with pytest.raises(mx.BoundaryError, match="no tag 'open'"):
            solvers.stiffness_operator(small, boundary={"open": mx.Wall()})
        with pytest.raises(mx.BoundaryError, match="a Wall or a Dirichlet"):
            solvers.stiffness_operator(small, boundary={"coast": mx.Outflow()})
        with pytest.raises(mx.SolverError, match="'shift' must be ≥ 0"):
            solvers.helmholtz_operator(small, shift=-1.0)
        lone = mx.from_triangles(np.eye(3)[:, :2], np.array([[0, 1, 2]]))
        with pytest.raises(mx.SolverError, match="every vertex is on a boundary"):
            solvers.stiffness_operator(
                mx.plane_geometry(lone), boundary={"boundary": mx.Dirichlet(0.0)}
            )


class TestSolve:
    def test_round_trip(self, basin_geometry: mx.MeshGeometry, solver: Any) -> None:
        # q → ψ → q at the interior vertices
        mesh, area = basin_geometry.mesh, basin_geometry.vertex_area
        vorticity = 1e-5 * np.random.default_rng(0).normal(size=mesh.n_vertices)
        operator = solvers.helmholtz_operator(
            basin_geometry, shift=SHIFT, boundary=COAST
        )
        psi = solvers.solve_helmholtz(operator, -area * vorticity, solver=solver)
        assert (psi[~mesh.interior] == 0.0).all()
        back = mx.laplacian(psi, basin_geometry, at="vertex") - SHIFT * psi
        np.testing.assert_allclose(
            back[mesh.interior], vorticity[mesh.interior], atol=1e-10 * 1e-5
        )

    def test_a_given_value_on_the_boundary(
        self, basin_geometry: mx.MeshGeometry, solver: Any
    ) -> None:
        # a linear ψ is harmonic, also on an irregular mesh
        x, y = np.unstack(basin_geometry.mesh.vertices, axis=1)
        psi = 0.2 * x - 0.1 * y
        operator = solvers.stiffness_operator(
            basin_geometry, boundary={"coast": mx.Dirichlet(psi)}
        )
        found = solvers.solve_poisson(operator, np.zeros_like(psi), solver=solver)
        np.testing.assert_allclose(found, psi, rtol=1e-8)

    def test_two_tags(self, solver: Any) -> None:
        # 0 in the south and 1 in the north, walls on the sides: ψ = y / H
        corners = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1.0]])
        cells = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4]])
        columns = np.concatenate([corners, corners[3:] + np.array([0.0, 1.0])])
        mesh = mx.from_triangles(columns, np.concatenate([cells, cells + 3]))
        mesh = mx.tag_edges(mesh, lambda s: s[:, 1] == 0.0, tag="south")
        mesh = mx.tag_edges(mesh, lambda s: s[:, 1] == 2.0, tag="north")
        operator = solvers.stiffness_operator(
            mx.plane_geometry(mesh),
            boundary={
                "south": mx.Dirichlet(0.0),
                "north": mx.Dirichlet(1.0),
                "boundary": mx.Wall(),
            },
        )
        found = solvers.solve_poisson(operator, np.zeros(9), solver=solver)
        np.testing.assert_allclose(found, columns[:, 1] / 2.0, atol=1e-12)

    def test_no_condition_at_all(self, small: mx.MeshGeometry, solver: Any) -> None:
        # with a shift and walls, a constant source has a constant solution
        operator = solvers.helmholtz_operator(small, shift=0.5)
        found = solvers.solve_helmholtz(operator, small.vertex_area, solver=solver)
        np.testing.assert_allclose(found, 2.0, rtol=1e-10)

    def test_a_source_of_zero(self, small: mx.MeshGeometry, solver: Any) -> None:
        operator = solvers.helmholtz_operator(small, shift=0.5, boundary=COAST)
        zero = jnp.zeros(small.mesh.n_vertices)
        assert not solvers.solve_helmholtz(operator, zero, solver=solver).any()

    def test_the_unit_of_the_source_does_not_matter(
        self, small: mx.MeshGeometry, solver: Any
    ) -> None:
        operator = solvers.helmholtz_operator(small, shift=0.5, boundary=COAST)
        source = np.random.default_rng(0).normal(size=small.mesh.n_vertices)
        one = solvers.solve_helmholtz(operator, source, solver=solver)
        tiny = solvers.solve_helmholtz(operator, 1e-20 * source, solver=solver)
        np.testing.assert_allclose(1e20 * tiny, one, rtol=1e-9, atol=1e-13)

    def test_eager_jit_and_batches_agree(
        self, small: mx.MeshGeometry, solver: Any
    ) -> None:
        operator = solvers.helmholtz_operator(small, shift=0.5, boundary=COAST)
        sources = np.random.default_rng(0).normal(size=(3, small.mesh.n_vertices))

        def solve(source: Any) -> jax.Array:
            return solvers.solve_helmholtz(operator, source, solver=solver)

        eager = np.stack([solve(source) for source in sources])
        for other in (
            solve(sources),
            jax.jit(solve)(sources),
            jax.vmap(solve)(jnp.asarray(sources)),
        ):
            np.testing.assert_allclose(other, eager, atol=1e-10)

    def test_single_precision(self, small: mx.MeshGeometry, solver: Any) -> None:
        source = np.random.default_rng(0).normal(size=small.mesh.n_vertices)
        operator = solvers.helmholtz_operator(small, shift=0.5, boundary=COAST)
        exact = solvers.solve_helmholtz(operator, source)
        with jax.enable_x64(False):
            single = solvers.helmholtz_operator(small, shift=0.5, boundary=COAST)
            found = solvers.solve_helmholtz(
                single, source.astype(np.float32), solver=solver
            )
        assert found.dtype == jnp.float32
        np.testing.assert_allclose(found, exact, atol=1e-5)

    def test_refusals(self, small: mx.MeshGeometry) -> None:
        source = np.ones(small.mesh.n_vertices)
        floating = solvers.stiffness_operator(small)
        with pytest.raises(mx.SolverError, match="up to a constant"):
            solvers.solve_poisson(floating, source)
        shifted = solvers.helmholtz_operator(small, shift=1.0)
        with pytest.raises(mx.SolverError, match="use solve_helmholtz"):
            solvers.solve_poisson(shifted, source)
        with pytest.raises(mx.MeshError, match="'integrated_source' needs"):
            solvers.solve_helmholtz(shifted, source[:3])
        with pytest.raises(mx.SolverError, match="symmetric SparseOperator"):
            solvers.HostLU().solve(lx.DiagonalLinearOperator(jnp.ones(3)), jnp.ones(3))


class TestAdjoint:
    def test_against_central_differences(
        self, small: mx.MeshGeometry, solver: Any
    ) -> None:
        rng = np.random.default_rng(0)
        source = jnp.asarray(rng.normal(size=small.mesh.n_vertices))
        shift = jnp.asarray(rng.uniform(0.2, 1.0, size=small.mesh.n_vertices))
        value = jnp.asarray(rng.normal(size=small.mesh.n_vertices))

        def solve(source: Any, shift: Any, value: Any) -> jax.Array:
            operator = solvers.helmholtz_operator(
                small, shift=shift, boundary={"coast": mx.Dirichlet(value)}
            )
            return solvers.solve_helmholtz(operator, source, solver=solver)

        check_grads(
            solve, (source, shift, value), order=1, modes=["rev"], eps=1e-5, rtol=1e-6
        )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("size", [1e-12, 1e-6, 1e6])
    def test_a_small_cotangent_is_solved_as_well_as_a_large_one(
        self, small: mx.MeshGeometry, size: float, dtype: Any
    ) -> None:
        # the gradient of a scaled cost is the scaled gradient of the cost
        rng = np.random.default_rng(0)
        source, weight = rng.normal(size=(2, small.mesh.n_vertices)).astype(dtype)
        geometry = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype=dtype), small)
        operator = solvers.helmholtz_operator(
            geometry, shift=dtype(0.5), boundary={"coast": mx.Dirichlet(dtype(0.0))}
        )

        def cost(source: Any, size: float) -> jax.Array:
            return size * (weight * solvers.solve_helmholtz(operator, source)).sum()

        found = jax.grad(cost)(jnp.asarray(source), size) / size
        assert found.dtype == dtype
        exact = solvers.solve_helmholtz(operator, weight, solver=solvers.HostLU())
        # ten times the tolerance of the default solver
        limit = 1e-5 if dtype == np.float32 else 1e-11
        np.testing.assert_allclose(found, exact, atol=limit)

    def test_the_factor_follows_the_matrix(self, small: mx.MeshGeometry) -> None:
        # the factors are kept by the content of the matrix, not by its shape
        source = np.random.default_rng(0).normal(size=small.mesh.n_vertices)

        @jax.jit
        def solve(shift: Any) -> jax.Array:
            operator = solvers.helmholtz_operator(small, shift=shift)
            return solvers.solve_helmholtz(operator, source, solver=solvers.HostLU())

        for shift in np.linspace(0.1, 1.0, 12):
            operator = solvers.helmholtz_operator(small, shift=shift)
            np.testing.assert_allclose(
                operator.matrix.mv(solve(shift)), source, atol=1e-11
            )


def test_any_gaussx_solver_will_do(small: mx.MeshGeometry) -> None:
    source = np.random.default_rng(0).normal(size=small.mesh.n_vertices)
    operator = solvers.helmholtz_operator(small, shift=0.5, boundary=COAST)
    direct = solvers.solve_helmholtz(operator, source, solver=gl.SparseCholeskySolver())
    np.testing.assert_allclose(
        direct, solvers.solve_helmholtz(operator, source), atol=1e-10
    )


def test_a_kernel_goes_round_an_island() -> None:
    """A diffusion kernel is smaller behind land than across water.

    φ ∝ (W + ρ²/4 G)⁻¹ W (W + ρ²/4 G)⁻¹ e_v, which is a Helmholtz operator with
    the shift 4/ρ² and walls at the coast.
    """
    covering = build.triangulate(build.lattice((0.0, 0.0, 120.0, 120.0), 3.0))
    x, y = np.unstack(mx.cell_centroids(covering), axis=1)
    # a long island across the middle of the eastern half
    island = (np.abs(y - 60.0) < 6.0) & (x > 50.0) & (x < 110.0)
    mesh = mx.clean(mx.select_cells(covering, ~island))
    geometry = mx.plane_geometry(mesh)
    x, y = np.unstack(mesh.vertices, axis=1)
    source = np.hypot(x - 80.0, y - 45.0).argmin()
    operator = solvers.helmholtz_operator(geometry, shift=4.0 / 20.0**2)
    unit = np.zeros(mesh.n_vertices)
    unit[source] = 1.0
    once = solvers.solve_helmholtz(operator, unit)
    kernel = solvers.solve_helmholtz(operator, geometry.vertex_area * once)
    behind = np.hypot(x - 80.0, y - 75.0).argmin()
    in_the_open = np.hypot(x - 50.0, y - 45.0).argmin()
    assert (kernel > 0.0).all()
    assert kernel[behind] < 0.2 * kernel[in_the_open]


def test_every_basin_needs_a_given_value_or_a_shift() -> None:
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    two = np.concatenate([corners, corners + 5.0])
    mesh = mx.from_triangles(two, np.array([[0, 1, 2], [3, 4, 5]]))
    mesh = mx.tag_edges(mesh, np.arange(6) == 0, tag="open")
    operator = solvers.stiffness_operator(
        mx.plane_geometry(mesh), boundary={"open": mx.Dirichlet(0.0)}
    )
    with pytest.raises(mx.SolverError, match="up to a constant"):
        solvers.solve_poisson(operator, np.zeros(6))
    # a shift in one of the two is not enough either
    geometry = mx.plane_geometry(mesh)
    shift = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    with pytest.raises(mx.SolverError, match="up to a constant"):
        solvers.solve_helmholtz(
            solvers.helmholtz_operator(geometry, shift=shift), np.zeros(6)
        )
    # but a value in the first and a shift in the second are
    operator = solvers.helmholtz_operator(
        geometry, shift=1.0 - shift, boundary={"open": mx.Dirichlet(2.0)}
    )
    found = solvers.solve_helmholtz(operator, np.zeros(6))
    np.testing.assert_allclose(found, [2.0, 2.0, 2.0, 0.0, 0.0, 0.0], atol=1e-10)
