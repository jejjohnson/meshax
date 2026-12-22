"""Transport and diffusion: what they conserve, bound and reproduce exactly."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from integrix import march
from jax.test_util import check_grads

import meshax as mx


SCHEMES = {
    "centred": mx.Centred(),
    "upwind": mx.Upwind(),
    "muscl": mx.Muscl(),
    "muscl_green_gauss": mx.Muscl(gradient=mx.GreenGauss()),
    "muscl_smooth": mx.Muscl(limiter=mx.Venkatakrishnan(epsilon=0.1)),
    "muscl_unlimited": mx.Muscl(limiter=mx.Unlimited()),
}
PLACEMENTS = ("vertex", "cell")


def n_volumes(mesh: mx.TriMesh, at: str) -> int:
    """The number of control volumes of a placement."""
    return mesh.n_vertices if at == "vertex" else mesh.n_cells


def current(psi: Any, geometry: mx.MeshGeometry, at: str) -> Any:
    """The flux of a streamfunction through the faces of a placement."""
    if at == "vertex":
        return mx.dual_flux_from_streamfunction(psi, geometry)
    return mx.area_flux_from_streamfunction(psi, geometry)


def closed_current(geometry: mx.MeshGeometry, at: str, seed: int = 0) -> np.ndarray:
    """A random current that does not cross the coast."""
    mesh = geometry.mesh
    psi = np.random.default_rng(seed).normal(size=mesh.n_vertices)
    return current(psi * mesh.interior, geometry, at)


@pytest.mark.parametrize("at", PLACEMENTS)
@pytest.mark.parametrize("name", SCHEMES)
class TestEveryScheme:
    def test_the_total_is_kept(
        self, name: str, at: str, basin_geometry: mx.MeshGeometry
    ) -> None:
        rng = np.random.default_rng(1)
        field = rng.normal(size=n_volumes(basin_geometry.mesh, at))
        flux = closed_current(basin_geometry, at)
        tendency = mx.advect(field, flux, basin_geometry, at=at, scheme=SCHEMES[name])
        scale = mx.area_sum(np.abs(tendency), basin_geometry, at=at)
        assert abs(mx.area_sum(tendency, basin_geometry, at=at)) < 1e-13 * scale

    def test_a_constant_stays(
        self, name: str, at: str, basin_geometry: mx.MeshGeometry
    ) -> None:
        field = np.full(n_volumes(basin_geometry.mesh, at), 35.0)
        flux = closed_current(basin_geometry, at)
        tendency = mx.advect(field, flux, basin_geometry, at=at, scheme=SCHEMES[name])
        # 1e-12 m² s⁻¹ over the smallest control volume, 9 km²
        assert np.abs(tendency).max() < 1e-12 / 9.0e6

    def test_eager_jit_and_vmap_agree(
        self, name: str, at: str, basin_geometry: mx.MeshGeometry
    ) -> None:
        rng = np.random.default_rng(1)
        fields = rng.normal(size=(2, n_volumes(basin_geometry.mesh, at)))
        flux = closed_current(basin_geometry, at)

        def tendency(field: Any, geometry: mx.MeshGeometry) -> Any:
            return mx.advect(field, flux, geometry, at=at, scheme=SCHEMES[name])

        eager = np.stack([tendency(field, basin_geometry) for field in fields])
        scale = np.abs(eager).max()
        batched = tendency(fields, basin_geometry)
        compiled = jax.jit(tendency)(jnp.asarray(fields), basin_geometry)
        mapped = jax.vmap(lambda x: tendency(x, basin_geometry))(jnp.asarray(fields))
        for other in (batched, compiled, mapped):
            np.testing.assert_allclose(other, eager, atol=1e-12 * scale)

    def test_single_precision_is_kept(
        self, name: str, at: str, basin_geometry: mx.MeshGeometry
    ) -> None:
        rng = np.random.default_rng(1)
        field = rng.normal(size=n_volumes(basin_geometry.mesh, at)).astype(np.float32)
        flux = closed_current(basin_geometry, at)
        double = mx.advect(
            field.astype(np.float64), flux, basin_geometry, at=at, scheme=SCHEMES[name]
        )
        single = mx.advect(
            field, flux.astype(np.float32), basin_geometry, at=at, scheme=SCHEMES[name]
        )
        assert single.dtype == np.float32
        np.testing.assert_allclose(single, double, atol=2e-5 * np.abs(double).max())

    def test_the_gradient_against_central_differences(
        self, name: str, at: str, acute_geometry: mx.MeshGeometry
    ) -> None:
        # the draws are generic, so no limiter is at a kink
        rng = np.random.default_rng(3)
        field = jnp.asarray(rng.normal(size=n_volumes(acute_geometry.mesh, at)))
        psi = jnp.asarray(rng.normal(size=acute_geometry.mesh.n_vertices))

        def tendency(field: jax.Array, psi: jax.Array) -> jax.Array:
            flux = current(psi, acute_geometry, at)
            return mx.advect(field, flux, acute_geometry, at=at, scheme=SCHEMES[name])

        check_grads(tendency, (field, psi), order=1, modes=["rev"], eps=1e-6, rtol=1e-5)

    def test_a_flat_field_has_a_finite_gradient(
        self, name: str, at: str, acute_geometry: mx.MeshGeometry
    ) -> None:
        field = jnp.ones(n_volumes(acute_geometry.mesh, at))
        flux = closed_current(acute_geometry, at)
        found = jax.grad(
            lambda x: (
                mx.advect(x, flux, acute_geometry, at=at, scheme=SCHEMES[name]) ** 2
            ).sum()
        )(field)
        assert np.isfinite(found).all()


class TestLinearExactness:
    def test_centred_transport_at_vertices(
        self, basin_geometry: mx.MeshGeometry
    ) -> None:
        # a uniform current (u, v) carrying x: the tendency is −u everywhere
        x, y = np.unstack(basin_geometry.mesh.vertices, axis=1)
        flux = current(0.3 * x - 0.2 * y, basin_geometry, "vertex")
        tendency = mx.advect(x, flux, basin_geometry, at="vertex", scheme=mx.Centred())
        # also next to the coast, and where 8 km cells meet 16 km ones
        interior = basin_geometry.mesh.interior
        np.testing.assert_allclose(tendency[interior], -0.2, rtol=1e-9)

    @pytest.mark.parametrize("at", PLACEMENTS)
    def test_least_squares(self, at: str, basin_geometry: mx.MeshGeometry) -> None:
        mesh = basin_geometry.mesh
        centre = mesh.vertices if at == "vertex" else basin_geometry.cell_centre
        field = 3.0 * centre[:, 0] - 2.0 * centre[:, 1]
        slope = mx.LeastSquares()(field, basin_geometry, at=at)
        if at == "cell":
            # a cell in a corner of the coast has one neighbour or two in a line
            n_open = mesh.boundary_edges[mesh.cell_edges].sum(axis=1)
            slope = slope[n_open < 2]
        np.testing.assert_allclose(slope, slope * 0 + [3.0, -2.0], rtol=1e-9)

    def test_least_squares_along_one_line(self) -> None:
        # two cells: each knows the slope towards the other only
        points = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 2.0], [1.0, -2.0]])
        mesh = mx.from_triangles(points, np.array([[0, 1, 2], [0, 3, 1]]))
        geometry = mx.plane_geometry(mesh)
        field = geometry.cell_centre @ np.array([5.0, 1.0])
        slope = mx.LeastSquares()(field, geometry, at="cell")
        np.testing.assert_allclose(slope, [[0.0, 1.0], [0.0, 1.0]], atol=1e-14)

    @pytest.mark.parametrize("rule", [mx.LeastSquares(), mx.GreenGauss()])
    @pytest.mark.parametrize("at", PLACEMENTS)
    def test_on_a_sphere(
        self,
        rule: mx.GradientRule,
        at: str,
        sphere_geometries: dict[int, mx.MeshGeometry],
    ) -> None:
        # the gradient of z on the sphere is k − z s
        geometry = sphere_geometries[4]
        points = geometry.mesh.vertices if at == "vertex" else geometry.cell_centre
        z = points[:, 2]
        exact = np.array([0.0, 0.0, 1.0]) - z[:, None] * points
        slope = rule(z, geometry, at=at)
        # Green-Gauss at cells stalls at 16 % however fine the mesh, because the
        # line between two centres misses the middle of their edge
        stalls = at == "cell" and isinstance(rule, mx.GreenGauss)
        assert np.abs(slope - exact).max() < (0.2 if stalls else 1e-2)


class TestLimiters:
    @settings(max_examples=50, deadline=None)
    @given(
        increment=st.floats(-1e3, 1e3),
        room=st.floats(0.0, 1e3),
        epsilon=st.floats(0.0, 10.0),
    )
    def test_between_zero_and_one(
        self, increment: float, room: float, epsilon: float
    ) -> None:
        signed_room = np.array([np.copysign(room, increment)])
        for limiter in (mx.BarthJespersen(), mx.Venkatakrishnan(epsilon)):
            factor = limiter.factor(np.array([increment]), signed_room)
            assert 0.0 <= factor[0] <= 1.0

    @pytest.mark.parametrize("at", PLACEMENTS)
    @pytest.mark.parametrize("limiter", [mx.BarthJespersen(), mx.Venkatakrishnan()])
    def test_no_face_value_leaves_the_range(
        self, at: str, limiter: mx.Limiter, basin_geometry: mx.MeshGeometry
    ) -> None:
        # a front: 1 in the west, 0 in the east
        mesh = basin_geometry.mesh
        centre = mesh.vertices if at == "vertex" else basin_geometry.cell_centre
        front = (centre[:, 0] < 1.6e5).astype(float)
        flux = closed_current(basin_geometry, at)
        value = mx.reconstruct(
            front, flux, basin_geometry, at=at, scheme=mx.Muscl(limiter=limiter)
        )
        assert value.min() > -1e-12
        assert value.max() < 1.0 + 1e-12

    def test_venkatakrishnan_leaves_small_variations_alone(self) -> None:
        increment, room = np.array([1e-3]), np.array([1e-4])
        assert mx.Venkatakrishnan().factor(increment, room) < 0.2
        assert mx.Venkatakrishnan(epsilon=1.0).factor(increment, room) > 0.999


class TestUpwind:
    @pytest.mark.parametrize("at", PLACEMENTS)
    def test_it_is_monotone_up_to_a_courant_number_of_one(
        self, at: str, basin_geometry: mx.MeshGeometry
    ) -> None:
        rng = np.random.default_rng(1)
        field = rng.uniform(size=n_volumes(basin_geometry.mesh, at))
        flux = closed_current(basin_geometry, at)
        step = 1.0 / mx.courant_number(flux, basin_geometry, 1.0, at=at).max()
        lowest, highest = field.min(), field.max()
        for _ in range(20):
            field = field + step * mx.advect(
                field, flux, basin_geometry, at=at, scheme=mx.Upwind()
            )
            assert field.min() > lowest - 1e-12
            assert field.max() < highest + 1e-12


class TestBoundary:
    @pytest.fixture
    def channel(self, basin: mx.TriMesh) -> mx.MeshGeometry:
        """The basin with its western and eastern sides open."""
        west = basin.vertices[:, 0].min()
        east = basin.vertices[:, 0].max()
        mesh = mx.tag_edges(basin, lambda s: s[:, 0] < west + 6e3, tag="west")
        mesh = mx.tag_edges(mesh, lambda s: s[:, 0] > east - 6e3, tag="east")
        return mx.plane_geometry(mesh)

    def test_a_uniform_field_stays_uniform_in_an_open_channel(
        self, channel: mx.MeshGeometry
    ) -> None:
        # ψ is constant along each coast, so water crosses the two sides only
        psi = self.streamfunction(channel)
        both = {"west": mx.Dirichlet(4.0), "east": mx.Outflow()}
        edge_flux = mx.area_flux_from_streamfunction(psi, channel)
        for at in PLACEMENTS:
            field = np.full(n_volumes(channel.mesh, at), 4.0)
            flux = current(psi, channel, at)
            through = edge_flux if at == "vertex" else None
            tendency = mx.advect(
                field,
                flux,
                channel,
                at=at,
                scheme=mx.Upwind(),
                boundary=both,
                boundary_flux=through,
            )
            assert np.abs(tendency).max() < 1e-12
            # the same current with walls piles up
            walled = mx.advect(field, flux, channel, at=at, scheme=mx.Upwind())
            assert np.abs(walled).max() > 1e-6

    @staticmethod
    def streamfunction(channel: mx.MeshGeometry) -> np.ndarray:
        """An eastward current that goes round the islands."""
        mesh = channel.mesh
        psi = -mesh.vertices[:, 1].copy()
        for loop in mx.boundary_loops(mesh)[1:]:
            psi[loop] = psi[loop].mean()
        outer = mx.boundary_loops(mesh)[0]
        coast = np.unique(mesh.edge_vertices[mesh.tagged("coast")])
        shore = np.intersect1d(outer, coast)
        low = mesh.vertices[shore, 1] < 1.6e5
        psi[shore[low]] = psi[shore[low]].max()
        psi[shore[~low]] = psi[shore[~low]].min()
        return psi

    def test_what_flows_in(self, channel: mx.MeshGeometry) -> None:
        psi = self.streamfunction(channel)
        edge_flux = mx.area_flux_from_streamfunction(psi, channel)
        mesh = channel.mesh
        outward = np.where(mesh.edge_cells[:, 0] >= 0, 1.0, -1.0) * edge_flux
        entering = -np.minimum(outward, 0.0)[mesh.tagged("west")].sum()
        assert entering > 0.0
        for at in PLACEMENTS:
            field = np.zeros(n_volumes(mesh, at))
            tendency = mx.advect(
                field,
                current(psi, channel, at),
                channel,
                at=at,
                scheme=mx.Centred(),
                boundary={"west": mx.Dirichlet(2.0), "east": mx.Outflow()},
                boundary_flux=edge_flux if at == "vertex" else None,
            )
            total = mx.area_sum(tendency, channel, at=at)
            np.testing.assert_allclose(total, 2.0 * entering, rtol=1e-12)

    def test_the_value_outside_is_differentiable(
        self, channel: mx.MeshGeometry
    ) -> None:
        flux = current(self.streamfunction(channel), channel, "cell")
        field = jnp.zeros(channel.mesh.n_cells)

        def total(condition: mx.Dirichlet) -> jax.Array:
            tendency = mx.advect(
                field,
                flux,
                channel,
                at="cell",
                scheme=mx.Upwind(),
                boundary={"west": condition},
            )
            return mx.area_sum(tendency, channel, at="cell")

        value, slope = jax.value_and_grad(total)(mx.Dirichlet(jnp.asarray(2.0)))
        np.testing.assert_allclose(slope.value, value / 2.0, rtol=1e-12)

    def test_bad_conditions(self, channel: mx.MeshGeometry) -> None:
        mesh = channel.mesh
        at_cells = {"at": "cell", "scheme": mx.Upwind()}
        at_vertices = {"at": "vertex", "scheme": mx.Upwind()}
        flux = np.ones(mesh.n_edges)
        cells, vertices = np.ones(mesh.n_cells), np.ones(mesh.n_vertices)
        with pytest.raises(mx.BoundaryError, match="no tag 'north'"):
            mx.advect(cells, flux, channel, boundary={"north": mx.Wall()}, **at_cells)
        with pytest.raises(mx.BoundaryError, match="must be an EdgeCondition"):
            mx.advect(cells, flux, channel, boundary={"west": 3.0}, **at_cells)
        with pytest.raises(mx.BoundaryError, match="needs 'boundary_flux'"):
            mx.advect(
                vertices, flux, channel, boundary={"west": mx.Outflow()}, **at_vertices
            )
        with pytest.raises(mx.BoundaryError, match="is for a field at vertices"):
            mx.advect(cells, flux, channel, boundary_flux=flux, **at_cells)


@pytest.mark.parametrize("at", ["vertex", "cell"])
def test_a_traced_geometry_with_a_host_field(
    basin_geometry: mx.MeshGeometry, at: Any
) -> None:
    field = np.random.default_rng(0).normal(size=n_volumes(basin_geometry.mesh, at))
    flux = closed_current(basin_geometry, at)

    def tendency(geometry: mx.MeshGeometry, outside: Any) -> Any:
        moved = mx.advect(
            field,
            flux,
            geometry,
            at=at,
            scheme=mx.Muscl(),
            boundary={"coast": mx.Dirichlet(outside)},
            boundary_flux=flux if at == "vertex" else None,
        )
        if at == "cell":
            return moved
        return moved + mx.diffuse(field, geometry, at="vertex", diffusivity=50.0)

    np.testing.assert_allclose(
        jax.jit(tendency)(basin_geometry, 1.0),
        tendency(basin_geometry, 1.0),
        atol=1e-12 * np.abs(field).max(),
    )


def test_a_positive_field_stays_positive_at_cells(
    basin_geometry: mx.MeshGeometry,
) -> None:
    flux = closed_current(basin_geometry, "cell")
    number = mx.courant_number(flux, basin_geometry, 1.0, at="cell").max()
    time_step = 1.0 / (3.0 * number)
    rng = np.random.default_rng(1)
    field = rng.uniform(size=basin_geometry.mesh.n_cells) ** 8
    for _ in range(50):
        field = field + time_step * mx.advect(
            field, flux, basin_geometry, at="cell", scheme=mx.Muscl()
        )
        assert field.min() > -1e-15


class TestDiffuse:
    def test_it_is_the_laplacian_times_the_diffusivity(
        self, acute_geometry: mx.MeshGeometry
    ) -> None:
        rng = np.random.default_rng(0)
        for at in PLACEMENTS:
            field = rng.normal(size=n_volumes(acute_geometry.mesh, at))
            np.testing.assert_allclose(
                mx.diffuse(field, acute_geometry, at=at, diffusivity=3.0),
                3.0 * mx.laplacian(field, acute_geometry, at=at),
                atol=1e-11,
            )

    def test_the_coast_does_not_unmix(self) -> None:
        # the angle opposite the coast is obtuse: its weight is negative
        flat = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 1.0]])
        geometry = mx.plane_geometry(mx.from_triangles(flat, np.array([[0, 1, 2]])))
        field = np.array([1.0, 0.0, 1.0])
        tendency = mx.diffuse(field, geometry, at="vertex", diffusivity=1.0)
        # the maximum must not grow, as it does with the plain Laplacian
        assert tendency[0] <= 0.0
        assert mx.laplacian(field, geometry, at="vertex")[0] > 0.0
        assert abs(mx.area_sum(tendency, geometry, at="vertex")) < 1e-15

    def test_a_diffusivity_per_edge(self, basin_geometry: mx.MeshGeometry) -> None:
        mesh = basin_geometry.mesh
        field = np.random.default_rng(0).normal(size=mesh.n_vertices)
        kappa = np.zeros(mesh.n_edges)
        assert not mx.diffuse(
            field, basin_geometry, at="vertex", diffusivity=kappa
        ).any()

    def test_cells_need_the_voronoi_dual(self, basin_geometry: mx.MeshGeometry) -> None:
        field = np.ones(basin_geometry.mesh.n_cells)
        with pytest.raises(mx.GeometryError, match="diffuse at cells"):
            mx.diffuse(field, basin_geometry, at="cell", diffusivity=1.0)


@pytest.mark.slow
def test_a_cosine_bell_goes_once_round_the_sphere() -> None:
    """The first test of Williamson et al. (1992), on 20 480 cells."""
    from geophysix.earth import sphere

    unit = sphere(1.0)
    geometry = mx.sphere_geometry(
        mx.icosphere(5, earth=unit), earth=unit, dual=mx.VoronoiDual()
    )
    # solid-body rotation once round the z axis in one time unit: ψ = −2π z
    flux = mx.area_flux_from_streamfunction(
        -2.0 * np.pi * geometry.mesh.vertices[:, 2], geometry
    )
    distance = np.arccos(np.clip(geometry.cell_centre[:, 0], -1.0, 1.0))
    bell = np.where(distance < 1 / 3, 0.5 * (1.0 + np.cos(3.0 * np.pi * distance)), 0.0)
    n_steps = 2880
    left = {}
    for name in ("upwind", "muscl"):
        scheme = SCHEMES[name]

        def tendency(time: Any, field: Any, args: Any, scheme: Any = scheme) -> Any:
            del time, args
            return mx.advect(field, flux, geometry, at="cell", scheme=scheme)

        final = march.run(
            march.RK3SSP(), tendency, 0.0, jnp.asarray(bell), 1.0 / n_steps, n_steps
        )
        total = mx.area_sum(bell, geometry, at="cell")
        drift = mx.area_sum(np.asarray(final) - bell, geometry, at="cell") / total
        assert abs(drift) < 1e-12
        error = mx.area_sum((np.asarray(final) - bell) ** 2, geometry, at="cell")
        norm = mx.area_sum(bell**2, geometry, at="cell")
        left[name] = (float(final.max()), float(np.sqrt(error / norm)))
    # first order keeps about a quarter of the peak, second order nine tenths
    assert 0.15 < left["upwind"][0] < 0.35
    assert left["muscl"][0] > 0.85
    assert left["muscl"][1] < 0.1
