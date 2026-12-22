"""The operators against closed forms, and the identities they keep to rounding."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import meshax as mx


type Operator = Callable[[np.ndarray, mx.MeshGeometry], np.ndarray]

# Every operator that is linear in one field, with where that field lives.
LINEAR: dict[str, tuple[str, Operator]] = {
    "area_flux": ("vertex", mx.area_flux_from_streamfunction),
    "dual_flux": ("vertex", mx.dual_flux_from_streamfunction),
    "stiffness": ("vertex", mx.stiffness_apply),
    "cell_gradient": ("vertex", mx.cell_gradient),
    "gradient_vertex": ("vertex", lambda x, g: mx.gradient(x, g, at="vertex")),
    "gradient_cell": ("cell", lambda x, g: mx.gradient(x, g, at="cell")),
    "laplacian_vertex": ("vertex", lambda x, g: mx.laplacian(x, g, at="vertex")),
    "laplacian_cell": ("cell", lambda x, g: mx.laplacian(x, g, at="cell")),
    "divergence_vertex": ("edge", lambda x, g: mx.divergence(x, g, at="vertex")),
    "divergence_cell": ("edge", lambda x, g: mx.divergence(x, g, at="cell")),
    "curl_vertex": ("edge", lambda x, g: mx.curl(x, g, at="vertex")),
    "curl_cell": ("edge", lambda x, g: mx.curl(x, g, at="cell")),
    "area_sum": ("vertex", lambda x, g: mx.area_sum(x, g, at="vertex")),
    "area_mean": ("cell", lambda x, g: mx.area_mean(x, g, at="cell")),
}


def sizes(geometry: mx.MeshGeometry) -> dict[str, int]:
    """The number of values of a field at each placement."""
    mesh = geometry.mesh
    return {"vertex": mesh.n_vertices, "cell": mesh.n_cells, "edge": mesh.n_edges}


def inner_vertices(geometry: mx.MeshGeometry) -> np.ndarray:
    """The interior vertices with no boundary vertex as a neighbour."""
    interior = geometry.mesh.interior
    return interior & interior[geometry.mesh.topology.vertex_neighbours].all(axis=1)


class TestEveryOperator:
    @pytest.mark.parametrize("name", LINEAR)
    def test_eager_jit_and_vmap_agree(
        self, name: str, acute_geometry: mx.MeshGeometry
    ) -> None:
        placement, operator = LINEAR[name]
        size = sizes(acute_geometry)[placement]
        fields = np.random.default_rng(0).normal(size=(3, size))
        one_by_one = np.stack([operator(field, acute_geometry) for field in fields])
        assert isinstance(one_by_one, np.ndarray)
        batched = operator(fields, acute_geometry)
        compiled = jax.jit(operator)(jnp.asarray(fields), acute_geometry)
        mapped = jax.vmap(lambda x: operator(x, acute_geometry))(jnp.asarray(fields))
        for other in (batched, compiled, mapped):
            np.testing.assert_allclose(other, one_by_one, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("name", LINEAR)
    def test_the_dtype_of_the_field_is_kept(
        self, name: str, acute_geometry: mx.MeshGeometry
    ) -> None:
        placement, operator = LINEAR[name]
        field = np.ones(sizes(acute_geometry)[placement], dtype=np.float32)
        assert operator(field, acute_geometry).dtype == np.float32
        assert operator(jnp.asarray(field), acute_geometry).dtype == jnp.float32

    @pytest.mark.parametrize("name", LINEAR)
    def test_the_gradient_is_the_transpose(
        self, name: str, acute_geometry: mx.MeshGeometry
    ) -> None:
        # ⟨y, L x⟩ = ⟨Lᵀ y, x⟩
        placement, operator = LINEAR[name]
        rng = np.random.default_rng(0)
        x = jnp.asarray(rng.normal(size=sizes(acute_geometry)[placement]))
        value, pull = jax.vjp(lambda field: operator(field, acute_geometry), x)
        y = jnp.asarray(rng.normal(size=value.shape))
        np.testing.assert_allclose((y * value).sum(), pull(y)[0] @ x, rtol=1e-10)

    @pytest.mark.parametrize("name", LINEAR)
    def test_a_field_of_the_wrong_length(
        self, name: str, acute_geometry: mx.MeshGeometry
    ) -> None:
        with pytest.raises(mx.MeshError, match="on its last axis, one per"):
            LINEAR[name][1](np.ones(3), acute_geometry)

    def test_an_unknown_placement(self, acute_geometry: mx.MeshGeometry) -> None:
        with pytest.raises(mx.MeshError, match="must be 'cell' or 'vertex'"):
            mx.divergence(np.ones(3), acute_geometry, at="edge")  # ty: ignore

    def test_the_metric_is_differentiable(
        self, acute_geometry: mx.MeshGeometry
    ) -> None:
        # ∂/∂w_v ∑ (T_out / w_v) = −T_out / w_v²
        flux = np.random.default_rng(0).normal(size=acute_geometry.mesh.n_edges)

        def total(geometry: mx.MeshGeometry) -> jax.Array:
            return mx.divergence(jnp.asarray(flux), geometry, at="vertex").sum()

        found = jax.grad(total)(jax.tree.map(jnp.asarray, acute_geometry)).vertex_area
        outflow = mx.divergence(flux, acute_geometry, at="vertex")
        np.testing.assert_allclose(found, -outflow / acute_geometry.vertex_area)


class TestStreamfunction:
    def test_no_cell_gains_water(self, basin_geometry: mx.MeshGeometry) -> None:
        psi = np.random.default_rng(0).normal(size=basin_geometry.mesh.n_vertices)
        flux = mx.area_flux_from_streamfunction(psi, basin_geometry)
        net = mx.divergence(flux, basin_geometry, at="cell") * basin_geometry.cell_area
        assert np.abs(net).max() < 1e-14

    def test_no_dual_cell_gains_water(self, basin_geometry: mx.MeshGeometry) -> None:
        mesh = basin_geometry.mesh
        psi = np.random.default_rng(0).normal(size=mesh.n_vertices)
        flux = mx.dual_flux_from_streamfunction(psi, basin_geometry)
        net = mx.divergence(flux, basin_geometry, at="vertex")
        net = net * basin_geometry.vertex_area
        assert np.abs(net[mesh.interior]).max() < 1e-14
        assert np.abs(net[~mesh.interior]).max() > 1e-2

    def test_a_uniform_eastward_current(self, basin_geometry: mx.MeshGeometry) -> None:
        # v = k × ∇ψ = (−∂ψ/∂y, ∂ψ/∂x), so ψ = −u y
        psi = -2.0 * basin_geometry.mesh.vertices[:, 1]
        flux = mx.area_flux_from_streamfunction(psi, basin_geometry)
        eastward = 2.0 * basin_geometry.edge_normal[:, 0] * basin_geometry.edge_length
        np.testing.assert_allclose(flux, eastward, atol=1e-8)

    def test_the_sign_of_the_dual_flux(self, basin_geometry: mx.MeshGeometry) -> None:
        # a current along an edge goes from its tail to its head
        mesh = basin_geometry.mesh
        psi = -2.0 * mesh.vertices[:, 1]
        flux = mx.dual_flux_from_streamfunction(psi, basin_geometry)
        tail, head = np.unstack(mesh.vertices[mesh.edge_vertices], axis=1)
        along = head - tail
        inside = ~mesh.boundary_edges
        due_east = inside & (np.abs(along[:, 1]) < 1e-6)
        assert (flux[due_east] * along[due_east, 0] > 0.0).all()


class TestLinearFields:
    def test_the_cell_gradient_is_exact(self, basin_geometry: mx.MeshGeometry) -> None:
        x, y = np.unstack(basin_geometry.mesh.vertices, axis=1)
        slope = mx.cell_gradient(3.0 * x - 2.0 * y + 7.0, basin_geometry)
        np.testing.assert_allclose(slope, slope * 0 + [3.0, -2.0], rtol=1e-9)

    def test_the_laplacian_is_zero(self, basin_geometry: mx.MeshGeometry) -> None:
        # cotangent weights are exact for a linear field on any mesh
        x, y = np.unstack(basin_geometry.mesh.vertices, axis=1)
        value = mx.stiffness_apply(3.0 * x - 2.0 * y, basin_geometry)
        interior = basin_geometry.mesh.interior
        assert np.abs(value[interior]).max() < 1e-9 * 320.0e3

    def test_the_cell_laplacian_is_zero(self, acute_geometry: mx.MeshGeometry) -> None:
        # the two-point flux is exact between circumcentres
        x, y = np.unstack(acute_geometry.cell_centre, axis=1)
        value = mx.laplacian(3.0 * x - 2.0 * y, acute_geometry, at="cell")
        mesh = acute_geometry.mesh
        inside = ~mesh.boundary_edges[mesh.cell_edges].any(axis=1)
        assert np.abs(value[inside]).max() < 1e-11

    def test_the_gradient_across_a_face(self, acute_geometry: mx.MeshGeometry) -> None:
        x = acute_geometry.cell_centre[:, 0]
        slope = mx.gradient(x, acute_geometry, at="cell")
        inside = ~acute_geometry.mesh.boundary_edges
        np.testing.assert_allclose(
            slope[inside], acute_geometry.edge_normal[inside, 0], atol=1e-12
        )
        assert (slope[~inside] == 0.0).all()


class TestCurl:
    def test_solid_body_rotation_at_cells(
        self, basin_geometry: mx.MeshGeometry
    ) -> None:
        # v = Ω k × s has the curl 2Ω, and the midpoint rule is exact for it
        mesh = basin_geometry.mesh
        tail, head = np.unstack(mesh.vertices[mesh.edge_vertices], axis=1)
        x, y = np.unstack(basin_geometry.edge_centre, axis=1)
        velocity = 0.5 * np.stack([-y, x], axis=1)
        circulation = (velocity * (head - tail)).sum(axis=1)
        value = mx.curl(circulation, basin_geometry, at="cell")
        np.testing.assert_allclose(value, 1.0, rtol=1e-9)

    def test_solid_body_rotation_at_vertices(
        self, acute_geometry: mx.MeshGeometry
    ) -> None:
        mesh = acute_geometry.mesh
        inside = ~mesh.boundary_edges
        ends = acute_geometry.cell_centre[mesh.edge_cells]
        x, y = np.unstack(ends.mean(axis=1), axis=1)
        velocity = 0.5 * np.stack([-y, x], axis=1)
        circulation = (velocity * (ends[:, 1] - ends[:, 0])).sum(axis=1) * inside
        value = mx.curl(circulation, acute_geometry, at="vertex")
        np.testing.assert_allclose(value[mesh.interior], 1.0, rtol=1e-11)

    def test_the_curl_of_a_gradient_at_vertices(
        self, acute_geometry: mx.MeshGeometry
    ) -> None:
        field = np.random.default_rng(0).normal(size=acute_geometry.mesh.n_cells)
        slope = mx.gradient(field, acute_geometry, at="cell")
        value = mx.curl(slope * acute_geometry.dual_length, acute_geometry, at="vertex")
        assert np.abs(value[acute_geometry.mesh.interior]).max() < 1e-13


class TestLaplacian:
    def test_it_is_symmetric_and_loses_nothing(
        self, acute_geometry: mx.MeshGeometry
    ) -> None:
        rng = np.random.default_rng(0)
        for at, size in (("vertex", 0), ("cell", 1)):
            shape = list(sizes(acute_geometry).values())[size]
            x, y = rng.normal(size=(2, shape))
            left = mx.area_sum(
                y * mx.laplacian(x, acute_geometry, at=at), acute_geometry, at=at
            )
            right = mx.area_sum(
                x * mx.laplacian(y, acute_geometry, at=at), acute_geometry, at=at
            )
            np.testing.assert_allclose(left, right, rtol=1e-12)
            total = mx.area_sum(
                mx.laplacian(x, acute_geometry, at=at), acute_geometry, at=at
            )
            assert abs(total) < 1e-11

    def test_cells_need_the_voronoi_dual(self, basin_geometry: mx.MeshGeometry) -> None:
        field = np.ones(basin_geometry.mesh.n_cells)
        with pytest.raises(mx.GeometryError, match=r"dual=VoronoiDual\(\)"):
            mx.laplacian(field, basin_geometry, at="cell")


def test_a_constant_has_no_gradient_on_a_sphere(
    sphere_geometries: dict[int, mx.MeshGeometry],
) -> None:
    geometry = sphere_geometries[2]
    slope = mx.cell_gradient(np.full(geometry.mesh.n_vertices, 10.0), geometry)
    assert np.abs(slope).max() < 1e-12


def test_courant_number_of_a_uniform_current(
    basin_geometry: mx.MeshGeometry,
) -> None:
    # the hexagonal dual cell of an 8 km lattice: width h, area (√3/2) h²
    mesh = basin_geometry.mesh
    psi = -0.5 * mesh.vertices[:, 1]
    flux = mx.dual_flux_from_streamfunction(psi, basin_geometry)
    number = mx.courant_number(flux, basin_geometry, 3600.0, at="vertex")
    area = basin_geometry.vertex_area
    regular = np.isclose(area, np.sqrt(3.0) / 2.0 * 8.0e3**2)
    regular &= np.isclose(
        basin_geometry.edge_length[mesh.topology.vertex_edges], 8.0e3
    ).all(axis=1)
    # what passes is u times the height 2h/√3 of the hexagon
    expected = 0.5 * 2.0 / np.sqrt(3.0) * 8.0e3 * 3600.0 / area[regular]
    np.testing.assert_allclose(number[regular], expected, rtol=1e-9)
    assert regular.sum() > 50


def unit_harmonic(points: np.ndarray) -> np.ndarray:
    """A degree-2 harmonic, x y + z² / 2 − 1 / 6: its Laplacian is −6 times itself."""
    x, y, z = np.unstack(points, axis=1)
    return x * y + 0.5 * z**2 - 1.0 / 6.0


def relative_error(
    value: np.ndarray, exact: np.ndarray, geometry: mx.MeshGeometry, at: str
) -> float:
    """The area-weighted ℓ² error over the ℓ² norm of the exact field."""
    square = mx.area_sum((value - exact) ** 2, geometry, at=at)
    return float(np.sqrt(square / mx.area_sum(exact**2, geometry, at=at)))


class TestSphere:
    """The orders of accuracy that the design page measured on icospheres."""

    def test_the_divergence_is_first_order(
        self, sphere_geometries: dict[int, mx.MeshGeometry]
    ) -> None:
        # the current ∇Y, whose divergence is −6 Y
        errors = []
        for level in (3, 4):
            geometry = sphere_geometries[level]
            x, y, z = np.unstack(geometry.edge_centre, axis=1)
            slope = np.stack([y, x, z], axis=1)
            # n is tangent, so the radial part of the slope drops out
            flux = (slope * geometry.edge_normal).sum(axis=1) * geometry.edge_length
            value = mx.divergence(flux, geometry, at="cell")
            exact = -6.0 * unit_harmonic(geometry.cell_centre)
            errors.append(relative_error(value, exact, geometry, "cell"))
        assert errors[0] < 2e-2
        assert errors[1] < 0.6 * errors[0]

    def test_the_vertex_laplacian(
        self, sphere_geometries: dict[int, mx.MeshGeometry]
    ) -> None:
        errors = []
        for level in (3, 4):
            geometry = sphere_geometries[level]
            harmonic = unit_harmonic(geometry.mesh.vertices)
            value = mx.laplacian(harmonic, geometry, at="vertex")
            errors.append(relative_error(value, -6.0 * harmonic, geometry, "vertex"))
            # the Voronoi area keeps every vertex within 3 %
            worst = np.abs(value + 6.0 * harmonic).max() / np.abs(6.0 * harmonic).max()
            assert worst < 3e-2
        assert errors[0] < 2.5e-2
        assert errors[1] < 0.6 * errors[0]

    def test_the_cell_laplacian_converges_at_half_order(
        self, sphere_geometries: dict[int, mx.MeshGeometry]
    ) -> None:
        errors = []
        for level in (3, 4):
            geometry = sphere_geometries[level]
            harmonic = unit_harmonic(geometry.cell_centre)
            value = mx.laplacian(harmonic, geometry, at="cell")
            errors.append(relative_error(value, -6.0 * harmonic, geometry, "cell"))
        assert errors[0] < 6e-2
        assert errors[1] < 0.8 * errors[0]
