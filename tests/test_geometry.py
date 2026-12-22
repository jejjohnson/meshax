"""The metric on the plane and the sphere, the dual rules, and the report."""

from __future__ import annotations

import numpy as np
import pytest
from geophysix.earth import WGS84, sphere
from hypothesis import given, settings, strategies as st

import meshax as mx
from meshax import build


UNIT = sphere(1.0)


class TestPlane:
    def test_the_dual_cells_tile_the_cells(
        self, basin_geometry: mx.MeshGeometry, acute_geometry: mx.MeshGeometry
    ) -> None:
        for geometry in (basin_geometry, acute_geometry):
            np.testing.assert_allclose(
                geometry.vertex_area.sum(), geometry.cell_area.sum(), rtol=1e-14
            )
            assert (geometry.vertex_area > 0.0).all()

    def test_interior_cotangent_weights_are_not_negative(
        self, basin: mx.TriMesh, basin_geometry: mx.MeshGeometry
    ) -> None:
        # the mesh is Delaunay: two opposite angles add up to at most 180°
        inside = ~basin.boundary_edges
        assert basin_geometry.edge_weight[inside].min() > -1e-12

    def test_an_equilateral_mesh(self) -> None:
        geometry = mx.plane_geometry(
            build.triangulate(build.lattice((0.0, 0.0, 40.0, 40.0), 4.0))
        )
        centre = np.linalg.norm(geometry.mesh.vertices - 20.0, axis=1).argmin()
        # w_v = (√3/2) h² and d/ℓ = 1/√3
        np.testing.assert_allclose(
            geometry.vertex_area[centre], np.sqrt(3.0) / 2.0 * 16.0
        )
        edges = geometry.mesh.topology.vertex_edges[centre]
        np.testing.assert_allclose(geometry.edge_weight[edges], 1.0 / np.sqrt(3.0))

    def test_normals_point_from_the_minus_to_the_plus_cell(
        self, basin: mx.TriMesh, basin_geometry: mx.MeshGeometry
    ) -> None:
        inside = ~basin.boundary_edges
        minus, plus = basin_geometry.cell_centre[basin.edge_cells[inside]].swapaxes(
            0, 1
        )
        normal = basin_geometry.edge_normal[inside]
        assert (((plus - minus) * normal).sum(axis=1) > 0.0).all()
        np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1.0, rtol=1e-14)

    def test_voronoi_centres_are_circumcentres(
        self, acute_geometry: mx.MeshGeometry
    ) -> None:
        mesh = acute_geometry.mesh
        corners = mesh.vertices[mesh.cell_vertices]
        distance = np.linalg.norm(corners - acute_geometry.cell_centre[:, None], axis=2)
        np.testing.assert_allclose(distance, distance[:, :1] * np.ones(3), rtol=1e-12)

    def test_dual_length_is_the_distance_between_circumcentres(
        self, acute_geometry: mx.MeshGeometry
    ) -> None:
        mesh = acute_geometry.mesh
        inside = ~mesh.boundary_edges
        ends = acute_geometry.cell_centre[mesh.edge_cells[inside]]
        distance = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        np.testing.assert_allclose(
            acute_geometry.dual_length[inside], distance, rtol=1e-12
        )

    def test_voronoi_area_is_a_quarter_of_the_sum(
        self, acute_geometry: mx.MeshGeometry
    ) -> None:
        # w_v = ¼ ∑_{e∋v} ℓ_e d_e
        mesh = acute_geometry.mesh
        part = 0.25 * acute_geometry.edge_length * acute_geometry.dual_length
        area = np.zeros(mesh.n_vertices)
        np.add.at(area, mesh.edge_vertices, part[:, None])
        np.testing.assert_allclose(acute_geometry.vertex_area, area, rtol=1e-12)

    def test_voronoi_names_the_obtuse_cells(self, basin: mx.TriMesh) -> None:
        with pytest.raises(mx.GeometryError, match=r"\d+ have an angle of 90° or more"):
            mx.plane_geometry(basin, dual=mx.VoronoiDual())

    def test_a_mesh_in_space_is_refused(self) -> None:
        with pytest.raises(mx.GeometryError, match="use sphere_geometry"):
            mx.plane_geometry(mx.icosphere(0))

    @settings(max_examples=20, deadline=None)
    @given(
        seed=st.integers(0, 2**32 - 1),
        shift=st.floats(-1e3, 1e3),
        angle=st.floats(0.0, 6.0),
        scale=st.floats(0.1, 1e4),
    )
    def test_moving_turning_and_scaling(
        self, seed: int, shift: float, angle: float, scale: float
    ) -> None:
        points = np.random.default_rng(seed).uniform(size=(12, 2))
        mesh = build.triangulate(points)
        turn = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )
        moved = mx.from_triangles(scale * (points @ turn + shift), mesh.cell_vertices)
        before, after = mx.plane_geometry(mesh), mx.plane_geometry(moved)
        np.testing.assert_allclose(
            after.vertex_area, scale**2 * before.vertex_area, rtol=1e-6
        )
        np.testing.assert_allclose(
            after.edge_weight, before.edge_weight, rtol=1e-6, atol=1e-6
        )


def test_voronoi_refuses_a_right_angle_at_projected_coordinates() -> None:
    # at 5 × 10⁶ m the corners of a 10 m cell are rounded to 10⁻⁹ m
    square = 10.0 * np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    for angle in np.linspace(0.1, 1.4, 50):
        turn = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )
        corners = square @ turn + np.array([5.0e5, 5.0e6])
        mesh = mx.from_triangles(corners, np.array([[0, 1, 2], [0, 2, 3]]))
        with pytest.raises(mx.GeometryError):
            mx.plane_geometry(mesh, dual=mx.VoronoiDual())


class TestSphere:
    @pytest.mark.parametrize("dual", [mx.MedianDual(), mx.VoronoiDual()])
    def test_the_areas_cover_the_sphere(self, dual: mx.DualRule) -> None:
        earth = sphere(6.4e6)
        geometry = mx.sphere_geometry(
            mx.icosphere(4, earth=earth), earth=earth, dual=dual
        )
        for area in (geometry.cell_area, geometry.vertex_area):
            np.testing.assert_allclose(area.sum(), 4.0 * np.pi * 6.4e6**2, rtol=1e-14)

    def test_the_octant(self) -> None:
        # one eighth of the sphere: three right angles, sides of a quarter circle
        mesh = mx.from_triangles(np.eye(3), np.array([[0, 1, 2]]))
        geometry = mx.sphere_geometry(mesh, earth=UNIT)
        np.testing.assert_allclose(geometry.cell_area, np.pi / 2.0, rtol=1e-14)
        np.testing.assert_allclose(geometry.edge_length, np.pi / 2.0, rtol=1e-14)
        np.testing.assert_allclose(
            geometry.cell_centre, np.full((1, 3), 1.0 / np.sqrt(3.0)), rtol=1e-14
        )

    def test_a_small_cell_has_the_area_of_a_flat_one(self) -> None:
        # 6 mm on an Earth of 6 400 km: the solid angle is 10⁻¹⁸
        offset = 1e-9 * np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        up = np.sqrt(1.0 - (offset**2).sum(axis=1))
        mesh = mx.from_triangles(np.column_stack([offset, up]), np.array([[0, 1, 2]]))
        area = mx.sphere_geometry(mesh, earth=UNIT).cell_area
        np.testing.assert_allclose(area, 0.5e-18, rtol=1e-7)

    def test_normals_are_tangent_and_point_to_the_plus_cell(
        self, sphere_geometries: dict[int, mx.MeshGeometry]
    ) -> None:
        geometry = sphere_geometries[3]
        normal = geometry.edge_normal
        upward = (normal * geometry.edge_centre).sum(axis=1)
        np.testing.assert_allclose(upward, 0.0, atol=1e-15)
        ends = geometry.cell_centre[geometry.mesh.edge_cells]
        across = ((ends[:, 1] - ends[:, 0]) * normal).sum(axis=1)
        np.testing.assert_allclose(across, geometry.dual_length, rtol=2e-2)

    def test_refusals(self) -> None:
        ball = mx.icosphere(1, earth=UNIT)
        with pytest.raises(mx.GeometryError, match="flattening"):
            mx.sphere_geometry(ball, earth=WGS84)
        with pytest.raises(mx.GeometryError, match="42 vertices are not on the sphere"):
            mx.sphere_geometry(ball, earth=sphere(2.0))
        with pytest.raises(mx.GeometryError, match="use plane_geometry"):
            mx.sphere_geometry(
                mx.from_triangles(np.eye(3)[:, :2], np.array([[0, 1, 2]])), earth=UNIT
            )
        inside_out = mx.from_triangles(ball.vertices, ball.cell_vertices[:, ::-1])
        with pytest.raises(mx.GeometryError, match="80 cell"):
            mx.sphere_geometry(inside_out, earth=UNIT)


class TestQuality:
    def test_the_basin(self, basin_geometry: mx.MeshGeometry) -> None:
        report = mx.quality(basin_geometry)
        assert round(report.smallest_angle, 6) == 30.0
        assert round(report.largest_angle, 6) == 120.0
        assert report.n_obtuse > 0
        assert report.n_boundary_loops == 3
        np.testing.assert_allclose(report.shortest_edge, 8.0e3)
        np.testing.assert_allclose(report.longest_edge, 16.0e3)

    def test_a_flat_cell_has_a_negative_weight_at_the_coast(self) -> None:
        flat = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 1.0]])
        mesh = mx.from_triangles(flat, np.array([[0, 1, 2]]))
        report = mx.quality(mx.plane_geometry(mesh))
        assert (report.n_obtuse, report.n_negative_boundary) == (1, 1)
        assert report.n_negative_interior == 0

    def test_a_mesh_that_is_not_delaunay(self) -> None:
        # the long diagonal of a rhombus: 120° on either side
        rhombus = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 1.0], [2.0, -1.0]])
        mesh = mx.from_triangles(rhombus, np.array([[0, 1, 2], [0, 3, 1]]))
        assert mx.quality(mx.plane_geometry(mesh)).n_negative_interior == 1

    def test_a_sphere_has_no_coast(
        self, sphere_geometries: dict[int, mx.MeshGeometry]
    ) -> None:
        assert mx.quality(sphere_geometries[2]).n_boundary_loops == 0
