"""Cutting a mesh to the sea, cleaning it, tagging it and walking its coast."""

from __future__ import annotations

import numpy as np
import pytest

import meshax as mx


@pytest.fixture
def box() -> mx.TriMesh:
    """A square mesh of 200 right triangles, two per unit square."""
    x, y = np.meshgrid(np.arange(11.0), np.arange(11.0))
    points = np.stack([x.ravel(), y.ravel()], axis=1)
    corner = (np.arange(10)[:, None] * 11 + np.arange(10)).ravel()
    lower = np.stack([corner, corner + 1, corner + 12], axis=1)
    upper = np.stack([corner, corner + 12, corner + 11], axis=1)
    return mx.from_triangles(points, np.concatenate([lower, upper]))


def in_box(mesh: mx.TriMesh, x: tuple, y: tuple) -> np.ndarray:
    """Whether each cell is in a rectangle."""
    centre_x, centre_y = mx.cell_centroids(mesh).T
    return (centre_x > x[0]) & (centre_x < x[1]) & (centre_y > y[0]) & (centre_y < y[1])


class TestSelectCells:
    def test_the_coast_is_every_edge_between_sea_and_land(
        self, covering: mx.TriMesh, basin: mx.TriMesh
    ) -> None:
        assert basin.tag_names == ("coast",)
        assert (basin.tagged("coast") == basin.boundary_edges).all()
        assert basin.n_cells < covering.n_cells

    def test_geometry_of_the_kept_cells_is_unchanged(self, box: mx.TriMesh) -> None:
        kept = in_box(box, (0, 5), (0, 10))
        small = mx.select_cells(box, kept)
        np.testing.assert_array_equal(
            small.vertices[small.cell_vertices], box.vertices[box.cell_vertices[kept]]
        )

    @pytest.mark.parametrize(
        ("keep", "message"),
        [
            (np.ones(3, dtype=bool), "200 booleans, one per cell"),
            (np.ones(200), "of float64"),
            (np.zeros(200, dtype=bool), "keeps no cell"),
        ],
    )
    def test_bad_mask(self, box: mx.TriMesh, keep: np.ndarray, message: str) -> None:
        with pytest.raises(mx.MeshError, match=message):
            mx.select_cells(box, keep)


class TestClean:
    def test_a_lake_goes(self, box: mx.TriMesh) -> None:
        sea = in_box(box, (0, 6), (0, 10))
        lake = in_box(box, (8, 10), (0, 10))
        cleaned = mx.clean(mx.select_cells(box, sea | lake))
        assert cleaned.n_cells == sea.sum()
        assert cleaned.euler_characteristic == 1

    def test_a_pinch_vertex_goes(self, box: mx.TriMesh) -> None:
        # two basins that share the vertex (5, 5), and a strait round it
        south_west = in_box(box, (0, 5), (0, 5))
        north_east = in_box(box, (5, 10), (5, 10))
        strait = in_box(box, (0, 10), (9, 10)) | in_box(box, (0, 1), (0, 10))
        pinched = mx.select_cells(box, south_west | north_east | strait)
        with pytest.raises(mx.MeshError, match="cross at vertex"):
            mx.boundary_loops(pinched)
        cleaned = mx.clean(pinched)
        assert 0 < pinched.n_cells - cleaned.n_cells <= 6
        # the land inside has joined the land outside: one coastline
        assert len(mx.boundary_loops(cleaned)) == 1

    def test_tags_survive(self, box: mx.TriMesh) -> None:
        sea = in_box(box, (0, 6), (0, 10)) | in_box(box, (8, 10), (0, 10))
        mesh = mx.select_cells(box, sea, boundary_tag="coast")
        mesh = mx.tag_edges(mesh, lambda s: s[:, 1] == 0.0, tag="open")
        cleaned = mx.clean(mesh)
        assert cleaned.tag_names == ("coast", "open")
        assert cleaned.tagged("open").sum() == 6

    def test_new_boundary_edges_get_the_named_tag(self, box: mx.TriMesh) -> None:
        south_west = in_box(box, (0, 5), (0, 5))
        north_east = in_box(box, (5, 10), (5, 10))
        strait = in_box(box, (0, 10), (9, 10)) | in_box(box, (0, 1), (0, 10))
        pinched = mx.select_cells(box, south_west | north_east | strait)
        cleaned = mx.clean(pinched, boundary_tag="cut")
        assert cleaned.tag_names == ("coast", "cut")
        assert cleaned.tagged("cut").any()

    def test_a_clean_mesh_is_returned_as_it_is(self, basin: mx.TriMesh) -> None:
        assert mx.clean(basin) is basin
        assert mx.clean(whole := mx.icosphere(1)) is whole


class TestTagEdges:
    def test_an_array_and_a_function_agree(self, box: mx.TriMesh) -> None:
        midpoint = box.vertices[box.edge_vertices].mean(axis=1)
        by_array = mx.tag_edges(box, midpoint[:, 0] < 0.6, tag="west")
        by_function = mx.tag_edges(box, lambda s: s[:, 0] < 0.6, tag="west")
        assert by_array.topology == by_function.topology
        # 10 on the side, and 1 at the bottom and at the top
        assert by_array.tagged("west").sum() == 12

    def test_a_name_without_edges_is_dropped(self, box: mx.TriMesh) -> None:
        everywhere = np.ones(box.n_edges, dtype=bool)
        assert mx.tag_edges(box, everywhere, tag="coast").tag_names == ("coast",)

    def test_nothing_selected(self, box: mx.TriMesh) -> None:
        with pytest.raises(mx.MeshError, match="selects no boundary edge"):
            mx.tag_edges(box, ~box.boundary_edges, tag="open")


class TestBoundaryLoops:
    def test_one_loop_per_coastline(self, basin: mx.TriMesh) -> None:
        loops = mx.boundary_loops(basin)
        assert len(loops) == 3
        assert sum(loop.size for loop in loops) == basin.boundary_edges.sum()

    def test_the_sea_is_on_the_left(self, basin: mx.TriMesh) -> None:
        areas = []
        for loop in mx.boundary_loops(basin):
            x, y = basin.vertices[loop].T
            areas.append(0.5 * (x * np.roll(y, -1) - np.roll(x, -1) * y).sum())
        # the outer loop is counter-clockwise, the islands clockwise
        assert sorted(np.sign(areas)) == [-1.0, -1.0, 1.0]
        area = mx.plane_geometry(basin).cell_area.sum()
        np.testing.assert_allclose(sum(areas), area, rtol=1e-12)

    def test_a_sphere_has_none(self) -> None:
        assert mx.boundary_loops(mx.icosphere(1)) == ()


def test_the_mesh_is_delaunay_after_the_cut(basin_geometry: mx.MeshGeometry) -> None:
    assert mx.quality(basin_geometry).n_negative_interior == 0
