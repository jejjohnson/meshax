"""`TriMesh`, its tables, and the ways to make one."""

from __future__ import annotations

import jax
import numpy as np
import pytest
from geophysix.earth import sphere
from hypothesis import given, settings, strategies as st

import meshax as mx
from meshax import build


SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
HALVES = np.array([[0, 1, 2], [0, 2, 3]])


def incidence(mesh: mx.TriMesh) -> tuple[np.ndarray, np.ndarray]:
    """B_ce and B_ev as dense matrices."""
    cell_edge = np.zeros((mesh.n_cells, mesh.n_edges))
    rows = np.arange(mesh.n_cells)[:, None]
    cell_edge[rows, mesh.cell_edges] = mesh.cell_edge_sign
    edge_vertex = np.zeros((mesh.n_edges, mesh.n_vertices))
    rows = np.arange(mesh.n_edges)
    edge_vertex[rows, mesh.edge_vertices[:, 0]] = -1
    edge_vertex[rows, mesh.edge_vertices[:, 1]] = 1
    return cell_edge, edge_vertex


class TestTables:
    def test_boundary_of_a_boundary_is_empty(self, basin: mx.TriMesh) -> None:
        cell_edge, edge_vertex = incidence(basin)
        assert not (cell_edge @ edge_vertex).any()

    def test_edge_cells_agree_with_the_signs(self, basin: mx.TriMesh) -> None:
        cell_edge, _ = incidence(basin)
        for side, sign in ((0, 1), (1, -1)):
            cells = basin.edge_cells[:, side]
            present = cells >= 0
            edges = np.flatnonzero(present)
            assert (cell_edge[cells[present], edges] == sign).all()
        assert (np.abs(cell_edge).sum(axis=0) == 2 - basin.boundary_edges).all()

    def test_edges_are_sorted_and_go_up(self, basin: mx.TriMesh) -> None:
        tail, head = basin.edge_vertices.T
        assert (tail < head).all()
        key = tail * basin.n_vertices + head
        assert (np.diff(key) > 0).all()

    def test_the_vertex_table_inverts_the_edge_table(self, basin: mx.TriMesh) -> None:
        _, edge_vertex = incidence(basin)
        topology = basin.topology
        rebuilt = np.zeros_like(edge_vertex)
        rows = np.broadcast_to(
            np.arange(basin.n_vertices)[:, None], topology.vertex_edges.shape
        )
        np.add.at(rebuilt, (topology.vertex_edges, rows), -topology.vertex_edge_sign)
        assert (rebuilt == edge_vertex).all()

    def test_euler_characteristic_counts_the_islands(self, basin: mx.TriMesh) -> None:
        assert basin.euler_characteristic == 1 - 2

    def test_interior_vertices_touch_no_boundary_edge(self, basin: mx.TriMesh) -> None:
        on_boundary = np.unique(basin.edge_vertices[basin.boundary_edges])
        assert (np.flatnonzero(~basin.interior) == on_boundary).all()

    @settings(max_examples=20, deadline=None)
    @given(seed=st.integers(0, 2**32 - 1), n_points=st.integers(4, 60))
    def test_any_triangulation_is_a_disc(self, seed: int, n_points: int) -> None:
        points = np.random.default_rng(seed).uniform(size=(n_points, 2))
        mesh = build.triangulate(points)
        cell_edge, edge_vertex = incidence(mesh)
        assert mesh.euler_characteristic == 1
        assert not (cell_edge @ edge_vertex).any()


class TestFromTriangles:
    def test_numbering_of_the_vertices_does_not_matter(self) -> None:
        order = np.array([2, 0, 3, 1])
        renumbered = np.argsort(order)[HALVES]
        mesh = mx.from_triangles(SQUARE[order], renumbered)
        assert mx.plane_geometry(mesh).cell_area.tolist() == [0.5, 0.5]

    @pytest.mark.parametrize(
        ("vertices", "triangles", "message"),
        [
            (SQUARE[:, :1], HALVES, "'vertices' must have shape"),
            (SQUARE, HALVES[:, :2], "'triangles' must have shape"),
            (SQUARE, HALVES[:0], "'triangles' must have shape"),
            (SQUARE, HALVES.astype(float), "integer indices"),
            (SQUARE, HALVES + 1, r"must lie in \[0, 3\], got \[1, 4\]"),
            (SQUARE, HALVES - 1, r"got \[-1, 2\]"),
            (SQUARE, np.array([[0, 1, 1]]), "names a vertex twice"),
            (SQUARE, HALVES[:1], "1 vertices belong to no cell"),
            (SQUARE * np.nan, HALVES, "must be finite"),
            (SQUARE, np.array([[0, 1, 2], [0, 1, 3]]), "two cells on one side"),
        ],
    )
    def test_bad_input(
        self, vertices: np.ndarray, triangles: np.ndarray, message: str
    ) -> None:
        with pytest.raises(mx.MeshError, match=message):
            mx.from_triangles(vertices, triangles)

    def test_cells_oriented_against_each_other_in_3d(self) -> None:
        raised = np.concatenate([SQUARE, np.ones((4, 1))], axis=1)
        with pytest.raises(mx.MeshError, match="not oriented alike"):
            mx.from_triangles(raised, np.array([[0, 1, 2], [0, 3, 2]]))

    def test_the_input_is_not_changed(self) -> None:
        clockwise = HALVES[:, ::-1].copy()
        mx.from_triangles(SQUARE, clockwise)
        assert (clockwise == HALVES[:, ::-1]).all()

    def test_unknown_tag(self) -> None:
        mesh = mx.from_triangles(SQUARE, HALVES)
        with pytest.raises(mx.MeshError, match="no tag 'coast'"):
            mesh.tagged("coast")


class TestPytree:
    def test_the_coordinates_are_the_only_leaf(self, basin: mx.TriMesh) -> None:
        leaves, treedef = jax.tree.flatten(basin)
        assert len(leaves) == 1
        assert jax.tree.unflatten(treedef, leaves).topology == basin.topology

    def test_equal_topologies_do_not_retrace(self) -> None:
        traces = []

        @jax.jit
        def count(mesh: mx.TriMesh) -> jax.Array:
            traces.append(1)
            return mesh.vertices.sum()

        for scale in (1.0, 2.0):
            count(mx.from_triangles(scale * SQUARE, HALVES))
        assert len(traces) == 1
        count(mx.from_triangles(SQUARE, HALVES[:, [1, 2, 0]]))
        assert len(traces) == 2

    def test_the_tables_are_read_only(self) -> None:
        mesh = mx.from_triangles(SQUARE, HALVES)
        with pytest.raises(ValueError, match="read-only"):
            mesh.edge_tag[0] = 5

    def test_topologies_with_other_tags_differ(self) -> None:
        first = mx.from_triangles(SQUARE, HALVES, boundary_tag="a").topology
        second = mx.from_triangles(SQUARE, HALVES, boundary_tag="b").topology
        assert first != second
        assert first != "a"


class TestIcosphere:
    @pytest.mark.parametrize("level", [0, 3])
    def test_counts(self, level: int) -> None:
        mesh = mx.icosphere(level)
        counts = (mesh.n_vertices, mesh.n_edges, mesh.n_cells)
        assert counts == (10 * 4**level + 2, 30 * 4**level, 20 * 4**level)
        assert mesh.tag_names == ()

    def test_vertices_are_on_the_sphere(self) -> None:
        mesh = mx.icosphere(3, earth=sphere(5.0))
        radius = np.linalg.norm(mesh.vertices, axis=1)
        np.testing.assert_allclose(radius, 5.0, rtol=1e-15)
