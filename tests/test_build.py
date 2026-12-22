"""Graded lattices, triangulation and smoothing."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import meshax as mx
from meshax import build


BOX = (0.0, 0.0, 64.0, 48.0)


def rows(points: np.ndarray) -> set[tuple[float, float]]:
    """The points as a set, to a millionth."""
    return {tuple(point) for point in np.round(points, 6).tolist()}


class TestLattice:
    def test_neighbours_are_one_spacing_apart(self) -> None:
        points = build.lattice(BOX, 4.0)
        gaps = np.linalg.norm(points[:, None] - points[None], axis=2)
        np.fill_diagonal(gaps, np.inf)
        np.testing.assert_allclose(gaps.min(axis=1), 4.0)
        assert (points >= -1e-9).all()
        assert (points <= np.array([64.0, 48.0]) + 1e-9).all()

    def test_coarse_lattices_are_nested(self) -> None:
        fine = rows(build.lattice(BOX, lambda s: np.where(s[:, 0] < 9.0, 2.0, 8.0)))
        assert rows(build.lattice(BOX, 8.0)) < fine

    def test_grading(self) -> None:
        spacing = build.Graded(2.0, 4.0, band=16.0, distance=lambda s: s[:, 0])
        points = build.lattice(BOX, spacing)
        report = mx.quality(mx.plane_geometry(build.triangulate(points)))
        np.testing.assert_allclose(report.shortest_edge, 2.0)
        near = points[points[:, 0] <= 16.0]
        assert rows(near) == {p for p in rows(build.lattice(BOX, 2.0)) if p[0] <= 16.0}

    def test_a_small_patch_is_seen(self) -> None:
        # a disc of radius 3 is narrower than a 64th of the box
        side = 1000.0

        def spacing(s: np.ndarray) -> np.ndarray:
            return np.where(np.hypot(*(s - 501.0).T) < 3.0, 1.0, 32.0)

        points = build.lattice((0.0, 0.0, side, side), spacing)
        gaps = np.linalg.norm(points[:, None] - points[None], axis=2)
        np.fill_diagonal(gaps, np.inf)
        np.testing.assert_allclose(gaps.min(), 1.0)

    @pytest.mark.parametrize(
        ("bounds", "spacing", "message"),
        [
            ((1.0, 0.0, 0.0, 1.0), 1.0, "'bounds' must be"),
            (BOX, 0.0, "must be positive"),
            (BOX, lambda s: -np.ones(len(s)), "must be positive"),
            (BOX, lambda s: np.where(s[:, 0] < 9.0, 1e-3, 8.0), "over 4096"),
        ],
    )
    def test_bad_input(self, bounds: tuple, spacing: object, message: str) -> None:
        with pytest.raises(mx.MeshError, match=message):
            build.lattice(bounds, spacing)  # ty: ignore[invalid-argument-type]

    def test_graded_needs_an_order(self) -> None:
        with pytest.raises(mx.MeshError, match="fine ≤ coarse"):
            build.Graded(8.0, 4.0, band=1.0, distance=lambda s: s[:, 0])


def test_a_spacing_between_two_lattices_takes_the_finer_one() -> None:
    box = (0.0, 0.0, 16.0, 16.0)

    def spacing(points: np.ndarray) -> np.ndarray:
        return np.where(points[:, 0] < 8.0, 1.5, 2.0)

    found, finer = build.lattice(box, spacing), build.lattice(box, 1.0)
    west = finer[finer[:, 0] < 8.0]
    assert rows(found[found[:, 0] < 8.0]) == rows(west)


class TestTriangulate:
    def test_far_from_the_origin(self) -> None:
        points = build.lattice(BOX, 4.0)
        near, far = build.triangulate(points), build.triangulate(points + 1e7)
        assert near.n_cells == far.n_cells

    def test_a_sliver_on_the_hull_is_dropped(self) -> None:
        points = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1e-9], [1.0, 1.0]])
        mesh = build.triangulate(points)
        assert mesh.n_cells == 2
        assert mesh.n_vertices == 4

    @pytest.mark.parametrize(
        "points", [np.zeros((2, 2)), np.arange(8.0).reshape(4, 2), np.ones((4, 3))]
    )
    def test_bad_points(self, points: np.ndarray) -> None:
        with pytest.raises(mx.MeshError, match="points"):
            build.triangulate(points)

    def test_without_scipy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "scipy.spatial", None)
        with pytest.raises(mx.MissingExtraError, match=r"meshax\[scipy\]"):
            build.triangulate(np.eye(2))


class TestSmooth:
    def test_a_graded_mesh_gets_better(self, basin: mx.TriMesh) -> None:
        smoothed = build.smooth(basin, n_iterations=10)
        before = mx.quality(mx.plane_geometry(basin))
        after = mx.quality(mx.plane_geometry(smoothed))
        assert after.n_obtuse < before.n_obtuse
        assert smoothed.topology is basin.topology
        fixed = ~basin.interior
        np.testing.assert_array_equal(smoothed.vertices[fixed], basin.vertices[fixed])

    def test_no_cell_folds(self) -> None:
        # the mean of the neighbours is outside this dart
        points = np.array([[0, 0], [10, 5], [0, 10], [9, 5], [9.5, 5.0]])
        cells = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        mesh = mx.from_triangles(points, cells)
        smoothed = build.smooth(mesh, n_iterations=3, relaxation=1.0)
        area = mx.plane_geometry(smoothed).cell_area.sum()
        np.testing.assert_allclose(area, mx.plane_geometry(mesh).cell_area.sum())

    def test_bad_arguments(self, basin: mx.TriMesh) -> None:
        with pytest.raises(mx.MeshError, match="on the plane"):
            build.smooth(mx.icosphere(0))
        with pytest.raises(mx.MeshError, match="relaxation"):
            build.smooth(basin, relaxation=2.0)

    def test_a_flat_cell_on_the_boundary_does_not_stop_it(self) -> None:
        points = [[0, 0], [1, 0], [1, 1], [0, 1], [0.7, 0.6], [0.5, 0]]
        cells = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [1, 0, 5]]
        mesh = mx.from_triangles(np.array(points, dtype=float), np.array(cells))
        moved = build.smooth(mesh, relaxation=1.0)
        np.testing.assert_allclose(moved.vertices[4], 0.5, atol=1e-12)
