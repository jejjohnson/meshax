"""Host-side meshing: graded lattices of points, their triangulation, smoothing."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import einx
import numpy as np
from jaxtyping import Float

from meshax._src.mesh import TriMesh, double_area, from_triangles
from meshax.exceptions import MeshError, MissingExtraError


__all__ = ["Graded", "lattice", "smooth", "triangulate"]


# How many times `lattice` may halve the coarsest spacing.
_MAX_LEVELS = 12

# A triangle whose height is below this fraction of its longest edge is dropped.
_SLIVER = 1e-6


@dataclasses.dataclass(frozen=True)
class Graded:
    """A spacing that is fine near the coast and coarse away from it.

        h(s) = h_fine if distance(s) ≤ band, else h_coarse

    Args:
        fine: h_fine, the spacing near the coast.
        coarse: h_coarse, the spacing elsewhere.
        band: How far from the coast the fine spacing reaches.
        distance: The distance to the coast of points (N, 2), one value each.

    Examples:
        >>> import numpy as np
        >>> from meshax import build
        >>> spacing = build.Graded(4.0, 8.0, band=40.0, distance=lambda s: s[:, 0])
        >>> spacing(np.array([[10.0, 0.0], [90.0, 0.0]])).tolist()
        [4.0, 8.0]
    """

    fine: float
    coarse: float
    band: float
    distance: Callable[[Float[np.ndarray, "point 2"]], Any]

    def __post_init__(self) -> None:
        if not 0.0 < self.fine <= self.coarse:
            msg = f"0 < fine ≤ coarse is needed, got {self.fine} and {self.coarse}"
            raise MeshError(msg)

    def __call__(
        self, points: Float[np.ndarray, "point 2"]
    ) -> Float[np.ndarray, " point"]:
        near = np.asarray(self.distance(points)) <= self.band
        return np.where(near, self.fine, self.coarse)


def _spacing_at(
    spacing: float | Callable[[np.ndarray], Any], points: Float[np.ndarray, "point 2"]
) -> Float[np.ndarray, " point"]:
    """h(s) at each point.

    Raises:
        MeshError: If it is not one positive number per point.
    """
    value = spacing(points) if callable(spacing) else spacing
    wanted = np.broadcast_to(np.asarray(value, dtype=np.float64), points.shape[:1])
    if not (wanted > 0.0).all():
        msg = "'spacing' must be positive everywhere"
        raise MeshError(msg)
    return wanted


def lattice(
    bounds: tuple[float, float, float, float],
    spacing: float | Callable[[Float[np.ndarray, "point 2"]], Any],
) -> Float[np.ndarray, "point 2"]:
    """The points of nested equilateral lattices that follow a spacing.

    Every lattice has half the spacing of the one before and contains it, so
    the vertices of a coarse mesh are a subset of those of a finer one.

    Algorithm:
        1. Find the finest level that is needed: h_finest = h_max / 2^L ≤ min h(s).
        2. Lay an equilateral lattice of spacing h_finest over the box.
        3. Give each point the coarsest level whose lattice contains it.
        4. Round h(s) down to the spacing of a lattice, and keep a point if its
           own level is that one or a coarser one.

    Args:
        bounds: (x_min, y_min, x_max, y_max) of the box.
        spacing: h, a number or a function of points (N, 2). Its largest value
            divided by any other should be a power of two; in between, the finer
            lattice is used.

    Returns:
        The points inside the box, by row and then by column.

    Raises:
        MeshError: If the box is empty, or the spacing is not positive or varies
            by more than a factor of 4096.

    Examples:
        A uniform lattice, then one that is finer on the left:

        >>> import numpy as np
        >>> from meshax import build
        >>> box = (0.0, 0.0, 8.0, 8.0)
        >>> build.lattice(box, 2.0).shape
        (23, 2)
        >>> finer = lambda s: np.where(s[:, 0] < 4.0, 1.0, 2.0)
        >>> graded = build.lattice(box, finer)
        >>> 23 < graded.shape[0] < build.lattice(box, 1.0).shape[0]
        True
    """
    x_min, y_min, x_max, y_max = bounds
    if not (x_min < x_max and y_min < y_max):
        msg = f"'bounds' must be (x_min, y_min, x_max, y_max), got {bounds}"
        raise MeshError(msg)

    # --- the levels ---
    coarsest, finest = _spacing_range(bounds, spacing)
    n_levels = math.ceil(math.log2(coarsest / finest) - 1e-9)
    if n_levels > _MAX_LEVELS:
        msg = f"'spacing' varies by a factor of {coarsest / finest:.3g}, over 4096"
        raise MeshError(msg)
    fine = coarsest / 2**n_levels

    # --- the finest lattice ---
    # s = s_min + h (i + j/2, j √3/2), with i shifted to start at the box
    row_height = fine * math.sqrt(3.0) / 2.0
    n_rows = math.floor((y_max - y_min) / row_height + 1e-9) + 1
    n_columns = math.floor((x_max - x_min) / fine + 1e-9) + 1
    row, column = np.meshgrid(np.arange(n_rows), np.arange(n_columns), indexing="ij")
    # row j starts at i = −⌊j/2⌋, so that x starts at 0 or at h/2
    index = column - row // 2
    x = x_min + fine * (index + 0.5 * row)
    y = y_min + row_height * row
    inside = x <= x_max + 1e-9 * fine
    points = np.stack([x[inside], y[inside]], axis=1)

    # --- the level of each point ---
    # a point is on the lattice of spacing 2^m h if 2^m divides i and j
    level = np.zeros(points.shape[0], dtype=np.int64)
    for power in range(1, n_levels + 1):
        on_row = row[inside] % 2**power == 0
        on_column = index[inside] % 2**power == 0
        level[on_row & on_column] = power
    # the coarsest lattice that is at least as fine as h(s): 2^m h_finest ≤ h(s)
    wanted = _spacing_at(spacing, points)
    wanted_level = np.floor(np.log2(wanted / fine) + 1e-9)
    return points[level >= wanted_level]


def _spacing_range(
    bounds: tuple[float, float, float, float],
    spacing: float | Callable[[np.ndarray], Any],
) -> tuple[float, float]:
    """The largest and the smallest h(s) in the box.

    Algorithm:
        1. Read h on a square grid of 65 points a side.
        2. Halve the step of the grid until it is no longer than the smallest h
           found, so that a fine patch wider than its own spacing is seen.
    """
    x_min, y_min, x_max, y_max = bounds
    if not callable(spacing):
        value = float(_spacing_at(spacing, np.zeros((1, 2)))[0])
        return value, value
    side = max(x_max - x_min, y_max - y_min)
    n_steps = 64
    while True:
        x, y = np.meshgrid(
            np.linspace(x_min, x_max, n_steps + 1),
            np.linspace(y_min, y_max, n_steps + 1),
        )
        points = np.stack([x.ravel(), y.ravel()], axis=1)
        wanted = _spacing_at(spacing, points)
        smallest = float(wanted.min())
        if side / n_steps <= smallest or n_steps >= 2**_MAX_LEVELS:
            return float(wanted.max()), smallest
        n_steps *= 2


def triangulate(points: Any, *, boundary_tag: str = "boundary") -> TriMesh:
    """The Delaunay triangulation of points on the plane, from SciPy.

    No vertex lies inside the circle through the corners of another cell, so
    every interior cotangent weight is non-negative. It covers the convex hull:
    cut it to the sea with [`select_cells`][meshax.select_cells].

    Args:
        points: The points, (N, 2). They become the vertices, in this order.
        boundary_tag: The tag given to the edges of the hull.

    Returns:
        The mesh, without slivers along the hull and the points only they used.

    Raises:
        MeshError: If there are fewer than three points, or all on one line.
        MissingExtraError: If SciPy is not installed.

    Examples:
        >>> from meshax import build
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 2.0))
        >>> mesh.n_vertices, mesh.n_cells, mesh.euler_characteristic
        (23, 32, 1)
    """
    try:
        from scipy.spatial import Delaunay, QhullError
    except ImportError as err:
        msg = "meshax.build needs SciPy: install 'meshax[scipy]'"
        raise MissingExtraError(msg) from err
    vertices = np.asarray(points, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or vertices.shape[0] < 3:
        msg = f"'points' must have shape (N, 2) with N ≥ 3, got {vertices.shape}"
        raise MeshError(msg)
    # Qhull works to an absolute tolerance: centre the points and scale them to 1
    centre = einx.mean("[point] dim", vertices)
    extent = np.ptp(vertices, axis=0).max()
    if not extent > 0.0:
        msg = "the points are all the same"
        raise MeshError(msg)
    try:
        triangles = Delaunay((vertices - centre) / extent).simplices.astype(np.int64)
    except (QhullError, ValueError) as err:
        msg = f"the points have no triangulation: {err}"
        raise MeshError(msg) from err
    kept = triangles[~_is_sliver(vertices[triangles])]
    used, renumbered = np.unique(kept, return_inverse=True)
    return from_triangles(vertices[used], renumbered, boundary_tag=boundary_tag)


def _is_sliver(corners: Float[np.ndarray, "cell 3 2"]) -> np.ndarray:
    """Whether the height of each triangle over its longest edge is negligible."""
    sides = einx.roll("cell [corner] dim", corners, shift=-1) - corners
    longest_square = einx.max("cell [corner]", einx.sum("cell corner [dim]", sides**2))
    # height / longest = 2 A / longest²
    return np.abs(double_area(corners)) <= _SLIVER * longest_square


def smooth(mesh: TriMesh, *, n_iterations: int = 5, relaxation: float = 0.5) -> TriMesh:
    """The mesh with every interior vertex moved towards the middle of its neighbours.

        s_v ← s_v + ω (mean_{v'∼v} s_{v'} − s_v),   v ∈ Ω_v°

    It evens out the cells where two spacings meet. The boundary does not move,
    and neither does a vertex whose move would turn a cell over.

    Args:
        mesh: A mesh on the plane, which is not changed.
        n_iterations: The number of sweeps.
        relaxation: ω in (0, 1], the part of the way that a vertex moves.

    Returns:
        The mesh with new coordinates and the same topology. It need not be
        Delaunay any more: check with [`quality`][meshax.quality].

    Raises:
        MeshError: If the mesh is not on a plane, or an argument is out of range.

    Examples:
        A vertex off the centre of a square moves to it:

        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build
        >>> points = [[0, 0], [1, 0], [1, 1], [0, 1], [0.7, 0.6]]
        >>> mesh = build.smooth(build.triangulate(points), relaxation=1.0)
        >>> bool(np.allclose(mesh.vertices[4], 0.5))
        True
    """
    vertices = np.asarray(mesh.vertices)
    if vertices.shape[1] != 2:
        msg = "smooth needs a mesh on the plane"
        raise MeshError(msg)
    if n_iterations < 0 or not 0.0 < relaxation <= 1.0:
        msg = (
            "'n_iterations' must be ≥ 0 and 'relaxation' in (0, 1], got "
            f"{n_iterations} and {relaxation}"
        )
        raise MeshError(msg)
    topology = mesh.topology
    present = np.abs(topology.vertex_edge_sign)
    degree = einx.sum("vertex [degree]", present)
    for _ in range(n_iterations):
        # mean_{v'∼v} s_{v'}
        neighbours = vertices[topology.vertex_neighbours]
        total = einx.dot(
            "vertex [degree] dim, vertex [degree] -> vertex dim", neighbours, present
        )
        middle = einx.divide("vertex dim, vertex", total, degree)
        moved = vertices + relaxation * (middle - vertices)
        moved[~mesh.interior] = vertices[~mesh.interior]
        vertices = _without_folds(mesh, vertices, moved)
    return dataclasses.replace(mesh, vertices=vertices)


def _without_folds(
    mesh: TriMesh,
    vertices: Float[np.ndarray, "vertex 2"],
    moved: Float[np.ndarray, "vertex 2"],
) -> Float[np.ndarray, "vertex 2"]:
    """The moved vertices, with the corners of a cell that folded put back."""
    # a cell that was flat before cannot be put right
    was_open = double_area(vertices[mesh.cell_vertices]) > 0.0
    while True:
        folded = was_open & (double_area(moved[mesh.cell_vertices]) <= 0.0)
        if not folded.any():
            return moved
        back = np.unique(mesh.cell_vertices[folded])
        moved[back] = vertices[back]
