"""`TriMesh`, a triangle mesh as data, and the ways to make one from arrays."""

from __future__ import annotations

import dataclasses
from typing import Any

import einx
import numpy as np
from geophysix.earth import SPHERE, Ellipsoid
from jaxtyping import Bool, Float, Int
from pipekit_array.arrays import register_record

from meshax._src._arrays import Array
from meshax._src.topology import Topology, build_topology, check_tables
from meshax.exceptions import MeshError, MissingExtraError


__all__ = [
    "TriMesh",
    "cell_centroids",
    "double_area",
    "flat_cell_area",
    "from_triangles",
    "icosphere",
]


@dataclasses.dataclass(frozen=True)
class TriMesh:
    """A triangle mesh as data: where the vertices are and what touches what.

    The integer tables are the incidence matrices in gather form,

        [B_ev]_{e,v} = ±1    ⇔  edge_vertices[e] = (tail, head)
        σ_ce = [B_ce]_{c,e}  ⇔  cell_edges[c, k] = e, cell_edge_sign[c, k] = σ_ce

    so B_ce B_ev = 0 holds by construction. Land is not stored: a boundary is
    where ``edge_cells`` holds −1, and ``edge_tag`` says which boundary.

    Once JAX is imported a mesh is a pytree: the coordinates are its one leaf,
    and the tables and tags are static. Build one with
    [`from_triangles`][meshax.from_triangles], not from this constructor.

    Attributes:
        vertices: The vertex coordinates S, in one frame with no CRS.
        topology: The tables, tags and tag names, also read as properties.

    Examples:
        A square cut in two:

        >>> import numpy as np
        >>> import meshax as mx
        >>> square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        >>> mesh = mx.from_triangles(square, np.array([[0, 1, 2], [0, 2, 3]]))
        >>> mesh.n_vertices, mesh.n_edges, mesh.n_cells
        (4, 5, 2)
        >>> mesh.edge_vertices.tolist()
        [[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]]
        >>> mesh.edge_cells.tolist()
        [[0, -1], [1, 0], [-1, 1], [0, -1], [1, -1]]
    """

    vertices: Float[Array, "vertex dim"]
    topology: Topology

    @property
    def n_vertices(self) -> int:
        """N_v, the number of vertices."""
        return self.topology.n_vertices

    @property
    def n_edges(self) -> int:
        """N_e, the number of edges."""
        return self.topology.n_edges

    @property
    def n_cells(self) -> int:
        """N_c, the number of cells."""
        return self.topology.n_cells

    @property
    def cell_vertices(self) -> Int[np.ndarray, "cell 3"]:
        """The three vertices of each cell, counter-clockwise."""
        return self.topology.cell_vertices

    @property
    def edge_vertices(self) -> Int[np.ndarray, "edge 2"]:
        """The tail and head of each edge, with tail < head."""
        return self.topology.edge_vertices

    @property
    def edge_cells(self) -> Int[np.ndarray, "edge 2"]:
        """The cells c⁻ (σ = +1) and c⁺ (σ = −1) of each edge; −1 where none."""
        return self.topology.edge_cells

    @property
    def cell_edges(self) -> Int[np.ndarray, "cell 3"]:
        """The three edges of each cell, in walking order."""
        return self.topology.cell_edges

    @property
    def cell_edge_sign(self) -> Int[np.ndarray, "cell 3"]:
        """σ_ce, +1 where the cell walks the edge from tail to head."""
        return self.topology.cell_edge_sign

    @property
    def edge_tag(self) -> Int[np.ndarray, " edge"]:
        """The tag of each edge: 0 inside, k ≥ 1 for ``tag_names[k - 1]``."""
        return self.topology.edge_tag

    @property
    def tag_names(self) -> tuple[str, ...]:
        """The name of each boundary tag."""
        return self.topology.tag_names

    @property
    def boundary_edges(self) -> Bool[np.ndarray, " edge"]:
        """∂Ω_e, the edges with exactly one cell."""
        return self.topology.boundary_edges

    @property
    def interior(self) -> Bool[np.ndarray, " vertex"]:
        """Ω_v° = Ω_v ∖ {v ∈ e : e ∈ ∂Ω_e}, the vertices on no boundary edge."""
        return self.topology.interior

    @property
    def euler_characteristic(self) -> int:
        """χ = N_v − N_e + N_c.

        It is 1 − N_island for a connected region of the plane with N_island
        holes, and 2 for a whole sphere.
        """
        return self.n_vertices - self.n_edges + self.n_cells

    def tagged(self, tag: str) -> Bool[np.ndarray, " edge"]:
        """The boundary edges of one tag.

        Args:
            tag: The name of the tag.

        Returns:
            True at an edge with that tag.

        Raises:
            MeshError: If the mesh has no such tag.
        """
        if tag not in self.tag_names:
            msg = f"the mesh has no tag {tag!r}; its tags are {list(self.tag_names)}"
            raise MeshError(msg)
        return self.edge_tag == self.tag_names.index(tag) + 1


register_record(TriMesh, meta_fields=("topology",))


def double_area(corners: Float[np.ndarray, "cell 3 2"]) -> Float[np.ndarray, " cell"]:
    """2 A = (s_1 − s_0) × (s_2 − s_0), negative for a clockwise cell."""
    first, second, third = np.unstack(corners, axis=1)
    x_1, y_1 = np.unstack(second - first, axis=1)
    x_2, y_2 = np.unstack(third - first, axis=1)
    return x_1 * y_2 - x_2 * y_1


def flat_cell_area(mesh: TriMesh) -> Float[np.ndarray, " cell"]:
    """The area of the flat triangle through the corners of each cell."""
    corners = np.asarray(mesh.vertices)[mesh.cell_vertices]
    if corners.shape[2] == 2:
        return 0.5 * np.abs(double_area(corners))
    first, second, third = np.unstack(corners, axis=1)
    # A = ½ |(s_1 − s_0) × (s_2 − s_0)|
    cross = np.linalg.cross(second - first, third - first)
    return 0.5 * np.sqrt(einx.sum("cell [dim]", cross**2))


def from_triangles(
    vertices: Any, triangles: Any, *, boundary_tag: str = "boundary"
) -> TriMesh:
    """A mesh from its vertices and triangles, with every table derived.

    On the plane a clockwise triangle is turned round. On a surface in three
    dimensions the triangles must already be oriented alike, counter-clockwise
    seen from outside, because "outside" is not in the data.

    Args:
        vertices: The vertex coordinates, (N_v, 2) or (N_v, 3).
        triangles: Three vertex indices per cell, (N_c, 3).
        boundary_tag: The tag given to every edge with one cell.

    Returns:
        The mesh. Its coordinates are float64 on the host.

    Raises:
        MeshError: If a shape or an index is wrong, a coordinate is not finite,
            a vertex belongs to no cell, or the cells overlap.

    Examples:
        A clockwise triangle is turned round:

        >>> import numpy as np
        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        >>> mesh = mx.from_triangles(corners, np.array([[0, 2, 1]]))
        >>> mesh.cell_vertices.tolist()
        [[0, 1, 2]]

        Every edge of a lone triangle is on the boundary:

        >>> mesh.boundary_edges.tolist(), mesh.tag_names
        ([True, True, True], ('boundary',))
    """
    points = np.array(vertices, dtype=np.float64)
    cells = np.array(triangles)
    if not np.isfinite(points).all():
        msg = "'vertices' must be finite"
        raise MeshError(msg)
    check_tables(points, cells)
    if points.shape[1] == 2:
        clockwise = double_area(points[cells]) < 0.0
        cells[clockwise] = cells[clockwise][:, [0, 2, 1]]
    topology = build_topology(points.shape[0], cells, boundary_tag=boundary_tag)
    return TriMesh(vertices=points, topology=topology)


def icosphere(level: int, *, earth: Ellipsoid = SPHERE) -> TriMesh:
    """The subdivided icosahedron on a sphere, from `functax.geometry.icosphere`.

    Level ℓ has 10 · 4^ℓ + 2 vertices, 30 · 4^ℓ edges and 20 · 4^ℓ cells, and no
    boundary. It needs the ``jax`` extra, which brings functax.

    Args:
        level: ℓ ≥ 0, the number of subdivisions.
        earth: The sphere; `geophysix.earth.sphere(R)` makes one of radius R.

    Returns:
        The mesh, its vertices in metres from the centre of the sphere.

    Raises:
        MissingExtraError: If functax or JAX is not installed.

    Examples:
        >>> import meshax as mx
        >>> mesh = mx.icosphere(2)
        >>> mesh.n_vertices, mesh.n_edges, mesh.n_cells
        (162, 480, 320)
        >>> mesh.euler_characteristic, bool(mesh.interior.all())
        (2, True)
    """
    try:
        from functax.geometry import icosphere as unit_icosphere
    except ImportError as err:
        msg = "icosphere needs functax: install 'meshax[jax]'"
        raise MissingExtraError(msg) from err
    unit_vertices, triangles = unit_icosphere(level)
    points = np.asarray(unit_vertices, dtype=np.float64)
    # functax returns float32 unless JAX is in x64 mode: put them back on the sphere
    norm = np.sqrt(einx.sum("vertex [dim]", points**2))
    vertices = einx.divide("vertex dim, vertex", points, norm) * earth.mean_radius
    return from_triangles(vertices, np.asarray(triangles))


def cell_centroids(mesh: TriMesh) -> Float[Array, "cell dim"]:
    """The mean of the three corners of each cell, s_c = (1/3) ∑_{v∈c} s_v.

    It is where a land mask is read to choose cells
    ([`select_cells`][meshax.select_cells]). On a sphere it lies slightly below
    the surface.

    Args:
        mesh: The mesh.

    Returns:
        The centroid of each cell, in the unit of the coordinates.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]])
        >>> mesh = mx.from_triangles(corners, np.array([[0, 1, 2]]))
        >>> mx.cell_centroids(mesh).tolist()
        [[1.0, 1.0]]
    """
    # s_c = (1/3) ∑_{v∈c} s_v
    corners = mesh.vertices[mesh.cell_vertices]
    return einx.mean("cell [corner] dim", corners)
