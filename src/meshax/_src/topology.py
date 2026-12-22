"""What touches what in a triangle mesh: the incidence tables and the tags.

Everything here is host-side integer work in NumPy. A `Topology` never changes
under ``jit`` or ``grad``: it is hashable, so JAX keeps it as static metadata
and retraces only when the connectivity does.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
from typing import Any

import einx
import numpy as np
from jaxtyping import Bool, Int

from meshax.exceptions import MeshError


__all__ = ["Topology", "build_topology", "check_tables", "connected_components"]


_TABLES = (
    "cell_vertices",
    "edge_vertices",
    "edge_cells",
    "cell_edges",
    "cell_edge_sign",
    "edge_tag",
)


@dataclasses.dataclass(frozen=True, eq=False)
class Topology:
    """The incidence matrices of a triangle mesh, as integer tables.

        [B_ev]_{e,v} = ±1    ⇔  edge_vertices[e] = (tail, head)
        σ_ce = [B_ce]_{c,e}  ⇔  cell_edges[c, k] = e, cell_edge_sign[c, k] = σ_ce

    Two topologies are equal when their tables and tag names are; the hash is
    a digest of the same content, computed once.

    Attributes:
        n_vertices: N_v.
        cell_vertices: The three vertices of each cell, counter-clockwise.
        edge_vertices: The tail and head of each edge, with tail < head.
        edge_cells: The cells c⁻ (σ = +1) and c⁺ (σ = −1) of each edge; −1
            where a boundary edge has no cell on that side.
        cell_edges: The three edges of each cell, in walking order.
        cell_edge_sign: σ_ce for those edges.
        edge_tag: The tag of each edge: 0 on an interior edge, and
            k ≥ 1 on a boundary edge named ``tag_names[k - 1]``.
        tag_names: The name of each tag.
    """

    n_vertices: int
    cell_vertices: Int[np.ndarray, "cell 3"]
    edge_vertices: Int[np.ndarray, "edge 2"]
    edge_cells: Int[np.ndarray, "edge 2"]
    cell_edges: Int[np.ndarray, "cell 3"]
    cell_edge_sign: Int[np.ndarray, "cell 3"]
    edge_tag: Int[np.ndarray, " edge"]
    tag_names: tuple[str, ...]

    def __post_init__(self) -> None:
        # the hash is cached, so the content must not change under it
        for name in _TABLES:
            getattr(self, name).flags.writeable = False

    @functools.cached_property
    def _digest(self) -> bytes:
        digest = hashlib.blake2b(repr((self.n_vertices, self.tag_names)).encode())
        for name in _TABLES:
            table = getattr(self, name)
            digest.update(repr((table.shape, table.dtype.str)).encode())
            digest.update(np.ascontiguousarray(table).data)
        return digest.digest()

    def __hash__(self) -> int:
        return hash(self._digest)

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if not isinstance(other, Topology):
            return NotImplemented
        return self._digest == other._digest

    @property
    def n_edges(self) -> int:
        """N_e."""
        return self.edge_vertices.shape[0]

    @property
    def n_cells(self) -> int:
        """N_c."""
        return self.cell_vertices.shape[0]

    @functools.cached_property
    def boundary_edges(self) -> Bool[np.ndarray, " edge"]:
        """True at an edge with a cell on one side only."""
        missing = self.edge_cells < 0
        return einx.any("edge [side]", missing)

    @property
    def outward_sign(self) -> Int[np.ndarray, " edge"]:
        """+1 where the normal of a boundary edge points outward, else −1.

        The normal goes from c⁻ to c⁺, so it points outward if c⁻ is the one cell.
        """
        return np.where(self.edge_cells[:, 0] >= 0, 1, -1)

    def tagged(self, tag: str) -> Bool[np.ndarray, " edge"]:
        """The boundary edges of a tag in ``tag_names``."""
        return self.edge_tag == self.tag_names.index(tag) + 1

    @functools.cached_property
    def interior(self) -> Bool[np.ndarray, " vertex"]:
        """True at a vertex that touches no boundary edge."""
        interior = np.ones(self.n_vertices, dtype=bool)
        interior[self.edge_vertices[self.boundary_edges]] = False
        return interior

    @functools.cached_property
    def side_cells(self) -> Int[np.ndarray, "edge 2"]:
        """`edge_cells`, with the one cell of a boundary edge on both sides.

        A difference across a boundary edge is then zero: no gradient there.
        """
        across = einx.flip("edge [side]", self.edge_cells)
        return np.where(self.edge_cells < 0, across, self.edge_cells)

    @functools.cached_property
    def _vertex_table(
        self,
    ) -> tuple[Int[np.ndarray, "vertex degree"], Int[np.ndarray, "vertex degree"]]:
        """The edges of each vertex and their signs, padded with sign 0."""
        # one entry per edge end, the tails first
        ends = einx.id("edge end -> (end edge)", self.edge_vertices)
        edges = np.tile(np.arange(self.n_edges), 2)
        # −[B_ev]_{e,v}: an edge leaves its tail (+1) and arrives at its head (−1)
        signs = np.repeat([1, -1], self.n_edges)
        return _gather_table(ends, edges, signs, self.n_vertices)

    @property
    def vertex_edges(self) -> Int[np.ndarray, "vertex degree"]:
        """The edges of each vertex, padded with edge 0 where the sign is 0."""
        return self._vertex_table[0]

    @property
    def vertex_edge_sign(self) -> Int[np.ndarray, "vertex degree"]:
        """+1 where the vertex is the tail, −1 where it is the head, 0 in a pad."""
        return self._vertex_table[1]

    @functools.cached_property
    def vertex_cells(
        self,
    ) -> tuple[Int[np.ndarray, "vertex degree"], Int[np.ndarray, "vertex degree"]]:
        """The cells of each vertex, and 1 where the entry is one and 0 in a pad."""
        ends = einx.id("cell corner -> (cell corner)", self.cell_vertices)
        cells = np.repeat(np.arange(self.n_cells), 3)
        return _gather_table(ends, cells, np.ones_like(cells), self.n_vertices)

    @functools.cached_property
    def vertex_neighbours(self) -> Int[np.ndarray, "vertex degree"]:
        """The vertex across each edge of `vertex_edges`; itself in a pad."""
        tail, head = np.unstack(self.edge_vertices, axis=1)
        across = np.where(
            self.vertex_edge_sign > 0,
            head[self.vertex_edges],
            tail[self.vertex_edges],
        )
        itself = einx.id(
            "vertex -> vertex degree",
            np.arange(self.n_vertices),
            degree=across.shape[1],
        )
        return np.where(self.vertex_edge_sign == 0, itself, across)

    @functools.cached_property
    def cell_neighbours(self) -> Int[np.ndarray, "cell 3"]:
        """The cell across each edge of `cell_edges`; itself where there is none."""
        minus, plus = np.unstack(self.side_cells, axis=1)
        return np.where(
            self.cell_edge_sign > 0, plus[self.cell_edges], minus[self.cell_edges]
        )


def _gather_table(
    owners: Int[np.ndarray, " entry"],
    values: Int[np.ndarray, " entry"],
    signs: Int[np.ndarray, " entry"],
    n_owners: int,
) -> tuple[Int[np.ndarray, "owner degree"], Int[np.ndarray, "owner degree"]]:
    """The entries of each owner as one row, padded with value 0 and sign 0."""
    order = np.argsort(owners, kind="stable")
    degree = np.bincount(owners, minlength=n_owners)
    start = np.cumsum(degree) - degree
    slot = np.arange(owners.size) - np.repeat(start, degree)
    table = np.zeros((n_owners, int(degree.max())), dtype=np.int64)
    table_sign = np.zeros_like(table)
    table[owners[order], slot] = values[order]
    table_sign[owners[order], slot] = signs[order]
    return table, table_sign


def check_tables(vertices: np.ndarray, triangles: np.ndarray) -> None:
    """Raise unless the two arrays can describe a triangle mesh.

    Raises:
        MeshError: If a shape, a dtype or an index is wrong, or a cell names a
            vertex twice.
    """
    if vertices.ndim != 2 or vertices.shape[1] not in (2, 3):
        msg = f"'vertices' must have shape (N_v, 2) or (N_v, 3), got {vertices.shape}"
        raise MeshError(msg)
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.shape[0] == 0:
        msg = (
            f"'triangles' must have shape (N_c, 3) with N_c ≥ 1, got {triangles.shape}"
        )
        raise MeshError(msg)
    if not np.issubdtype(triangles.dtype, np.integer):
        msg = f"'triangles' must hold integer indices, got {triangles.dtype}"
        raise MeshError(msg)
    low, high = int(triangles.min()), int(triangles.max())
    if low < 0 or high >= vertices.shape[0]:
        msg = (
            f"'triangles' indices must lie in [0, {vertices.shape[0] - 1}], "
            f"got [{low}, {high}]"
        )
        raise MeshError(msg)
    first, second, third = np.unstack(triangles, axis=1)
    repeated = (first == second) | (second == third) | (third == first)
    if repeated.any():
        msg = f"cell {int(np.argmax(repeated))} names a vertex twice"
        raise MeshError(msg)
    unused = vertices.shape[0] - np.unique(triangles).size
    if unused:
        msg = f"{unused} vertices belong to no cell; remove them first"
        raise MeshError(msg)


def build_topology(
    n_vertices: int, triangles: Int[np.ndarray, "cell 3"], *, boundary_tag: str
) -> Topology:
    """The edges of a triangle mesh, and the tables between them and the cells.

    Algorithm:
        1. List the three directed edges each cell walks.
        2. Sort each into (tail, head) with tail < head, and number the
           distinct ones in that order; σ_ce says if the walk agreed.
        3. Record the cell on each side of every edge from σ_ce.
        4. Give every edge with one cell the boundary tag.

    Args:
        n_vertices: N_v.
        triangles: The three vertices of each cell, checked by `check_tables`.
        boundary_tag: The name of the boundary edges' tag.

    Returns:
        The topology.

    Raises:
        MeshError: If an edge has more than two cells, or two cells that walk it
            the same way.
    """
    cell_vertices = np.array(triangles, dtype=np.int64)
    n_cells = cell_vertices.shape[0]

    # --- directed edges ---
    # cell c walks from corner k to corner k + 1
    start = cell_vertices
    stop = einx.roll("cell [corner]", cell_vertices, shift=-1)
    tail = einx.id("cell corner -> (cell corner)", np.minimum(start, stop))
    head = einx.id("cell corner -> (cell corner)", np.maximum(start, stop))
    forward = einx.id("cell corner -> (cell corner)", start < stop)

    # --- distinct edges ---
    # (tail, head) as one integer sorts the edges lexicographically
    key = tail * n_vertices + head
    distinct, edge_of = np.unique(key, return_inverse=True)
    edge_vertices = np.stack(np.divmod(distinct, n_vertices), axis=1)
    # σ_ce = +1 where the cell walks the edge from tail to head
    sign = np.where(forward, 1, -1)

    # --- the cell on each side ---
    side = np.where(forward, 0, 1)
    count = np.zeros((distinct.size, 2), dtype=np.int64)
    np.add.at(count, (edge_of, side), 1)
    crowded = einx.any("edge [side]", count > 1)
    if crowded.any():
        worst = edge_vertices[int(np.argmax(crowded))].tolist()
        msg = (
            f"{int(crowded.sum())} edge(s) have two cells on one side, e.g. the edge "
            f"between vertices {worst}: the cells overlap or are not oriented alike"
        )
        raise MeshError(msg)
    edge_cells = np.full((distinct.size, 2), -1, dtype=np.int64)
    edge_cells[edge_of, side] = np.repeat(np.arange(n_cells), 3)

    boundary = einx.any("edge [side]", edge_cells < 0)
    return Topology(
        n_vertices=n_vertices,
        cell_vertices=cell_vertices,
        edge_vertices=edge_vertices,
        edge_cells=edge_cells,
        cell_edges=einx.id("(cell corner) -> cell corner", edge_of, corner=3),
        cell_edge_sign=einx.id("(cell corner) -> cell corner", sign, corner=3),
        edge_tag=boundary.astype(np.int64),
        tag_names=(boundary_tag,) if boundary.any() else (),
    )


def connected_components(
    n_nodes: int, pairs: Int[np.ndarray, "pair 2"]
) -> Int[np.ndarray, " node"]:
    """The smallest node of the connected component of every node.

    Algorithm:
        1. Give every node its own index as a label.
        2. Lower the label of each pair's two roots to the smaller of the two.
        3. Follow the labels to their own label until none changes.
        4. Repeat from 2 until every pair agrees.

    Args:
        n_nodes: The number of nodes.
        pairs: The joined pairs of nodes.

    Returns:
        The label of each node, equal within a component.
    """
    label = np.arange(n_nodes)
    first, second = np.unstack(pairs, axis=1)
    while True:
        low = np.minimum(label[first], label[second])
        high = np.maximum(label[first], label[second])
        if np.array_equal(low, high):
            return label
        np.minimum.at(label, high, low)
        while not np.array_equal(label, label[label]):
            label = label[label]
