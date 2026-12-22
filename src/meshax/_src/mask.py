"""Cutting a mesh to the sea: choosing cells, cleaning up, and naming the coast."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import einx
import numpy as np
from jaxtyping import Bool, Float, Int

from meshax._src.mesh import TriMesh, flat_cell_area
from meshax._src.topology import Topology, build_topology, connected_components
from meshax.exceptions import MeshError


__all__ = ["boundary_loops", "clean", "select_cells", "tag_edges"]


def _as_mask(values: Any, size: int, *, name: str, dim: str) -> Bool[np.ndarray, " n"]:
    """A boolean per element.

    Raises:
        MeshError: If it is not boolean, or has another length.
    """
    mask = np.asarray(values)
    if mask.shape != (size,) or mask.dtype != np.bool_:
        msg = (
            f"'{name}' must be {size} booleans, one per {dim}, "
            f"got shape {mask.shape} of {mask.dtype}"
        )
        raise MeshError(msg)
    return mask


def _with_tags(topology: Topology, tag: np.ndarray, names: tuple[str, ...]) -> Topology:
    """The topology with new tags, numbered 1, 2, … without the unused names."""
    used, compact = np.unique(tag, return_inverse=True)
    if used[0] != 0:
        # every edge is on the boundary
        used = np.concatenate([[0], used])
        compact = compact + 1
    kept = tuple(names[k - 1] for k in used[1:])
    return dataclasses.replace(topology, edge_tag=compact, tag_names=kept)


def select_cells(mesh: TriMesh, keep: Any, *, boundary_tag: str = "coast") -> TriMesh:
    """The part of a mesh made of some of its cells, such as those in the sea.

        Ω_c = {c : keep_c}

    The vertices and edges of no kept cell go too, so land is not stored. Every
    boundary edge of the result gets the one tag; name the open ones afterwards
    with [`tag_edges`][meshax.tag_edges].

    Args:
        mesh: The mesh, which is not changed.
        keep: One boolean per cell, for example a land mask read at
            [`cell_centroids`][meshax.cell_centroids].
        boundary_tag: The tag given to every boundary edge.

    Returns:
        The smaller mesh, its cells and vertices in their old order.

    Raises:
        MeshError: If ``keep`` is not one boolean per cell, or keeps none.

    Examples:
        Keep one half of a square:

        >>> import numpy as np
        >>> import meshax as mx
        >>> square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        >>> mesh = mx.from_triangles(square, np.array([[0, 1, 2], [0, 2, 3]]))
        >>> half = mx.select_cells(mesh, np.array([True, False]))
        >>> half.n_vertices, half.n_edges, half.n_cells, half.tag_names
        (3, 3, 1, ('coast',))
    """
    kept = _as_mask(keep, mesh.n_cells, name="keep", dim="cell")
    if not kept.any():
        msg = "'keep' keeps no cell"
        raise MeshError(msg)
    used, renumbered = np.unique(mesh.cell_vertices[kept], return_inverse=True)
    topology = build_topology(used.size, renumbered, boundary_tag=boundary_tag)
    return TriMesh(vertices=np.asarray(mesh.vertices)[used], topology=topology)


def _in_largest_basin(
    mesh: TriMesh, area: Float[np.ndarray, " cell"]
) -> Bool[np.ndarray, " cell"]:
    """The cells of the largest part of the mesh connected through edges."""
    inside = ~mesh.boundary_edges
    basin = connected_components(mesh.n_cells, mesh.edge_cells[inside])
    basin_area = np.bincount(basin, weights=area, minlength=mesh.n_cells)
    return basin == np.argmax(basin_area)


def _in_largest_fan(
    mesh: TriMesh, area: Float[np.ndarray, " cell"]
) -> Bool[np.ndarray, " cell"]:
    """The cells that are in the largest fan of each of their vertices.

    The cells around a vertex form one fan, unless two parts of the sea touch
    there and nowhere else: then there is a fan on each side.
    """
    # a node per (cell, corner); two are joined across an interior edge
    corner_vertex = einx.id("cell corner -> (cell corner)", mesh.cell_vertices)
    inside = ~mesh.boundary_edges
    if not inside.any():
        # one cell: `_in_largest_basin` has removed the others
        return np.ones(mesh.n_cells, dtype=bool)
    pairs = []
    for end in np.unstack(mesh.edge_vertices[inside], axis=1):
        corners = []
        for cell in np.unstack(mesh.edge_cells[inside], axis=1):
            is_end = mesh.cell_vertices[cell] == einx.id("edge -> edge 1", end)
            corners.append(3 * cell + np.argmax(is_end, axis=1))
        pairs.append(np.stack(corners, axis=1))
    fan = connected_components(corner_vertex.size, np.concatenate(pairs))
    fan_area = np.bincount(fan, weights=np.repeat(area, 3), minlength=fan.size)
    # the largest fan of each vertex: the last one written, in order of area
    order = np.argsort(fan_area[fan], kind="stable")
    largest = np.zeros(mesh.n_vertices, dtype=np.int64)
    largest[corner_vertex[order]] = fan[order]
    in_largest = fan == largest[corner_vertex]
    return einx.all("(cell [corner]) -> cell", in_largest, corner=3)


def clean(mesh: TriMesh, *, boundary_tag: str | None = None) -> TriMesh:
    """The largest basin of a mesh, without vertices that pinch it.

    A lake cut off from the sea leaves an elliptic problem of its own, and at a
    pinch vertex (two parts of the sea that touch at one point) a boundary loop
    crosses itself. A model wants neither.

    Algorithm:
        1. Keep the largest part of the mesh connected through edges, by area.
        2. At each pinch vertex keep the largest fan of cells, by area.
        3. Repeat until nothing is removed.

    Args:
        mesh: The mesh, which is not changed.
        boundary_tag: The tag of the edges that become a boundary; the first tag
            of the mesh if not given. An edge that was one keeps its tag.

    Returns:
        The cleaned mesh.

    Examples:
        Two triangles that touch at one vertex; the larger one stays:

        >>> import numpy as np
        >>> import meshax as mx
        >>> bow_tie = np.array([[0, 0], [2, 0], [2, 2], [-1, 0], [-1, -1]])
        >>> mesh = mx.from_triangles(bow_tie, np.array([[0, 1, 2], [0, 3, 4]]))
        >>> mx.clean(mesh).vertices.tolist()
        [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]]
    """
    if not mesh.tag_names:
        return mesh
    new_tag = mesh.tag_names[0] if boundary_tag is None else boundary_tag
    names = tuple(dict.fromkeys((*mesh.tag_names, new_tag)))
    while True:
        area = flat_cell_area(mesh)
        kept = _in_largest_basin(mesh, area)
        if kept.all():
            kept = _in_largest_fan(mesh, area)
        if kept.all():
            return mesh
        smaller = select_cells(mesh, kept, boundary_tag=new_tag)
        # an old edge keeps its tag: match the edges by their old vertices
        old_vertex = np.unique(mesh.cell_vertices[kept])
        old_key = mesh.edge_vertices @ np.array([mesh.n_vertices, 1])
        key = old_vertex[smaller.edge_vertices] @ np.array([mesh.n_vertices, 1])
        tag = mesh.edge_tag[np.searchsorted(old_key, key)]
        old_names = np.array([names.index(name) + 1 for name in mesh.tag_names])
        tag = np.where(tag > 0, old_names[tag - 1], names.index(new_tag) + 1)
        tag = np.where(smaller.boundary_edges, tag, 0)
        topology = _with_tags(smaller.topology, tag, names)
        mesh = dataclasses.replace(smaller, topology=topology)


def tag_edges(
    mesh: TriMesh,
    where: Any | Callable[[Float[np.ndarray, "edge dim"]], Any],
    *,
    tag: str,
) -> TriMesh:
    """The mesh with some of its boundary edges given another tag.

    A boundary condition is attached to a tag, so this is how the open sea is
    told apart from the coast.

    Args:
        mesh: The mesh, which is not changed.
        where: One boolean per edge, or a function that returns them from the
            edge midpoints, (N_e, D_s). An interior edge is never tagged.
        tag: The tag, new or in use.

    Returns:
        The mesh with the new tags. A name that no edge has any more is dropped.

    Raises:
        MeshError: If ``where`` is not one boolean per edge, or selects no
            boundary edge.

    Examples:
        The western side of a square is open:

        >>> import numpy as np
        >>> import meshax as mx
        >>> square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        >>> triangles = np.array([[0, 1, 2], [0, 2, 3]])
        >>> mesh = mx.from_triangles(square, triangles, boundary_tag="coast")
        >>> mesh = mx.tag_edges(mesh, lambda s: s[:, 0] == 0.0, tag="open")
        >>> mesh.tag_names, mesh.tagged("open").tolist()
        (('coast', 'open'), [False, False, True, False, False])
    """
    if callable(where):
        ends = np.asarray(mesh.vertices)[mesh.edge_vertices]
        where = where(einx.mean("edge [end] dim", ends))
    selected = _as_mask(where, mesh.n_edges, name="where", dim="edge")
    selected = selected & mesh.boundary_edges
    if not selected.any():
        msg = f"'where' selects no boundary edge for the tag {tag!r}"
        raise MeshError(msg)
    names = tuple(dict.fromkeys((*mesh.tag_names, tag)))
    edge_tag = np.where(selected, names.index(tag) + 1, mesh.edge_tag)
    topology = _with_tags(mesh.topology, edge_tag, names)
    return dataclasses.replace(mesh, topology=topology)


def boundary_loops(mesh: TriMesh) -> tuple[Int[np.ndarray, " loop"], ...]:
    """The closed walks round the boundary, one per coastline.

    Each loop is walked with the mesh on its left, so on the plane the outer one
    is counter-clockwise and an island is clockwise.

    Args:
        mesh: The mesh.

    Returns:
        The vertices of each loop, each starting at its lowest index and the
        loops in the order of those.

    Raises:
        MeshError: If a loop crosses itself at a pinch vertex;
            [`clean`][meshax.clean] removes those.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        >>> mesh = mx.from_triangles(square, np.array([[0, 1, 2], [0, 2, 3]]))
        >>> [loop.tolist() for loop in mx.boundary_loops(mesh)]
        [[0, 1, 2, 3]]
    """
    boundary = mesh.boundary_edges
    tail, head = np.unstack(mesh.edge_vertices[boundary], axis=1)
    # the one cell of the edge walks it from tail to head if it is c⁻
    with_cell = mesh.topology.outward_sign[boundary] > 0
    start = np.where(with_cell, tail, head)
    stop = np.where(with_cell, head, tail)
    if np.unique(start).size != start.size:
        crossing = int(np.argmax(np.bincount(start)))
        msg = f"boundary loops cross at vertex {crossing}; call clean(mesh) first"
        raise MeshError(msg)
    following = dict(zip(start.tolist(), stop.tolist(), strict=True))
    loops = []
    for first in sorted(following):
        if first not in following:
            # walked already, as a part of an earlier loop
            continue
        loop = [first]
        while (vertex := following.pop(loop[-1])) != first:
            loop.append(vertex)
        loops.append(np.array(loop))
    return tuple(loops)
