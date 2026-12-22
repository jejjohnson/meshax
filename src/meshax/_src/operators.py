"""Divergence, gradient, curl and Laplacian at vertices and cells, and the fluxes.

A scalar lives at the vertices, whose control volumes are the dual cells, or at
the cells. Either way a control volume has faces, one per edge of the mesh, and
the same sums serve both: `ControlVolumes` says which faces and with what sign.
"""

from __future__ import annotations

import dataclasses

import einx
import numpy as np
from jaxtyping import Float, Int
from pipekit_array.arrays import namespace_of

from meshax._src._arrays import (
    Array,
    Placement,
    check_length,
    check_placement,
    metric_like,
)
from meshax._src.geometry import MeshGeometry
from meshax.exceptions import GeometryError


__all__ = [
    "ControlVolumes",
    "area_flux_from_streamfunction",
    "area_mean",
    "area_sum",
    "cell_gradient",
    "check_orthogonal",
    "control_volumes",
    "courant_number",
    "curl",
    "divergence",
    "dual_flux_from_streamfunction",
    "face_difference",
    "gradient",
    "green_gauss",
    "laplacian",
    "stiffness_apply",
]


@dataclasses.dataclass(frozen=True)
class ControlVolumes:
    """The control volumes of a placement and the faces between them.

    Face e lies on edge e. A flux through it is positive from the volume
    ``minus[e]`` to the volume ``plus[e]``.

    Attributes:
        faces: The faces of each volume, padded with face 0.
        sign: +1 where the flux leaves the volume, −1 where it enters, 0 in a pad.
        neighbours: The volume across each of those faces, itself where none is.
        minus: The volume that a positive flux leaves.
        plus: The volume that it enters; ``minus`` on the boundary of the mesh.
        area: The area of each volume.
        centre: The point that the value of each volume stands for.
        dim: What a volume is, for a message.
    """

    faces: Int[np.ndarray, "volume degree"]
    sign: Int[np.ndarray, "volume degree"]
    neighbours: Int[np.ndarray, "volume degree"]
    minus: Int[np.ndarray, " edge"]
    plus: Int[np.ndarray, " edge"]
    area: Float[Array, " volume"]
    centre: Float[Array, "volume dim"]
    dim: Placement

    def check(self, field: Array, *, name: str = "field") -> None:
        """Raise unless ``field`` has one value per volume on its last axis."""
        check_length(field, self.faces.shape[0], name=name, dim=self.dim)

    def outflow(
        self, transport: Float[Array, "*batch edge"]
    ) -> Float[Array, "*batch volume degree"]:
        """The transport out of each volume through each of its faces."""
        xp = namespace_of(transport)
        sign = xp.asarray(self.sign, dtype=transport.dtype)
        return transport[..., self.faces] * sign


def control_volumes(geometry: MeshGeometry, at: Placement) -> ControlVolumes:
    """The dual cells ("vertex") or the triangles ("cell") as control volumes.

    Raises:
        MeshError: If ``at`` names no placement.
    """
    check_placement(at)
    topology = geometry.mesh.topology
    if at == "vertex":
        # the dual face of an edge is between its tail and its head
        minus, plus = np.unstack(topology.edge_vertices, axis=1)
        return ControlVolumes(
            faces=topology.vertex_edges,
            sign=topology.vertex_edge_sign,
            neighbours=topology.vertex_neighbours,
            minus=minus,
            plus=plus,
            area=geometry.vertex_area,
            centre=geometry.mesh.vertices,
            dim="vertex",
        )
    minus, plus = np.unstack(topology.side_cells, axis=1)
    return ControlVolumes(
        faces=topology.cell_edges,
        sign=topology.cell_edge_sign,
        neighbours=topology.cell_neighbours,
        minus=minus,
        plus=plus,
        area=geometry.cell_area,
        centre=geometry.cell_centre,
        dim="cell",
    )


def check_orthogonal(geometry: MeshGeometry, *, name: str) -> None:
    """Raise unless a difference of two cell values is a normal gradient.

    Raises:
        GeometryError: If the dual rule of the geometry is not orthogonal.
    """
    if not geometry.dual.orthogonal:
        msg = (
            f"{name} at cells needs the circumcentres: build the geometry with "
            f"dual=VoronoiDual(), not {geometry.dual!r}"
        )
        raise GeometryError(msg)


def divergence(
    flux: Float[Array, "*batch edge"], geometry: MeshGeometry, *, at: Placement
) -> Float[Array, "*batch volume"]:
    """The net outflow from every control volume, per unit area.

        at="vertex":  (∇·F)_v = −(1/w_v) [B_evᵀ T]_v
        at="cell":    (∇·F)_c =  (1/w_c) ∑_{e∈c} σ_ce T_e

    Args:
        flux: T_e, the total through the face on each edge. At vertices it goes
            through the dual face, positive from the tail to the head; at cells
            through the edge, positive from c⁻ to c⁺.
        geometry: The geometry of the mesh.
        at: The control volumes.

    Returns:
        The divergence, in the flux's unit per square metre. Nothing goes
        through the boundary of the mesh at vertices; at cells the flux on a
        boundary edge does.

    Raises:
        MeshError: If ``flux`` has not one value per edge.

    Examples:
        What leaves one cell enters the next, so the total is zero:

        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 2.0))
        >>> geometry = mx.plane_geometry(mesh)
        >>> flux = np.random.default_rng(0).normal(size=mesh.n_edges)
        >>> outflow = mx.divergence(flux, geometry, at="vertex")
        >>> bool(abs(mx.area_sum(outflow, geometry, at="vertex")) < 1e-12)
        True
    """
    volumes = control_volumes(geometry, at)
    check_length(flux, geometry.mesh.n_edges, name="flux", dim="edge")
    # ∑_{e∈volume} ±T_e
    net_outflow = einx.sum("... volume [degree]", volumes.outflow(flux))
    return net_outflow / metric_like(volumes.area, flux)


def face_difference(
    field: Float[Array, "*batch volume"], volumes: ControlVolumes
) -> Float[Array, "*batch edge"]:
    """x_plus − x_minus across every face; zero at cells on the boundary."""
    return field[..., volumes.plus] - field[..., volumes.minus]


def gradient(
    field: Float[Array, "*batch volume"], geometry: MeshGeometry, *, at: Placement
) -> Float[Array, "*batch edge"]:
    """The derivative of a field across every face, between two control volumes.

        at="vertex":  (x_head − x_tail) / ℓ_e,    along the edge
        at="cell":    (x_{c⁺} − x_{c⁻}) / d_e,    along the normal n_e

    [`cell_gradient`][meshax.cell_gradient] gives the whole vector.

    Args:
        field: x, one value per control volume.
        geometry: The geometry of the mesh, with
            [`VoronoiDual`][meshax.VoronoiDual] for a field at cells.
        at: Where the field lives.

    Returns:
        The derivative at each edge. At cells it is zero on a boundary edge.

    Raises:
        GeometryError: At cells, if the geometry has not the Voronoi dual.
        MeshError: If ``field`` has not one value per control volume.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        >>> mesh = mx.from_triangles(corners, np.array([[0, 1, 2]]))
        >>> eastward = corners[:, 0]
        >>> slope = mx.gradient(eastward, mx.plane_geometry(mesh), at="vertex")
        >>> bool(np.allclose(slope, [1.0, 0.0, -np.sqrt(0.5)]))
        True
    """
    volumes = control_volumes(geometry, at)
    volumes.check(field)
    difference = face_difference(field, volumes)
    if at == "vertex":
        # (x_head − x_tail) / ℓ_e
        return difference / metric_like(geometry.edge_length, field)
    check_orthogonal(geometry, name="gradient")
    # (x_{c⁺} − x_{c⁻}) / d_e
    return difference / metric_like(geometry.dual_length, field)


def cell_gradient(
    field: Float[Array, "*batch vertex"], geometry: MeshGeometry
) -> Float[Array, "*batch cell dim"]:
    """The gradient vector in every cell of a field at the vertices.

        (∇x)_c = (1/w_c) ∑_{e∈c} σ_ce ℓ_e n_e (½ (x_tail + x_head) − x̄_c)

    with x̄_c the mean over the cell, which matters on a sphere only. On the plane
    it is exact for a linear field: it is the gradient of the linear
    interpolation in the cell.

    Args:
        field: x_v.
        geometry: The geometry of the mesh.

    Returns:
        The gradient, in the field's unit per metre.

    Raises:
        MeshError: If ``field`` has not one value per vertex.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        >>> geometry = mx.plane_geometry(
        ...     mx.from_triangles(corners, np.array([[0, 1, 2]]))
        ... )
        >>> slope = mx.cell_gradient(3.0 * corners[:, 0] - corners[:, 1], geometry)
        >>> bool(np.allclose(slope, [[3.0, -1.0]]))
        True
    """
    mesh = geometry.mesh
    check_length(field, mesh.n_vertices, name="field", dim="vertex")
    # ½ (x_tail + x_head)
    midpoint_value = einx.mean("... edge [end]", field[..., mesh.edge_vertices])
    return green_gauss(midpoint_value, geometry)


def green_gauss(
    edge_value: Float[Array, "*batch edge"], geometry: MeshGeometry
) -> Float[Array, "*batch cell dim"]:
    """(1/w_c) ∑_{e∈c} σ_ce ℓ_e n_e (x̂_e − x̄_c), from a value on each edge.

    x̄_c is the mean over the edges of the cell. On the plane ∑ σ ℓ n = 0 and it
    changes nothing. On a sphere the normals of a cell add up to a vector along
    the vertical, and without x̄_c a constant field would have a gradient.
    """
    xp = namespace_of(edge_value)
    mesh = geometry.mesh
    # x̂_e − x̄_c
    around = edge_value[..., mesh.cell_edges]
    cell_mean = einx.mean("... cell [edge]", around)
    deviation = einx.subtract("... cell edge, ... cell", around, cell_mean)
    # σ_ce ℓ_e (x̂_e − x̄_c)
    sign = xp.asarray(mesh.cell_edge_sign, dtype=edge_value.dtype)
    length = metric_like(geometry.edge_length, edge_value)
    weighted = deviation * (length[mesh.cell_edges] * sign)
    normal = metric_like(geometry.edge_normal, edge_value)[mesh.cell_edges]
    total = einx.dot(
        "... cell [edge], cell [edge] dim -> ... cell dim", weighted, normal
    )
    area = metric_like(geometry.cell_area, edge_value)
    return einx.divide("... cell dim, cell -> ... cell dim", total, area)


def curl(
    circulation: Float[Array, "*batch edge"], geometry: MeshGeometry, *, at: Placement
) -> Float[Array, "*batch volume"]:
    """The circulation round every control volume, per unit area.

        at="cell":    ζ_c = (1/w_c) ∑_{e∈c} σ_ce C_e
        at="vertex":  ζ_v = (1/w_v) [B_evᵀ C]_v

    It is positive for a counter-clockwise current.

    Args:
        circulation: C_e, a velocity times a length. At cells it is taken along
            the edge, from the tail to the head; at vertices along the dual
            edge, from the centre of c⁻ to the centre of c⁺.
        geometry: The geometry of the mesh.
        at: The control volumes.

    Returns:
        The curl. The dual cell of a boundary vertex is open, so the value there
        misses the part along the boundary.

    Raises:
        MeshError: If ``circulation`` has not one value per edge.

    Examples:
        The curl of a gradient is zero:

        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 2.0))
        >>> geometry = mx.plane_geometry(mesh)
        >>> height = np.random.default_rng(0).normal(size=mesh.n_vertices)
        >>> along = (
        ...     mx.gradient(height, geometry, at="vertex") * geometry.edge_length
        ... )
        >>> bool(np.allclose(mx.curl(along, geometry, at="cell"), 0.0, atol=1e-14))
        True
    """
    check_length(circulation, geometry.mesh.n_edges, name="circulation", dim="edge")
    # at the tail the dual edge, from c⁻ to c⁺, runs clockwise
    turn = -1.0 if at == "vertex" else 1.0
    return turn * divergence(circulation, geometry, at=at)


def stiffness_apply(
    field: Float[Array, "*batch vertex"], geometry: MeshGeometry
) -> Float[Array, "*batch vertex"]:
    """The stiffness matrix times a vertex field, without building the matrix.

        [G x]_v = ∑_{e∋v} (d_e/ℓ_e) (x_v − x_{v'})

    It is −w_v times the Laplacian: the weak form, which an elliptic problem is
    solved in.

    Args:
        field: x_v.
        geometry: The geometry of the mesh.

    Returns:
        [G x]_v, in the field's unit.

    Raises:
        MeshError: If ``field`` has not one value per vertex.

    Examples:
        A constant is in the null space:

        >>> import numpy as np
        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        >>> geometry = mx.plane_geometry(
        ...     mx.from_triangles(corners, np.array([[0, 1, 2]]))
        ... )
        >>> bool(np.allclose(mx.stiffness_apply(np.ones(3), geometry), 0.0))
        True
    """
    volumes = control_volumes(geometry, "vertex")
    volumes.check(field)
    # (d_e/ℓ_e) [B_ev x]_e
    weight = metric_like(geometry.edge_weight, field)
    downgradient = -weight * face_difference(field, volumes)
    # G x = B_evᵀ diag(d/ℓ) B_ev x
    return einx.sum("... vertex [degree]", volumes.outflow(downgradient))


def laplacian(
    field: Float[Array, "*batch volume"], geometry: MeshGeometry, *, at: Placement
) -> Float[Array, "*batch volume"]:
    """The Laplacian of a field, with no gradient across the boundary.

        at="vertex":  (∇²x)_v = −[G x]_v / w_v
        at="cell":    (∇²x)_c = (1/w_c) ∑_{e∈c} (ℓ_e/d_e) (x_{c'} − x_c)

    Point by point the vertex form does not converge: on an icosphere it stays
    about 13 % off with the median dual and 3 % with the Voronoi dual, and where
    two spacings of a graded mesh meet it can be 100 % off. Averaged over the
    mesh, or in an elliptic problem, both converge.

    Args:
        field: x, one value per control volume.
        geometry: The geometry of the mesh, with
            [`VoronoiDual`][meshax.VoronoiDual] for a field at cells.
        at: Where the field lives.

    Returns:
        The Laplacian, in the field's unit per square metre.

    Raises:
        GeometryError: At cells, if the geometry has not the Voronoi dual.
        MeshError: If ``field`` has not one value per control volume.

    Examples:
        On an equilateral lattice it is exact for a quadratic: ∇²(x² + y²) = 4.

        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 1.0))
        >>> bowl = (mesh.vertices**2).sum(axis=1)
        >>> value = mx.laplacian(bowl, mx.plane_geometry(mesh), at="vertex")
        >>> inner = (abs(mesh.vertices - 4.0) < 2.0).all(axis=1)
        >>> bool(np.allclose(value[inner], 4.0))
        True
    """
    if at == "vertex":
        # −[G x]_v / w_v
        return -stiffness_apply(field, geometry) / metric_like(
            geometry.vertex_area, field
        )
    # (x_{c⁺} − x_{c⁻}) / d_e
    normal_gradient = gradient(field, geometry, at=at)
    # ℓ_e (∂x/∂n)_e
    flux = normal_gradient * metric_like(geometry.edge_length, field)
    return divergence(flux, geometry, at=at)


def area_flux_from_streamfunction(
    streamfunction: Float[Array, "*batch vertex"], geometry: MeshGeometry
) -> Float[Array, "*batch edge"]:
    """The area flux of a non-divergent current through every edge.

        v = k × ∇ψ,   U_e = ∫_e v · n ds = −(ψ_head − ψ_tail)

    Its divergence at cells is zero to rounding, whatever ψ is.

    Args:
        streamfunction: ψ_v, in m² s⁻¹.
        geometry: The geometry of the mesh.

    Returns:
        U_e, positive from c⁻ to c⁺.

    Raises:
        MeshError: If ``streamfunction`` has not one value per vertex.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        >>> geometry = mx.plane_geometry(
        ...     mx.from_triangles(corners, np.array([[0, 1, 2]]))
        ... )
        >>> psi = np.array([0.0, 1.0, 3.0])
        >>> mx.area_flux_from_streamfunction(psi, geometry).tolist()
        [-1.0, -3.0, -2.0]
    """
    volumes = control_volumes(geometry, "vertex")
    volumes.check(streamfunction, name="streamfunction")
    return -face_difference(streamfunction, volumes)


def dual_flux_from_streamfunction(
    streamfunction: Float[Array, "*batch vertex"], geometry: MeshGeometry
) -> Float[Array, "*batch edge"]:
    """The area flux of a non-divergent current through every dual face.

        V_e = ψ̄_{c⁺} − ψ̄_{c⁻},   ψ̄_c = (1/3) ∑_{v∈c} ψ_v

    Its divergence at interior vertices is zero to rounding, whatever ψ is. At a
    boundary vertex it is what crosses the boundary there, and zero if ψ is
    constant along it. It belongs to the dual cells of
    [`MedianDual`][meshax.MedianDual], whose corners are the centroids.

    Algorithm:
        1. Average the streamfunction over the corners of every cell.
        2. On a boundary edge, use the edge midpoint for the missing cell.
        3. Difference the two sides of every edge.

    Args:
        streamfunction: ψ_v, in m² s⁻¹.
        geometry: The geometry of the mesh.

    Returns:
        V_e, positive from the dual cell of the tail to that of the head.

    Raises:
        MeshError: If ``streamfunction`` has not one value per vertex.

    Examples:
        No water piles up in any dual cell of a basin whose coast is a
        streamline:

        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 1.0))
        >>> geometry = mx.plane_geometry(mesh)
        >>> psi = np.random.default_rng(0).normal(size=mesh.n_vertices)
        >>> flux = mx.dual_flux_from_streamfunction(psi * mesh.interior, geometry)
        >>> convergence = mx.divergence(flux, geometry, at="vertex")
        >>> bool(np.allclose(convergence, 0.0, atol=1e-14))
        True
    """
    mesh = geometry.mesh
    check_length(streamfunction, mesh.n_vertices, name="streamfunction", dim="vertex")
    xp = namespace_of(streamfunction)
    # ψ̄_c = (1/3) ∑_{v∈c} ψ_v
    cell_mean = einx.mean("... cell [corner]", streamfunction[..., mesh.cell_vertices])
    # ½ (ψ_tail + ψ_head)
    midpoint = einx.mean("... edge [end]", streamfunction[..., mesh.edge_vertices])
    # ψ̄ on each side, the midpoint where a side has no cell
    minus_cell, plus_cell = np.unstack(mesh.edge_cells, axis=1)
    minus_side = xp.where(
        xp.asarray(minus_cell >= 0), cell_mean[..., minus_cell], midpoint
    )
    plus_side = xp.where(
        xp.asarray(plus_cell >= 0), cell_mean[..., plus_cell], midpoint
    )
    # V_e = ψ̄_{c⁺} − ψ̄_{c⁻}
    return plus_side - minus_side


def courant_number(
    flux: Float[Array, "*batch edge"],
    geometry: MeshGeometry,
    time_step: float,
    *,
    at: Placement,
) -> Float[Array, "*batch volume"]:
    """The part of a control volume that the flow replaces in one time step.

        Co = (Δt / w) max(∑_e max(±F_e, 0), ∑_e max(∓F_e, 0))

    An explicit first-order upwind step is stable up to 1.

    Args:
        flux: F_e, the area flux through every face, as in
            [`divergence`][meshax.divergence].
        geometry: The geometry of the mesh.
        time_step: Δt, in seconds.
        at: The control volumes.

    Returns:
        The larger of what leaves and what enters, per control volume.

    Raises:
        MeshError: If ``flux`` has not one value per edge.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        >>> geometry = mx.plane_geometry(
        ...     mx.from_triangles(corners, np.array([[0, 1, 2]]))
        ... )
        >>> flux = np.array([1.0, 1.0, -1.0])
        >>> mx.courant_number(flux, geometry, 0.5, at="cell").tolist()
        [0.5]
    """
    volumes = control_volumes(geometry, at)
    check_length(flux, geometry.mesh.n_edges, name="flux", dim="edge")
    xp = namespace_of(flux)
    outflow = volumes.outflow(flux)
    leaving = einx.sum("... volume [degree]", xp.where(outflow > 0.0, outflow, 0.0))
    entering = einx.sum("... volume [degree]", xp.where(outflow < 0.0, -outflow, 0.0))
    replaced = xp.maximum(leaving, entering)
    return time_step * replaced / metric_like(volumes.area, flux)


def area_sum(
    field: Float[Array, "*batch volume"], geometry: MeshGeometry, *, at: Placement
) -> Float[Array, "*batch"]:
    """The integral of a field over the mesh, ∑ w x.

    Args:
        field: x, one value per control volume.
        geometry: The geometry of the mesh.
        at: Where the field lives.

    Returns:
        The integral, in the field's unit times a square metre.

    Raises:
        MeshError: If ``field`` has not one value per control volume.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        >>> geometry = mx.plane_geometry(
        ...     mx.from_triangles(corners, np.array([[0, 1, 2]]))
        ... )
        >>> float(mx.area_sum(np.array([3.0]), geometry, at="cell"))
        6.0
    """
    volumes = control_volumes(geometry, at)
    volumes.check(field)
    # ∑ w x
    return einx.sum("... [volume]", field * metric_like(volumes.area, field))


def area_mean(
    field: Float[Array, "*batch volume"], geometry: MeshGeometry, *, at: Placement
) -> Float[Array, "*batch"]:
    """The area-weighted mean of a field, ∑ w x / ∑ w.

    Args:
        field: x, one value per control volume.
        geometry: The geometry of the mesh.
        at: Where the field lives.

    Returns:
        The mean, in the field's unit.

    Raises:
        MeshError: If ``field`` has not one value per control volume.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        >>> geometry = mx.plane_geometry(
        ...     mx.from_triangles(corners, np.array([[0, 1, 2]]))
        ... )
        >>> bool(
        ...     np.isclose(
        ...         mx.area_mean(corners[:, 0], geometry, at="vertex"), 2 / 3
        ...     )
        ... )
        True
    """
    volumes = control_volumes(geometry, at)
    # ∑ w
    total_area = einx.sum("[volume]", metric_like(volumes.area, field))
    return area_sum(field, geometry, at=at) / total_area
