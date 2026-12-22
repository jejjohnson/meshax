"""The metric of a mesh on the plane or the sphere, and the rules for its dual."""

from __future__ import annotations

import abc
import dataclasses
from typing import ClassVar

import einx
import numpy as np
from geophysix.earth import SPHERE, Ellipsoid
from jaxtyping import Float
from pipekit_array.arrays import register_record

from meshax._src._arrays import Array, unit
from meshax._src.mesh import TriMesh, flat_cell_area
from meshax._src.topology import connected_components
from meshax.exceptions import GeometryError


__all__ = [
    "DualRule",
    "MedianDual",
    "MeshGeometry",
    "MeshQuality",
    "VoronoiDual",
    "plane_geometry",
    "quality",
    "sphere_geometry",
]


# A cell flatter than this, as a fraction of its longest edge squared, has no area.
_FLAT = 1e-12
# A cotangent below this is a right angle. In projected coordinates of 10⁷ m a
# 10 m cell has a cotangent to about 10⁻¹⁰ only.
_RIGHT_ANGLE = 1e-6

# How far a vertex may be from the sphere, as a fraction of its radius.
_OFF_SPHERE = 1e-9


class DualRule(abc.ABC):
    """Where the centre of a cell is, and how its area is shared by its vertices.

    The dual cell of a vertex is the patch of the domain that belongs to it. A
    rule is two sets of barycentric numbers per cell, so that it works on the
    plane and on the sphere. A subclass is a frozen dataclass.

    Attributes:
        orthogonal: Whether the line between two cell centres crosses their edge
            at a right angle, which a flux from two cell values needs.
    """

    orthogonal: ClassVar[bool]

    @abc.abstractmethod
    def centre_weights(
        self,
        cotangent: Float[np.ndarray, "cell corner"],
        opposite_square: Float[np.ndarray, "cell corner"],
    ) -> Float[np.ndarray, "cell corner"]:
        """The barycentric coordinates of the centre of each cell.

        Args:
            cotangent: cot α_k of the angle at each corner.
            opposite_square: ℓ_k², the squared length of the edge opposite it.

        Returns:
            Three weights per cell that sum to one.
        """

    @abc.abstractmethod
    def area_shares(
        self,
        cotangent: Float[np.ndarray, "cell corner"],
        opposite_square: Float[np.ndarray, "cell corner"],
    ) -> Float[np.ndarray, "cell corner"]:
        """The part of the area of each cell that belongs to each corner.

        Args:
            cotangent: cot α_k of the angle at each corner.
            opposite_square: ℓ_k², the squared length of the edge opposite it.

        Returns:
            Three shares per cell that sum to one.
        """


@dataclasses.dataclass(frozen=True)
class MedianDual(DualRule):
    """Centroids, and a third of each cell to each of its vertices.

        w_v = ∑_{c∋v} w_c / 3

    The areas are positive on any mesh, and equal the lumped mass of linear
    finite elements.

    Examples:
        >>> import numpy as np
        >>> from meshax import MedianDual
        >>> MedianDual().area_shares(np.ones((2, 3)), np.ones((2, 3))).shape
        (2, 3)
        >>> MedianDual().orthogonal
        False
    """

    orthogonal: ClassVar[bool] = False

    def centre_weights(
        self,
        cotangent: Float[np.ndarray, "cell corner"],
        opposite_square: Float[np.ndarray, "cell corner"],
    ) -> Float[np.ndarray, "cell corner"]:
        """One third each: the centroid."""
        del opposite_square
        return np.full_like(cotangent, 1.0 / 3.0)

    def area_shares(
        self,
        cotangent: Float[np.ndarray, "cell corner"],
        opposite_square: Float[np.ndarray, "cell corner"],
    ) -> Float[np.ndarray, "cell corner"]:
        """One third each."""
        del opposite_square
        return np.full_like(cotangent, 1.0 / 3.0)


@dataclasses.dataclass(frozen=True)
class VoronoiDual(DualRule):
    """Circumcentres, and to each vertex the points of the cell nearest to it.

        w_v = ¼ ∑_{e∋v} ℓ_e d_e

    The line between two circumcentres crosses their edge at a right angle, so
    the two-point flux between cells is consistent, and the vertex Laplacian is
    more accurate point by point than with [`MedianDual`][meshax.MedianDual].
    Every cell must be acute: in the others the circumcentre is outside.

    Use it for diffusion and elliptic problems. To advect a field at vertices use
    [`MedianDual`][meshax.MedianDual]: the flux of a streamfunction is taken
    between centroids, so with this rule the tendency converges on average, and
    at the worst vertex of an icosphere it stays 11 % off.

    Examples:
        In an equilateral cell the two rules agree:

        >>> import numpy as np
        >>> from meshax import VoronoiDual
        >>> cotangent = np.full((1, 3), 1.0 / np.sqrt(3.0))
        >>> shares = VoronoiDual().area_shares(cotangent, np.ones((1, 3)))
        >>> bool(np.allclose(shares, 1.0 / 3.0))
        True

        A right angle is refused:

        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        >>> mesh = mx.from_triangles(corners, np.array([[0, 1, 2]]))
        >>> try:
        ...     mx.plane_geometry(mesh, dual=mx.VoronoiDual())
        ... except mx.GeometryError as err:
        ...     print(err)
        VoronoiDual needs acute cells: 1 have an angle of 90° or more, e.g. [0]
    """

    orthogonal: ClassVar[bool] = True

    def _circumcentre(
        self,
        cotangent: Float[np.ndarray, "cell corner"],
        opposite_square: Float[np.ndarray, "cell corner"],
    ) -> Float[np.ndarray, "cell corner"]:
        """ℓ_k² cot α_k = 2 R² sin 2α_k, which sum to 8 A over the corners.

        Raises:
            GeometryError: If a cell is not acute.
        """
        obtuse = einx.any("cell [corner]", cotangent <= _RIGHT_ANGLE)
        if obtuse.any():
            worst = np.flatnonzero(obtuse)[:5].tolist()
            msg = (
                f"VoronoiDual needs acute cells: {int(obtuse.sum())} have an angle "
                f"of 90° or more, e.g. {worst}"
            )
            raise GeometryError(msg)
        return opposite_square * cotangent

    def centre_weights(
        self,
        cotangent: Float[np.ndarray, "cell corner"],
        opposite_square: Float[np.ndarray, "cell corner"],
    ) -> Float[np.ndarray, "cell corner"]:
        """λ_k = ℓ_k² cot α_k / ∑_j ℓ_j² cot α_j: the circumcentre.

        Raises:
            GeometryError: If a cell is not acute.
        """
        weight = self._circumcentre(cotangent, opposite_square)
        total = einx.sum("cell [corner]", weight)
        return einx.divide("cell corner, cell", weight, total)

    def area_shares(
        self,
        cotangent: Float[np.ndarray, "cell corner"],
        opposite_square: Float[np.ndarray, "cell corner"],
    ) -> Float[np.ndarray, "cell corner"]:
        """(1 − λ_k) / 2: half of what the centre leaves to the other corners.

        Raises:
            GeometryError: If a cell is not acute.
        """
        # corner k has ⅛ (ℓ_i² cot α_i + ℓ_j² cot α_j) of A = ⅛ ∑_j ℓ_j² cot α_j
        return 0.5 * (1.0 - self.centre_weights(cotangent, opposite_square))


@dataclasses.dataclass(frozen=True)
class MeshGeometry:
    """The metric of a mesh: every size an operator divides or multiplies by.

    Build one with [`plane_geometry`][meshax.plane_geometry] or
    [`sphere_geometry`][meshax.sphere_geometry]. It is float64 on the host, and
    the operators cast it to the dtype of the field. Once JAX is imported it is
    a pytree whose leaves are these arrays and the coordinates.

    Attributes:
        mesh: The mesh that these arrays measure.
        cell_area: w_c, the area of each cell.
        vertex_area: w_v, the area of the dual cell of each vertex.
        edge_length: ℓ_e, the length of each edge.
        edge_weight: d_e / ℓ_e = ½ (cot γ_e⁻ + cot γ_e⁺), the cotangent weight;
            γ_e^± are the angles opposite the edge.
        cell_centre: s_c, the centroid or the circumcentre, by the dual rule.
        edge_centre: s_e, the midpoint of each edge.
        edge_normal: n_e, the unit normal of each edge, from c⁻ to c⁺.
        dual: The rule that placed the centres and shared the areas.
    """

    mesh: TriMesh
    cell_area: Float[Array, " cell"]
    vertex_area: Float[Array, " vertex"]
    edge_length: Float[Array, " edge"]
    edge_weight: Float[Array, " edge"]
    cell_centre: Float[Array, "cell dim"]
    edge_centre: Float[Array, "edge dim"]
    edge_normal: Float[Array, "edge dim"]
    dual: DualRule

    @property
    def dual_length(self) -> Float[Array, " edge"]:
        """d_e = (d_e / ℓ_e) ℓ_e, the distance between the two circumcentres.

        On a boundary edge it is the distance from the one circumcentre to it.
        """
        return self.edge_weight * self.edge_length


register_record(MeshGeometry, meta_fields=("dual",))


@dataclasses.dataclass(frozen=True)
class _Corners:
    """What the flat triangle through the corners of each cell measures."""

    # a_k · b_k of the two sides that leave corner k
    product: Float[np.ndarray, "cell corner"]
    # ℓ_k² of the edge opposite corner k
    opposite_square: Float[np.ndarray, "cell corner"]
    # A, the area of the flat triangle
    area: Float[np.ndarray, " cell"]

    @property
    def cotangent(self) -> Float[np.ndarray, "cell corner"]:
        # cot α_k = a_k · b_k / (2 A)
        return einx.divide("cell corner, cell", self.product, 2.0 * self.area)


def _corner_geometry(mesh: TriMesh) -> _Corners:
    """The dot products, squared lengths and area of each flat triangle.

    Raises:
        GeometryError: If a cell has no area.
    """
    corners = np.asarray(mesh.vertices)[mesh.cell_vertices]
    following = einx.roll("cell [corner] dim", corners, shift=-1)
    previous = einx.roll("cell [corner] dim", corners, shift=1)
    to_following = following - corners
    to_previous = previous - corners
    product = einx.sum("cell corner [dim]", to_following * to_previous)
    opposite_square = einx.sum("cell corner [dim]", (previous - following) ** 2)
    area = flat_cell_area(mesh)
    longest = einx.max("cell [corner]", opposite_square)
    flat = area <= _FLAT * longest
    if flat.any():
        msg = (
            f"{int(flat.sum())} cell(s) have zero area, "
            f"e.g. index {int(np.argmax(flat))}"
        )
        raise GeometryError(msg)
    return _Corners(product=product, opposite_square=opposite_square, area=area)


def _edge_weight(
    mesh: TriMesh, cotangent: Float[np.ndarray, "cell corner"]
) -> Float[np.ndarray, " edge"]:
    """½ (cot γ_e⁻ + cot γ_e⁺), from the angles opposite each edge."""
    # edge k runs from corner k to corner k + 1, so corner k − 1 is opposite
    opposite = einx.roll("cell [corner]", cotangent, shift=1)
    weight = np.zeros(mesh.n_edges)
    np.add.at(weight, mesh.cell_edges, 0.5 * opposite)
    return weight


def _vertex_area(
    mesh: TriMesh, corners: _Corners, cell_area: np.ndarray, dual: DualRule
) -> Float[np.ndarray, " vertex"]:
    """w_v = ∑_{c∋v} share_{c,v} w_c."""
    shares = dual.area_shares(corners.cotangent, corners.opposite_square)
    parts = einx.multiply("cell corner, cell", shares, cell_area)
    area = np.zeros(mesh.n_vertices)
    np.add.at(area, mesh.cell_vertices, parts)
    return area


def _cell_centre(
    mesh: TriMesh, corners: _Corners, dual: DualRule
) -> Float[np.ndarray, "cell dim"]:
    """s_c = ∑_k λ_k s_k, on the flat triangle."""
    weights = dual.centre_weights(corners.cotangent, corners.opposite_square)
    points = np.asarray(mesh.vertices)[mesh.cell_vertices]
    return einx.dot("cell [corner], cell [corner] dim -> cell dim", weights, points)


def plane_geometry(mesh: TriMesh, *, dual: DualRule = MedianDual()) -> MeshGeometry:  # noqa: B008
    """The metric of a mesh on the plane.

        w_c = ½ (s_1 − s_0) × (s_2 − s_0),   ℓ_e = |s_head − s_tail|
        d_e / ℓ_e = ½ (cot γ_e⁻ + cot γ_e⁺)

    Args:
        mesh: A mesh with two coordinates per vertex.
        dual: The rule for the cell centres and the vertex areas.

    Returns:
        The geometry, in the unit of the coordinates.

    Raises:
        GeometryError: If the mesh is not on a plane, a cell has no area, or the
            dual rule refuses a cell.

    Examples:
        The areas of the cells and of the dual cells tile the same square:

        >>> import numpy as np
        >>> import meshax as mx
        >>> square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        >>> mesh = mx.from_triangles(square, np.array([[0, 1, 2], [0, 2, 3]]))
        >>> geometry = mx.plane_geometry(mesh)
        >>> bool(np.isclose(geometry.cell_area.sum(), 1.0))
        True
        >>> bool(np.isclose(geometry.vertex_area.sum(), 1.0))
        True

        The diagonal is opposite two right angles, so its weight is zero:

        >>> bool(np.allclose(geometry.edge_weight, [0.5, 0.0, 0.5, 0.5, 0.5]))
        True
    """
    vertices = np.asarray(mesh.vertices)
    if vertices.shape[1] != 2:
        msg = (
            "plane_geometry needs two coordinates per vertex, got "
            f"{vertices.shape[1]}; use sphere_geometry for a sphere"
        )
        raise GeometryError(msg)
    corners = _corner_geometry(mesh)
    # s_head − s_tail
    tail, head = np.unstack(vertices[mesh.edge_vertices], axis=1)
    along = head - tail
    length = np.sqrt(einx.sum("edge [dim]", along**2))
    tangent = einx.divide("edge dim, edge", along, length)
    # n = (t_y, −t_x): to the right of the edge, where c⁺ is
    tangent_x, tangent_y = np.unstack(tangent, axis=1)
    normal = np.stack([tangent_y, -tangent_x], axis=1)
    return MeshGeometry(
        mesh=mesh,
        cell_area=corners.area,
        vertex_area=_vertex_area(mesh, corners, corners.area, dual),
        edge_length=length,
        edge_weight=_edge_weight(mesh, corners.cotangent),
        cell_centre=_cell_centre(mesh, corners, dual),
        edge_centre=0.5 * (tail + head),
        edge_normal=normal,
        dual=dual,
    )


def _spherical_area(
    corners: Float[np.ndarray, "cell corner dim"],
) -> Float[np.ndarray, " cell"]:
    """The solid angle of the triangle between three unit vectors.

    tan(Ω/2) = a · (b × c) / (1 + a·b + b·c + c·a), with the triple product
    taken on the differences, a · ((b − a) × (c − a)), so that a small triangle
    keeps its digits.
    """
    first, second, third = np.unstack(corners, axis=1)
    cross = np.linalg.cross(second - first, third - first)
    triple = einx.sum("cell [dim]", first * cross)
    pairs = first * second + second * third + third * first
    denominator = 1.0 + einx.sum("cell [dim]", pairs)
    return 2.0 * np.arctan2(triple, denominator)


def sphere_geometry(
    mesh: TriMesh,
    *,
    earth: Ellipsoid = SPHERE,
    dual: DualRule = MedianDual(),  # noqa: B008
) -> MeshGeometry:
    """The metric of a mesh on a sphere.

    The lengths and the cell areas are those of great circles, and the centres
    are on the sphere. The cotangent weights are those of the flat triangle
    through the corners, as in linear finite elements on the surface.

    Args:
        mesh: A mesh with three coordinates per vertex, all on the sphere and
            its cells counter-clockwise from outside, as
            [`icosphere`][meshax.icosphere] makes.
        earth: The sphere; `geophysix.earth.sphere(R)` makes one of radius R.
        dual: The rule for the cell centres and the vertex areas.

    Returns:
        The geometry, in metres.

    Raises:
        GeometryError: If ``earth`` is flattened, a vertex is not on it, a cell
            is clockwise or has no area, or the dual rule refuses a cell.

    Examples:
        The areas add up to 4 π R²:

        >>> import numpy as np
        >>> import meshax as mx
        >>> from geophysix.earth import sphere
        >>> unit = sphere(1.0)
        >>> geometry = mx.sphere_geometry(mx.icosphere(2, earth=unit), earth=unit)
        >>> bool(np.isclose(geometry.cell_area.sum(), 4.0 * np.pi, rtol=1e-14))
        True
        >>> bool(np.isclose(geometry.vertex_area.sum(), 4.0 * np.pi, rtol=1e-14))
        True
    """
    if earth.flattening != 0.0:
        msg = f"sphere_geometry needs a sphere, got a flattening of {earth.flattening}"
        raise GeometryError(msg)
    vertices = np.asarray(mesh.vertices)
    if vertices.shape[1] != 3:
        msg = (
            "sphere_geometry needs three coordinates per vertex, got "
            f"{vertices.shape[1]}; use plane_geometry for a plane"
        )
        raise GeometryError(msg)
    radius = earth.mean_radius
    distance = np.sqrt(einx.sum("vertex [dim]", vertices**2))
    off = np.abs(distance - radius) > _OFF_SPHERE * radius
    if off.any():
        msg = (
            f"{int(off.sum())} vertices are not on the sphere of radius {radius} m, "
            f"e.g. index {int(np.argmax(off))}"
        )
        raise GeometryError(msg)
    corners = _corner_geometry(mesh)
    unit_vertices = unit(vertices)

    # --- cells ---
    # w_c = R² Ω_c
    cell_area = radius**2 * _spherical_area(unit_vertices[mesh.cell_vertices])
    if (cell_area <= 0.0).any():
        clockwise = int((cell_area <= 0.0).sum())
        msg = f"{clockwise} cell(s) are clockwise seen from outside the sphere"
        raise GeometryError(msg)
    centre = radius * unit(_cell_centre(mesh, corners, dual))

    # --- edges ---
    tail, head = np.unstack(unit_vertices[mesh.edge_vertices], axis=1)
    chord = np.sqrt(einx.sum("edge [dim]", (head - tail) ** 2))
    # ℓ = 2 R asin(|s_head − s_tail| / 2)
    length = 2.0 * radius * np.arcsin(0.5 * chord)
    upward = unit(tail + head)
    # n = t × k: to the right of the edge, where c⁺ is
    normal = np.linalg.cross(unit(head - tail), upward)
    return MeshGeometry(
        mesh=mesh,
        cell_area=cell_area,
        vertex_area=_vertex_area(mesh, corners, cell_area, dual),
        edge_length=length,
        edge_weight=_edge_weight(mesh, corners.cotangent),
        cell_centre=centre,
        edge_centre=radius * upward,
        edge_normal=normal,
        dual=dual,
    )


@dataclasses.dataclass(frozen=True)
class MeshQuality:
    """A report on the shape of a mesh, from [`quality`][meshax.quality].

    Attributes:
        smallest_angle: The smallest angle of any cell, in degrees.
        largest_angle: The largest angle of any cell, in degrees.
        n_obtuse: The cells with an angle over 90°, which
            [`VoronoiDual`][meshax.VoronoiDual] refuses.
        n_negative_interior: The interior edges with a negative cotangent
            weight. It is 0 on a Delaunay mesh; otherwise diffusion couples two
            neighbours with the wrong sign.
        n_negative_boundary: The same count on boundary edges, which Delaunay
            does not cover.
        n_boundary_loops: The coastlines: the outer one and one per island.
        shortest_edge: The shortest edge, which sets the time step.
        longest_edge: The longest edge.
    """

    smallest_angle: float
    largest_angle: float
    n_obtuse: int
    n_negative_interior: int
    n_negative_boundary: int
    n_boundary_loops: int
    shortest_edge: float
    longest_edge: float


def quality(geometry: MeshGeometry) -> MeshQuality:
    """The angles, signs and sizes that say if a mesh suits a model.

    Args:
        geometry: The geometry of the mesh.

    Returns:
        The report.

    Examples:
        A square cut along its diagonal:

        >>> import numpy as np
        >>> import meshax as mx
        >>> square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        >>> mesh = mx.from_triangles(square, np.array([[0, 1, 2], [0, 2, 3]]))
        >>> report = mx.quality(mx.plane_geometry(mesh))
        >>> round(report.smallest_angle), round(report.largest_angle)
        (45, 90)
        >>> report.n_obtuse, report.n_negative_interior, report.n_boundary_loops
        (0, 0, 1)
    """
    mesh = geometry.mesh
    corners = _corner_geometry(mesh)
    twice_area = einx.id("cell -> cell corner", 2.0 * corners.area, corner=3)
    # α_k = atan2(2 A, a_k · b_k)
    angle = np.degrees(np.arctan2(twice_area, corners.product))
    # a weight of −10⁻¹⁴ is a zero with rounding
    negative = np.asarray(geometry.edge_weight) < -_FLAT
    # each loop is one component of the boundary; interior vertices are none
    ends = mesh.edge_vertices[mesh.boundary_edges]
    label = connected_components(mesh.n_vertices, ends)
    n_loops = np.unique(label[ends]).size
    return MeshQuality(
        smallest_angle=float(angle.min()),
        largest_angle=float(angle.max()),
        n_obtuse=int(einx.any("cell [corner]", corners.cotangent < -_FLAT).sum()),
        n_negative_interior=int((negative & ~mesh.boundary_edges).sum()),
        n_negative_boundary=int((negative & mesh.boundary_edges).sum()),
        n_boundary_loops=int(n_loops),
        shortest_edge=float(np.min(geometry.edge_length)),
        longest_edge=float(np.max(geometry.edge_length)),
    )
