"""Transport and diffusion, and the choices of the value that a face carries."""

from __future__ import annotations

import abc
import dataclasses
from collections.abc import Mapping

import einx
import numpy as np
from jaxtyping import Float
from pipekit_array.arrays import namespace_of

from meshax._src._arrays import Array, Placement, check_length, metric_like
from meshax._src.boundary import EdgeCondition, Wall, boundary_transport, check_tags
from meshax._src.geometry import MeshGeometry
from meshax._src.operators import (
    ControlVolumes,
    cell_gradient,
    check_orthogonal,
    control_volumes,
    divergence,
    face_difference,
    green_gauss,
)
from meshax.exceptions import BoundaryError


__all__ = [
    "BarthJespersen",
    "Centred",
    "GradientRule",
    "GreenGauss",
    "LeastSquares",
    "Limiter",
    "Muscl",
    "Reconstruction",
    "Unlimited",
    "Upwind",
    "Venkatakrishnan",
    "advect",
    "diffuse",
    "reconstruct",
]


class GradientRule(abc.ABC):
    """How the gradient vector of a control volume is found from its neighbours.

    A subclass is a frozen dataclass.
    """

    @abc.abstractmethod
    def __call__(
        self,
        field: Float[Array, "*batch volume"],
        geometry: MeshGeometry,
        *,
        at: Placement,
    ) -> Float[Array, "*batch volume dim"]:
        """The gradient in every control volume.

        Args:
            field: x, one value per control volume.
            geometry: The geometry of the mesh.
            at: Where the field lives.

        Returns:
            The gradient, in the field's unit per metre.
        """


@dataclasses.dataclass(frozen=True)
class GreenGauss(GradientRule):
    """The gradient from the values on the faces, by the divergence theorem.

        at="cell":    (∇x)_c = (1/w_c) ∑_{e∈c} σ_ce ℓ_e n_e (x̂_e − x̄_c)
        at="vertex":  (∇x)_v = ∑_{c∋v} w_c (∇x)_c / ∑_{c∋v} w_c

    with x̂_e the mean of the two sides and x̄_c that of the three x̂_e. At vertices
    of the plane it is exact for a linear field. At cells it is so only where the
    line between two centres crosses their edge in the middle: on an icosphere the
    worst cell stays 16 % off however fine the mesh, so
    [`LeastSquares`][meshax.LeastSquares] is the better choice there.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 1.0))
        >>> geometry = mx.plane_geometry(mesh)
        >>> eastward = mesh.vertices[:, 0]
        >>> slope = mx.GreenGauss()(eastward, geometry, at="vertex")
        >>> bool(np.allclose(slope, [1.0, 0.0]))
        True
    """

    def __call__(
        self,
        field: Float[Array, "*batch volume"],
        geometry: MeshGeometry,
        *,
        at: Placement,
    ) -> Float[Array, "*batch volume dim"]:
        """The gradient in every control volume."""
        if at == "cell":
            return green_gauss(
                Centred().face_value(field, field, geometry, at=at), geometry
            )
        slope = cell_gradient(field, geometry)
        cells, present = geometry.mesh.topology.vertex_cells
        area = metric_like(geometry.cell_area, field)
        # ∑_{c∋v} w_c (∇x)_c / ∑_{c∋v} w_c, with no weight in a pad
        weight = area[cells] * metric_like(present, field)
        total = einx.dot(
            "... vertex [cell] dim, vertex [cell] -> ... vertex dim",
            slope[..., cells, :],
            weight,
        )
        total_weight = einx.sum("vertex [cell]", weight)
        return einx.divide(
            "... vertex dim, vertex -> ... vertex dim", total, total_weight
        )


def _tangent_components(
    volumes: ControlVolumes,
    displacement: Float[Array, "volume degree dim"],
    field: Array,
) -> tuple[Float[Array, "volume degree 2"], Float[Array, "volume 2 dim"]]:
    """The displacements in two directions along the surface, and those directions.

    On the plane they are x and y. On a sphere they are any two orthogonal
    directions in the tangent plane at the centre of the volume.
    """
    xp = namespace_of(displacement)
    if displacement.shape[-1] == 2:
        n_volumes = displacement.shape[0]
        axes = einx.id("axis dim -> volume axis dim", np.eye(2), volume=n_volumes)
        return displacement, metric_like(axes, field)
    centre = metric_like(volumes.centre, field)
    upward = _unit(centre)
    # the axis least aligned with the vertical, a constant of the mesh
    smallest = xp.argmin(xp.abs(upward), axis=-1)
    helper = xp.eye(3, dtype=upward.dtype)[smallest]
    first = _unit(xp.linalg.cross(helper, upward))
    second = xp.linalg.cross(upward, first)
    axes = xp.stack([first, second], axis=1)
    components = einx.dot(
        "volume degree [dim], volume axis [dim] -> volume degree axis",
        displacement,
        axes,
    )
    return components, axes


def _unit(vectors: Float[Array, "volume dim"]) -> Float[Array, "volume dim"]:
    """Each vector divided by its length."""
    xp = namespace_of(vectors)
    length = xp.sqrt(einx.sum("volume [dim]", vectors**2))
    return einx.divide("volume dim, volume", vectors, length)


@dataclasses.dataclass(frozen=True)
class LeastSquares(GradientRule):
    """The gradient that fits the neighbours best, the near ones counting more.

        min_g ∑_{v'∼v} |Δs|⁻² (x_{v'} − x_v − g · Δs)²,   Δs = s_{v'} − s_v

    It is exact for a linear field on any mesh, at vertices and at cells. A
    volume with neighbours in one direction only gets the slope along it.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 1.0))
        >>> geometry = mx.plane_geometry(mesh)
        >>> eastward = mesh.vertices[:, 0]
        >>> slope = mx.LeastSquares()(eastward, geometry, at="vertex")
        >>> bool(np.allclose(slope, [1.0, 0.0]))
        True
    """

    def __call__(
        self,
        field: Float[Array, "*batch volume"],
        geometry: MeshGeometry,
        *,
        at: Placement,
    ) -> Float[Array, "*batch volume dim"]:
        """The gradient in every control volume."""
        xp = namespace_of(field)
        volumes = control_volumes(geometry, at)
        # the metric in its own precision: a difference of coordinates loses digits
        centre = volumes.centre
        displacement = _from_centre(centre[volumes.neighbours], centre)
        displacement = metric_like(displacement, field)
        components, axes = _tangent_components(volumes, displacement, field)

        # --- the normal equations, M g = b ---
        # |Δs|⁻², and 0 for a pad, where Δs = 0
        square = einx.sum("volume degree [axis]", components**2)
        weight = xp.where(square > 0.0, 1.0 / xp.where(square > 0.0, square, 1.0), 0.0)
        # M = ∑ |Δs|⁻² Δs Δsᵀ
        weighted = einx.multiply(
            "volume degree axis, volume degree", components, weight
        )
        moment = einx.dot(
            "volume [degree] row, volume [degree] col -> volume row col",
            weighted,
            components,
        )
        # x_{v'} − x_v
        difference = field[..., volumes.neighbours] - field[..., None]
        # b = ∑ |Δs|⁻² Δs (x_{v'} − x_v)
        right_side = einx.dot(
            "... volume [degree], volume [degree] axis -> ... volume axis",
            difference,
            weighted,
        )

        # --- g = M⁺ b, back in the coordinates of the mesh ---
        inverse = _pseudo_inverse(moment)
        slope = einx.dot(
            "... volume [col], volume row [col] -> ... volume row", right_side, inverse
        )
        return einx.dot(
            "... volume [axis], volume [axis] dim -> ... volume dim", slope, axes
        )


def _from_centre(
    points: Float[Array, "volume degree dim"], centre: Float[Array, "volume dim"]
) -> Float[Array, "volume degree dim"]:
    """The displacement of the points of each volume from its centre."""
    return einx.subtract("volume degree dim, volume dim", points, centre)


def _pseudo_inverse(
    moment: Float[Array, "volume 2 2"],
) -> Float[Array, "volume 2 2"]:
    """M⁺ of a symmetric positive semi-definite 2 × 2 matrix.

    M⁻¹ = adj(M) / det(M). With neighbours along one line M has rank one, and
    M⁺ = M / tr(M)²; with no neighbour it is zero.
    """
    xp = namespace_of(moment)
    xx = moment[..., 0, 0]
    xy = moment[..., 0, 1]
    yy = moment[..., 1, 1]
    trace_square = (xx + yy) ** 2
    determinant = xx * yy - xy**2
    # the two eigenvalues differ by more than a factor of 10⁶
    regular = determinant > 1e-6 * trace_square
    present = trace_square > 0.0
    # each quotient is guarded, so that no branch has a NaN gradient
    inverse_determinant = 1.0 / xp.where(regular, determinant, 1.0)
    inverse_trace = 1.0 / xp.where(present, trace_square, 1.0)
    adjugate = xp.stack(
        [xp.stack([yy, -xy], axis=-1), xp.stack([-xy, xx], axis=-1)], axis=-2
    )
    full_rank = einx.multiply("volume row col, volume", adjugate, inverse_determinant)
    rank_one = einx.multiply("volume row col, volume", moment, inverse_trace)
    is_regular = einx.id("volume -> volume row col", regular, row=2, col=2)
    return xp.where(is_regular, full_rank, rank_one)


class Limiter(abc.ABC):
    """How far a gradient may take a face value away from the volume's own.

    The factor of a volume is the smallest over its faces, so that no face value
    leaves the range of the volume and its neighbours. A subclass is a frozen
    dataclass.
    """

    @abc.abstractmethod
    def factor(
        self,
        increment: Float[Array, "*batch volume degree"],
        room: Float[Array, "*batch volume degree"],
    ) -> Float[Array, "*batch volume degree"]:
        """The factor φ in [0, 1] that each face asks for.

        Args:
            increment: Δ = ∇x · (s_face − s_volume).
            room: Δ_max, of the sign of Δ: how far the neighbours reach on that
                side, x_max − x or x_min − x.

        Returns:
            φ, 1 where Δ = 0.
        """


@dataclasses.dataclass(frozen=True)
class Unlimited(Limiter):
    """No limit: second order everywhere, with overshoots at a front.

    Examples:
        >>> import numpy as np
        >>> from meshax import Unlimited
        >>> Unlimited().factor(np.array([2.0]), np.array([1.0])).tolist()
        [1.0]
    """

    def factor(
        self,
        increment: Float[Array, "*batch volume degree"],
        room: Float[Array, "*batch volume degree"],
    ) -> Float[Array, "*batch volume degree"]:
        """One."""
        del room
        return namespace_of(increment).ones_like(increment)


@dataclasses.dataclass(frozen=True)
class BarthJespersen(Limiter):
    """The strict limiter: φ = min(1, Δ_max / Δ).

    No face value leaves the range of the neighbours. It is not smooth, so a
    gradient taken through it jumps.

    Examples:
        >>> import numpy as np
        >>> from meshax import BarthJespersen
        >>> increment = np.array([2.0, 1.0, 0.0])
        >>> BarthJespersen().factor(increment, np.array([1.0, 3.0, 1.0])).tolist()
        [0.5, 1.0, 1.0]

    References:
        Barth and Jespersen (1989), AIAA 89-0366.
    """

    def factor(
        self,
        increment: Float[Array, "*batch volume degree"],
        room: Float[Array, "*batch volume degree"],
    ) -> Float[Array, "*batch volume degree"]:
        """min(1, Δ_max / Δ)."""
        xp = namespace_of(increment)
        exceeds = xp.abs(increment) > xp.abs(room)
        # Δ_max / Δ, only where it is below one, so that Δ ≠ 0
        ratio = room / xp.where(exceeds, increment, 1.0)
        return xp.where(exceeds, ratio, 1.0)


@dataclasses.dataclass(frozen=True)
class Venkatakrishnan(Limiter):
    """A smooth limiter, which behaves better under automatic differentiation.

        φ = (Δ_max² + 2 Δ_max Δ + ε²) / (Δ_max² + 2 Δ² + Δ_max Δ + ε²)

    cut at 1. It limits a little everywhere, also where the field is smooth.

    Attributes:
        epsilon: ε, in the field's unit. Variations below it are not limited.

    Examples:
        >>> import numpy as np
        >>> from meshax import Venkatakrishnan
        >>> increment = np.array([1.0, 0.0])
        >>> Venkatakrishnan().factor(increment, np.array([1.0, 0.0])).tolist()
        [0.75, 1.0]

    References:
        Venkatakrishnan (1995), J. Comput. Phys. 118, 120-130.
    """

    epsilon: float = 0.0

    def factor(
        self,
        increment: Float[Array, "*batch volume degree"],
        room: Float[Array, "*batch volume degree"],
    ) -> Float[Array, "*batch volume degree"]:
        """The smooth factor, at most 1."""
        xp = namespace_of(increment)
        product = room * increment
        base = room**2 + self.epsilon**2
        # Δ_max² + 2 Δ² + Δ_max Δ + ε²
        denominator = base + 2.0 * increment**2 + product
        flat = denominator == 0.0
        ratio = (base + 2.0 * product) / xp.where(flat, 1.0, denominator)
        return xp.where(flat, 1.0, xp.minimum(ratio, 1.0))


class Reconstruction(abc.ABC):
    """Which value of the field a face carries. A subclass is a frozen dataclass."""

    @abc.abstractmethod
    def face_value(
        self,
        field: Float[Array, "*batch volume"],
        flux: Float[Array, "*batch edge"],
        geometry: MeshGeometry,
        *,
        at: Placement,
    ) -> Float[Array, "*batch edge"]:
        """The value on every face.

        Args:
            field: x, one value per control volume.
            flux: F_e, the area flux through every face; only its sign matters.
            geometry: The geometry of the mesh.
            at: Where the field lives.

        Returns:
            x̂_e. At cells, on a boundary edge, a value from inside.
        """


@dataclasses.dataclass(frozen=True)
class Centred(Reconstruction):
    """The mean of the two sides: x̂_e = ½ (x_minus + x_plus).

    Second order, and with the median dual exact for a uniform current carrying
    a linear field. It is not monotone: it needs some diffusion to stay clean.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        >>> geometry = mx.plane_geometry(
        ...     mx.from_triangles(corners, np.array([[0, 1, 2]]))
        ... )
        >>> field = np.array([0.0, 1.0, 3.0])
        >>> mx.reconstruct(
        ...     field, np.ones(3), geometry, at="vertex", scheme=mx.Centred()
        ... ).tolist()
        [0.5, 1.5, 2.0]
    """

    def face_value(
        self,
        field: Float[Array, "*batch volume"],
        flux: Float[Array, "*batch edge"],
        geometry: MeshGeometry,
        *,
        at: Placement,
    ) -> Float[Array, "*batch edge"]:
        """½ (x_minus + x_plus)."""
        del flux
        volumes = control_volumes(geometry, at)
        return 0.5 * (field[..., volumes.minus] + field[..., volumes.plus])


@dataclasses.dataclass(frozen=True)
class Upwind(Reconstruction):
    """The value on the side the flow comes from.

    Monotone up to a Courant number of 1, conservative and first order: it
    smears an eddy as a diffusion of about |v| h / 2 would.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        >>> geometry = mx.plane_geometry(
        ...     mx.from_triangles(corners, np.array([[0, 1, 2]]))
        ... )
        >>> field = np.array([0.0, 1.0, 3.0])
        >>> flux = np.array([1.0, -1.0, 1.0])
        >>> mx.reconstruct(
        ...     field, flux, geometry, at="vertex", scheme=mx.Upwind()
        ... ).tolist()
        [0.0, 3.0, 1.0]
    """

    def face_value(
        self,
        field: Float[Array, "*batch volume"],
        flux: Float[Array, "*batch edge"],
        geometry: MeshGeometry,
        *,
        at: Placement,
    ) -> Float[Array, "*batch edge"]:
        """x_minus where F_e ≥ 0, else x_plus."""
        volumes = control_volumes(geometry, at)
        xp = namespace_of(field, flux)
        return xp.where(
            flux >= 0.0, field[..., volumes.minus], field[..., volumes.plus]
        )


@dataclasses.dataclass(frozen=True)
class Muscl(Reconstruction):
    """The upwind value, moved to the face along a limited gradient.

        x̂_e = x_up + φ_up ∇x_up · (s_e − s_up)

    Second order where the field is smooth, and first order at a front. With
    [`BarthJespersen`][meshax.BarthJespersen] at cells a positive field stays
    positive. At vertices it can undershoot by a percent or two on a coast,
    because a coastal vertex sits on the rim of its own dual cell and has
    neighbours on one side only.

    Attributes:
        gradient: How ∇x is found.
        limiter: How φ is found.

    Examples:
        Without a limiter it is exact for a linear field:

        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 1.0))
        >>> geometry = mx.plane_geometry(mesh)
        >>> value = mx.reconstruct(
        ...     mesh.vertices[:, 0],
        ...     np.ones(mesh.n_edges),
        ...     geometry,
        ...     at="vertex",
        ...     scheme=mx.Muscl(limiter=mx.Unlimited()),
        ... )
        >>> bool(np.allclose(value, geometry.edge_centre[:, 0]))
        True
    """

    gradient: GradientRule = LeastSquares()
    limiter: Limiter = BarthJespersen()

    def face_value(
        self,
        field: Float[Array, "*batch volume"],
        flux: Float[Array, "*batch edge"],
        geometry: MeshGeometry,
        *,
        at: Placement,
    ) -> Float[Array, "*batch edge"]:
        """x_up + φ_up ∇x_up · (s_e − s_up)."""
        volumes = control_volumes(geometry, at)
        slope = self.gradient(field, geometry, at=at)
        factor = self._volume_factor(field, slope, volumes, geometry)
        limited = einx.multiply(
            "... volume dim, ... volume -> ... volume dim", slope, factor
        )
        # x_side + φ ∇x · (s_e − s_side), from both sides of the face
        sides = []
        for side in (volumes.minus, volumes.plus):
            offset = metric_like(geometry.edge_centre - volumes.centre[side], field)
            increment = einx.dot(
                "... edge [dim], edge [dim] -> ... edge", limited[..., side, :], offset
            )
            sides.append(field[..., side] + increment)
        xp = namespace_of(field, flux)
        return xp.where(flux >= 0.0, sides[0], sides[1])

    def _volume_factor(
        self,
        field: Float[Array, "*batch volume"],
        slope: Float[Array, "*batch volume dim"],
        volumes: ControlVolumes,
        geometry: MeshGeometry,
    ) -> Float[Array, "*batch volume"]:
        """φ of each volume, the smallest that one of its faces asks for."""
        xp = namespace_of(field)
        # Δ = ∇x · (s_e − s_volume); a pad has none
        offset = _from_centre(geometry.edge_centre[volumes.faces], volumes.centre)
        present = metric_like(volumes.sign != 0, field)
        increment = present * einx.dot(
            "... volume [dim], volume degree [dim] -> ... volume degree",
            slope,
            metric_like(offset, field),
        )
        # the range of the volume and its neighbours
        difference = field[..., volumes.neighbours] - field[..., None]
        highest = xp.maximum(einx.max("... volume [degree]", difference), 0.0)
        lowest = xp.minimum(einx.min("... volume [degree]", difference), 0.0)
        room = xp.where(increment > 0.0, highest[..., None], lowest[..., None])
        return einx.min("... volume [degree]", self.limiter.factor(increment, room))


def reconstruct(
    field: Float[Array, "*batch volume"],
    flux: Float[Array, "*batch edge"],
    geometry: MeshGeometry,
    *,
    at: Placement,
    scheme: Reconstruction,
) -> Float[Array, "*batch edge"]:
    """The value of a field on every face, as a scheme sees it.

    Args:
        field: x, one value per control volume.
        flux: F_e, the area flux through every face, as in
            [`divergence`][meshax.divergence]; only its sign matters.
        geometry: The geometry of the mesh.
        at: Where the field lives.
        scheme: The reconstruction.

    Returns:
        x̂_e. At cells, on a boundary edge, a value from inside.

    Raises:
        MeshError: If an array has the wrong length.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> corners = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        >>> geometry = mx.plane_geometry(
        ...     mx.from_triangles(corners, np.array([[0, 1, 2]]))
        ... )
        >>> mx.reconstruct(
        ...     np.array([7.0]), np.ones(3), geometry, at="cell", scheme=mx.Upwind()
        ... ).tolist()
        [7.0, 7.0, 7.0]
    """
    volumes = control_volumes(geometry, at)
    volumes.check(field)
    check_length(flux, geometry.mesh.n_edges, name="flux", dim="edge")
    return scheme.face_value(field, flux, geometry, at=at)


def advect(
    field: Float[Array, "*batch volume"],
    flux: Float[Array, "*batch edge"],
    geometry: MeshGeometry,
    *,
    at: Placement,
    scheme: Reconstruction,
    boundary: Mapping[str, EdgeCondition] | None = None,
    boundary_flux: Float[Array, "*batch edge"] | None = None,
) -> Float[Array, "*batch volume"]:
    """The rate of change of a field that a current carries, −∇·(v x).

        ∂x/∂t = −(1/w) ∑_e ± F_e x̂_e

    What leaves a control volume enters the next, so with walls the total of the
    field is constant to rounding.

    Algorithm:
        1. Find the value x̂_e that each face carries, with the scheme.
        2. Multiply it by the area flux F_e.
        3. On the boundary, take the transport of the tag's condition instead.
        4. Sum over the faces of each control volume and divide by its area.

    Args:
        field: x, one value per control volume.
        flux: F_e, the area flux through every face: at vertices from
            [`dual_flux_from_streamfunction`][meshax.dual_flux_from_streamfunction],
            at cells from
            [`area_flux_from_streamfunction`][meshax.area_flux_from_streamfunction].
        geometry: The geometry of the mesh.
        at: Where the field lives.
        scheme: The reconstruction.
        boundary: The condition of each boundary tag. A tag that is not named is
            a [`Wall`][meshax.Wall], and the flux through it is ignored.
        boundary_flux: At vertices only, the area flux U_e through the edges
            themselves, positive from c⁻ to c⁺; ``flux`` goes through the dual
            faces and says nothing about the boundary. Half goes to each end.

    Returns:
        The tendency, in the field's unit per second.

    Raises:
        BoundaryError: If a condition is on an unknown tag, or an open one at
            vertices has no ``boundary_flux``.
        MeshError: If an array has the wrong length.

    Examples:
        A closed basin keeps its total:

        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 1.0))
        >>> geometry = mx.plane_geometry(mesh)
        >>> rng = np.random.default_rng(0)
        >>> psi = rng.normal(size=mesh.n_vertices) * mesh.interior
        >>> flux = mx.dual_flux_from_streamfunction(psi, geometry)
        >>> tracer = rng.normal(size=mesh.n_vertices)
        >>> tendency = mx.advect(
        ...     tracer, flux, geometry, at="vertex", scheme=mx.Centred()
        ... )
        >>> bool(abs(mx.area_sum(tendency, geometry, at="vertex")) < 1e-12)
        True
    """
    mesh = geometry.mesh
    conditions = {} if boundary is None else dict(boundary)
    check_tags(mesh.topology, conditions)
    face_value = reconstruct(field, flux, geometry, at=at, scheme=scheme)
    # F_e x̂_e
    transport = flux * face_value
    if at == "vertex":
        # the dual faces are all inside the domain
        tendency = -divergence(transport, geometry, at=at)
        crossing = _vertex_boundary_outflow(field, boundary_flux, geometry, conditions)
        if crossing is None:
            return tendency
        return tendency - crossing / metric_like(geometry.vertex_area, field)
    if boundary_flux is not None:
        msg = "'boundary_flux' is for a field at vertices; at cells 'flux' has it"
        raise BoundaryError(msg)
    xp = namespace_of(field, flux)
    # +1 where the one cell of a boundary edge is c⁻, so that F_e points outward
    outward = xp.where(xp.asarray(mesh.edge_cells[:, 0] >= 0), 1.0, -1.0)
    outward = xp.asarray(outward, dtype=transport.dtype)
    volumes = control_volumes(geometry, at)
    through = boundary_transport(
        mesh.topology, conditions, outward * flux, field[..., volumes.minus]
    )
    on_boundary = xp.asarray(mesh.boundary_edges)
    transport = xp.where(on_boundary, outward * through, transport)
    return -divergence(transport, geometry, at=at)


def _vertex_boundary_outflow(
    field: Float[Array, "*batch vertex"],
    boundary_flux: Float[Array, "*batch edge"] | None,
    geometry: MeshGeometry,
    conditions: Mapping[str, EdgeCondition],
) -> Float[Array, "*batch vertex"] | None:
    """What leaves each dual cell through the boundary of the mesh, if any does.

    Raises:
        BoundaryError: If an open condition has no flux to act on.
    """
    mesh = geometry.mesh
    opened = [tag for tag, condition in conditions.items() if condition != Wall()]
    if not opened:
        return None
    if boundary_flux is None:
        msg = (
            f"the condition on {opened} needs 'boundary_flux': at vertices 'flux' "
            "goes through the dual faces only"
        )
        raise BoundaryError(msg)
    check_length(boundary_flux, mesh.n_edges, name="boundary_flux", dim="edge")
    xp = namespace_of(field, boundary_flux)
    outward = metric_like(np.where(mesh.edge_cells[:, 0] >= 0, 0.5, -0.5), field)
    # half of U_e leaves through the half edge at each end, with the value there
    half_flux = outward * boundary_flux
    volumes = control_volumes(geometry, "vertex")
    at_tail = boundary_transport(
        mesh.topology, conditions, half_flux, field[..., volumes.minus]
    )
    at_head = boundary_transport(
        mesh.topology, conditions, half_flux, field[..., volumes.plus]
    )
    is_tail = xp.asarray(volumes.sign > 0)
    is_head = xp.asarray(volumes.sign < 0)
    leaving = xp.where(is_tail, at_tail[..., volumes.faces], 0.0)
    leaving = leaving + xp.where(is_head, at_head[..., volumes.faces], 0.0)
    return einx.sum("... vertex [degree]", leaving)


def diffuse(
    field: Float[Array, "*batch volume"],
    geometry: MeshGeometry,
    *,
    at: Placement,
    diffusivity: Float[Array, "*#edge"] | float,
) -> Float[Array, "*batch volume"]:
    """The rate of change of a field that diffuses, ∇·(κ ∇x).

        at="vertex":  (1/w_v) ∑_{e∋v} κ_e (d_e/ℓ_e) (x_{v'} − x_v)
        at="cell":    (1/w_c) ∑_{e∈c} κ_e (ℓ_e/d_e) (x_{c'} − x_c)

    Nothing crosses the boundary, so the total of the field is constant. At
    vertices a negative cotangent weight on a *boundary* edge is taken as zero:
    a Delaunay mesh can have one where a cell is obtuse at the coast, and it
    would un-mix two neighbours along the coast.

    Args:
        field: x, one value per control volume.
        geometry: The geometry of the mesh, with
            [`VoronoiDual`][meshax.VoronoiDual] for a field at cells.
        at: Where the field lives.
        diffusivity: κ ≥ 0, a number or one value per edge, in m² s⁻¹.

    Returns:
        The tendency, in the field's unit per second.

    Raises:
        GeometryError: At cells, if the geometry has not the Voronoi dual.
        MeshError: If ``field`` has not one value per control volume.

    Examples:
        A bump comes down:

        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 1.0))
        >>> geometry = mx.plane_geometry(mesh)
        >>> bump = np.zeros(mesh.n_vertices)
        >>> bump[40] = 1.0
        >>> tendency = mx.diffuse(bump, geometry, at="vertex", diffusivity=2.0)
        >>> bool(tendency[40] < 0.0), bool(tendency.max() > 0.0)
        (True, True)
    """
    volumes = control_volumes(geometry, at)
    volumes.check(field)
    xp = namespace_of(field)
    if at == "vertex":
        weight = metric_like(geometry.edge_weight, field)
        unmixing = xp.asarray(geometry.mesh.boundary_edges) & (weight < 0.0)
        # d_e/ℓ_e, or 0 where it is negative along the coast
        conductance = xp.where(unmixing, 0.0, weight)
    else:
        check_orthogonal(geometry, name="diffuse")
        # ℓ_e/d_e
        conductance = metric_like(geometry.edge_length / geometry.dual_length, field)
    # κ_e (x_plus − x_minus) times the conductance, down the gradient
    kappa = metric_like(diffusivity, field)
    downgradient = -kappa * conductance * face_difference(field, volumes)
    return -divergence(downgradient, geometry, at=at)
