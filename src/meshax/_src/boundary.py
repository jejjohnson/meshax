"""What crosses a tagged boundary edge: the conditions a tag can be given."""

from __future__ import annotations

import abc
import dataclasses
from collections.abc import Mapping

from jaxtyping import Float
from pipekit_array.arrays import namespace_of, register_record

from meshax._src._arrays import Array, metric_like
from meshax._src.topology import Topology
from meshax.exceptions import BoundaryError


__all__ = [
    "Dirichlet",
    "EdgeCondition",
    "Outflow",
    "Wall",
    "boundary_transport",
    "check_tags",
]


class EdgeCondition(abc.ABC):
    """The condition on the boundary edges of one tag.

    A subclass is a frozen dataclass. A tag with no condition is a
    [`Wall`][meshax.Wall].
    """

    @abc.abstractmethod
    def transport(
        self,
        outward_flux: Float[Array, "*batch edge"],
        inside_value: Float[Array, "*batch edge"],
    ) -> Float[Array, "*batch edge"]:
        """How much of a field leaves the domain through each edge.

        Args:
            outward_flux: The area flux out of the domain, negative where it
                enters.
            inside_value: The field in the control volume next to the edge.

        Returns:
            The outward transport of the field.
        """


@dataclasses.dataclass(frozen=True)
class Wall(EdgeCondition):
    """Nothing crosses: the coast, and the condition of a tag that has none.

    For an elliptic problem it is the natural condition, no normal gradient.

    Examples:
        >>> import numpy as np
        >>> from meshax import Wall
        >>> Wall().transport(np.array([3.0]), np.array([2.0])).tolist()
        [0.0]
    """

    def transport(
        self,
        outward_flux: Float[Array, "*batch edge"],
        inside_value: Float[Array, "*batch edge"],
    ) -> Float[Array, "*batch edge"]:
        """Zero."""
        return 0.0 * (outward_flux * inside_value)


@dataclasses.dataclass(frozen=True)
class Outflow(EdgeCondition):
    """The flow carries the value inside, in both directions: no gradient.

    Examples:
        >>> import numpy as np
        >>> from meshax import Outflow
        >>> Outflow().transport(
        ...     np.array([3.0, -3.0]), np.array([2.0, 2.0])
        ... ).tolist()
        [6.0, -6.0]
    """

    def transport(
        self,
        outward_flux: Float[Array, "*batch edge"],
        inside_value: Float[Array, "*batch edge"],
    ) -> Float[Array, "*batch edge"]:
        """U x_inside."""
        return outward_flux * inside_value


@dataclasses.dataclass(frozen=True)
class Dirichlet(EdgeCondition):
    """A known value outside: the flow carries it in, and the inside value out.

    For an elliptic problem it is the value of the unknown on the boundary.

    Attributes:
        value: The value. A number, or for a transport one value per edge of the
            mesh, and for an elliptic problem one value per vertex; only those
            of the tag are read.

    Examples:
        >>> import numpy as np
        >>> from meshax import Dirichlet
        >>> sea = Dirichlet(5.0)
        >>> sea.transport(np.array([3.0, -3.0]), np.array([2.0, 2.0])).tolist()
        [6.0, -15.0]
    """

    value: Float[Array, "*#edge"] | float

    def transport(
        self,
        outward_flux: Float[Array, "*batch edge"],
        inside_value: Float[Array, "*batch edge"],
    ) -> Float[Array, "*batch edge"]:
        """max(U, 0) x_inside + min(U, 0) x_outside."""
        outside_value = metric_like(self.value, inside_value)
        xp = namespace_of(outward_flux, inside_value, outside_value)
        upwind_value = xp.where(outward_flux > 0.0, inside_value, outside_value)
        return outward_flux * upwind_value


register_record(Dirichlet)


def check_tags(topology: Topology, boundary: Mapping[str, EdgeCondition]) -> None:
    """Raise unless every condition is one, on a tag that the mesh has.

    Raises:
        BoundaryError: Otherwise.
    """
    for tag, condition in boundary.items():
        if tag not in topology.tag_names:
            known = list(topology.tag_names)
            msg = f"the mesh has no tag {tag!r}; its tags are {known}"
            raise BoundaryError(msg)
        if not isinstance(condition, EdgeCondition):
            msg = (
                f"the condition of {tag!r} must be an EdgeCondition, got {condition!r}"
            )
            raise BoundaryError(msg)


def boundary_transport(
    topology: Topology,
    boundary: Mapping[str, EdgeCondition],
    outward_flux: Float[Array, "*batch edge"],
    inside_value: Float[Array, "*batch edge"],
) -> Float[Array, "*batch edge"]:
    """The outward transport through every edge: zero inside and at a wall."""
    xp = namespace_of(outward_flux, inside_value)
    transport = xp.zeros_like(outward_flux * inside_value)
    for tag, condition in boundary.items():
        carried = condition.transport(outward_flux, inside_value)
        # the value of a condition may be traced where the field is not
        xp = namespace_of(transport, carried)
        tagged = xp.asarray(topology.tagged(tag))
        transport = xp.where(tagged, carried, transport)
    return transport
