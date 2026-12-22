"""The array type of the annotations, and the checks every operator shares."""

from __future__ import annotations

from typing import Any, Literal

import einx
from jaxtyping import Float
from pipekit_array.arrays import as_inexact, constants_like, namespace_of

from meshax.exceptions import MeshError


__all__ = [
    "Array",
    "Placement",
    "check_length",
    "check_placement",
    "metric_like",
    "unit",
]


# A field is an array of any library that pipekit_array.arrays knows.
type Array = Any

# Where a scalar field lives, and so which control volumes a flux connects.
type Placement = Literal["cell", "vertex"]


def check_placement(at: str) -> None:
    """Raise unless ``at`` names a placement.

    Raises:
        MeshError: If it is neither "cell" nor "vertex".
    """
    if at not in ("cell", "vertex"):
        msg = f"'at' must be 'cell' or 'vertex', got {at!r}"
        raise MeshError(msg)


def check_length(values: Array, size: int, *, name: str, dim: str) -> None:
    """Raise unless the last axis of ``values`` has one entry per element.

    Raises:
        MeshError: If the last axis has another length.
    """
    if values.ndim == 0 or values.shape[-1] != size:
        msg = (
            f"'{name}' needs {size} values on its last axis, one per {dim}, "
            f"got shape {tuple(values.shape)}"
        )
        raise MeshError(msg)


def metric_like(metric: Array, field: Array) -> Array:
    """A metric array in the library and the floating dtype of a field.

    The geometry is float64 on the host, so without the cast a float32 field
    would leave every operator in float64.
    """
    xp = namespace_of(field, metric)
    return constants_like(metric, as_inexact(field), xp)


def unit(vectors: Float[Array, "n dim"]) -> Float[Array, "n dim"]:
    """Each vector divided by its length."""
    xp = namespace_of(vectors)
    length = xp.sqrt(einx.sum("n [dim]", vectors**2))
    return einx.divide("n dim, n -> n dim", vectors, length)
