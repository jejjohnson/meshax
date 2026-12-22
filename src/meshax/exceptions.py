"""Exception hierarchy for `meshax`.

Every error raised by this package derives from
[`MeshaxError`][meshax.MeshaxError], so a caller can trap the whole
package with a single ``except`` clause while still being able to discriminate
between failure modes when it matters.

The concrete errors also inherit from the closest standard-library exception,
so code written against the standard library keeps working without importing
anything from this package.
"""

from __future__ import annotations


__all__ = [
    "BoundaryError",
    "GeometryError",
    "MeshError",
    "MeshaxError",
    "MissingExtraError",
    "SolverError",
]


class MeshaxError(Exception):
    """Base class for every exception raised by ``meshax``.

    Examples:
        >>> from meshax import MeshaxError, MeshError
        >>> issubclass(MeshError, MeshaxError)
        True
    """


class MeshError(MeshaxError, ValueError):
    """The triangles do not form a valid mesh, or a table has the wrong shape.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> try:
        ...     mx.from_triangles(np.zeros((3, 2)), np.array([[0, 1, 3]]))
        ... except mx.MeshError as err:
        ...     print(err)
        'triangles' indices must lie in [0, 2], got [0, 3]
    """


class GeometryError(MeshaxError, ValueError):
    """A size or an angle of the mesh rules out what was asked of it.

    A degenerate triangle, a Voronoi dual on a mesh with an obtuse triangle, or
    vertices that are not on the sphere they are measured on.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> flat = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        >>> try:
        ...     mx.plane_geometry(mx.from_triangles(flat, np.array([[0, 1, 2]])))
        ... except mx.GeometryError as err:
        ...     print(err)
        1 cell(s) have zero area, e.g. index 0
    """


class BoundaryError(MeshaxError, ValueError):
    """A boundary condition names an unknown tag, or does not fit the operator.

    Examples:
        >>> from meshax import BoundaryError
        >>> issubclass(BoundaryError, ValueError)
        True
    """


class SolverError(MeshaxError, ValueError):
    """An elliptic problem has no unique solution, or a solver cannot take it.

    Examples:
        >>> from meshax import SolverError
        >>> issubclass(SolverError, ValueError)
        True
    """


class MissingExtraError(MeshaxError, ImportError):
    """A name needs an optional dependency that is not installed.

    Examples:
        >>> from meshax import MissingExtraError
        >>> issubclass(MissingExtraError, ImportError)
        True
    """
