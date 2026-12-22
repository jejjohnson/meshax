"""Making a mesh on the host: lattices, Delaunay triangulation and smoothing.

`triangulate` needs SciPy: install ``meshax[scipy]``.
"""

from __future__ import annotations

from meshax._src.build import Graded, lattice, smooth, triangulate


__all__ = ["Graded", "lattice", "smooth", "triangulate"]
