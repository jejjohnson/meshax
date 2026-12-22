"""The hierarchy: every error is a `MeshaxError` and its standard-library base."""

from __future__ import annotations

import subprocess
import sys

import pytest

import meshax as mx


@pytest.mark.parametrize(
    ("error", "base"),
    [
        (mx.BoundaryError, ValueError),
        (mx.GeometryError, ValueError),
        (mx.MeshError, ValueError),
        (mx.MissingExtraError, ImportError),
        (mx.SolverError, ValueError),
    ],
)
def test_hierarchy(error: type[Exception], base: type[Exception]) -> None:
    assert issubclass(error, mx.MeshaxError)
    assert issubclass(error, base)


def test_the_base_install_needs_neither_jax_nor_scipy() -> None:
    """The operators run on NumPy, and what needs more says which extra."""
    script = """
import sys
for name in ("jax", "equinox", "lineax", "gaussx_linalg", "functax", "scipy"):
    sys.modules[name] = None
import numpy as np
import meshax as mx
square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
mesh = mx.from_triangles(square, np.array([[0, 1, 2], [0, 2, 3]]))
geometry = mx.plane_geometry(mesh)
flux = mx.dual_flux_from_streamfunction(square[:, 0], geometry)
mx.advect(square[:, 1], flux, geometry, at="vertex", scheme=mx.Muscl())
for call in (
    lambda: mx.icosphere(1),
    lambda: mx.build.triangulate(square),
    lambda: __import__("meshax.solvers"),
):
    try:
        call()
    except mx.MissingExtraError as err:
        print(err)
"""
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("install 'meshax[") == 3
