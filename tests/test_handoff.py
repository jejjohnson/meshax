"""The Core libraries take a mesh as two arrays, and agree with its operators."""

from __future__ import annotations

import kernellib as kl
import numpy as np
import pytest
from functax import geometry as fx_geometry

import meshax as mx
from meshax import solvers


pytestmark = pytest.mark.integration


def as_dense(rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> np.ndarray:
    """A matrix from its entries, repeated ones added up."""
    size = int(max(rows.max(), cols.max())) + 1
    matrix = np.zeros((size, size))
    np.add.at(matrix, (np.asarray(rows), np.asarray(cols)), np.asarray(values))
    return matrix


def test_functax_p1_matrices(basin_geometry: mx.MeshGeometry) -> None:
    mesh = basin_geometry.mesh
    mass, rows, cols, values = fx_geometry.p1_matrices(
        mesh.vertices, mesh.cell_vertices
    )
    # the median dual is the lumped mass of linear finite elements
    np.testing.assert_allclose(basin_geometry.vertex_area, mass, rtol=1e-12)
    theirs = as_dense(rows, cols, values)
    ours = mx.stiffness_apply(np.eye(mesh.n_vertices), basin_geometry)
    np.testing.assert_allclose(ours, theirs, atol=1e-12)


def test_functax_p1_matrices_on_a_sphere(
    sphere_geometries: dict[int, mx.MeshGeometry],
) -> None:
    geometry = sphere_geometries[2]
    mesh = geometry.mesh
    _, rows, cols, values = fx_geometry.p1_matrices(mesh.vertices, mesh.cell_vertices)
    ours = mx.stiffness_apply(np.eye(mesh.n_vertices), geometry)
    np.testing.assert_allclose(ours, as_dense(rows, cols, values), atol=1e-12)


def test_kernellib_fem_matrices(basin_geometry: mx.MeshGeometry) -> None:
    mesh = basin_geometry.mesh
    mass, stiffness = kl.mesh_fem_matrices(mesh.vertices, mesh.cell_vertices)
    field = np.random.default_rng(0).normal(size=mesh.n_vertices)
    np.testing.assert_allclose(
        mass.mv(field), basin_geometry.vertex_area * field, rtol=1e-12
    )
    ours = solvers.stiffness_operator(basin_geometry).matrix.mv(field)
    np.testing.assert_allclose(stiffness.mv(field), ours, atol=1e-11)
