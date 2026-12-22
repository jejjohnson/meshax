"""The meshes the tests share: a small basin with islands, and two spheres."""

from __future__ import annotations

from collections.abc import Iterator

import jax
import numpy as np
import pytest
from geophysix.earth import sphere

import meshax as mx
from meshax import build


# Metres in a kilometre.
KM = 1.0e3

# The side of the basin.
SIDE = 320.0 * KM

# The centre and the radius of each island.
ISLANDS = np.array([[100.0, 100.0], [210.0, 220.0]]) * KM
RADII = np.array([28.0, 40.0]) * KM

UNIT_SPHERE = sphere(1.0)


def distance_to_land(points: np.ndarray) -> np.ndarray:
    """How far points are from the islands and the coast, negative on land."""
    to_islands = np.hypot(
        points[:, 0:1] - ISLANDS[:, 0], points[:, 1:2] - ISLANDS[:, 1]
    )
    to_islands = to_islands - RADII
    to_coast = np.concatenate([points - 10.0 * KM, SIDE - 10.0 * KM - points], axis=1)
    return np.concatenate([to_islands, to_coast], axis=1).min(axis=1)


@pytest.fixture(autouse=True)
def _x64() -> Iterator[None]:
    """Double precision, so that a comparison can be made to rounding."""
    # not `jax.enable_x64()`, which the thread of a host callback does not see
    before = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


@pytest.fixture(scope="session")
def covering() -> mx.TriMesh:
    """A graded mesh over sea and land, 8 km near the coast and 16 km offshore."""
    spacing = build.Graded(
        8.0 * KM, 16.0 * KM, band=25.0 * KM, distance=distance_to_land
    )
    return build.triangulate(build.lattice((0.0, 0.0, SIDE, SIDE), spacing))


@pytest.fixture(scope="session")
def basin(covering: mx.TriMesh) -> mx.TriMesh:
    """The sea of `covering`: one basin with two islands, all tagged "coast"."""
    sea = distance_to_land(mx.cell_centroids(covering)) > 0.0
    return mx.clean(mx.select_cells(covering, sea, boundary_tag="coast"))


@pytest.fixture(scope="session")
def basin_geometry(basin: mx.TriMesh) -> mx.MeshGeometry:
    """The geometry of `basin`, with the median dual."""
    return mx.plane_geometry(basin)


@pytest.fixture(scope="session")
def acute_geometry() -> mx.MeshGeometry:
    """An acute mesh with no symmetry, with the Voronoi dual."""
    points = build.lattice((0.0, 0.0, 8.0, 8.0), 1.0)
    mesh = build.triangulate(points)
    # a shear and a stretch keep every cell of the lattice acute, off the hull
    x, y = np.unstack(mesh.vertices, axis=1)
    sheared = np.stack([x + 0.1 * y, 1.05 * y], axis=1)
    corners = sheared[mesh.cell_vertices]
    sides = np.roll(corners, -1, axis=1) - corners
    back = -np.roll(sides, 1, axis=1)
    acute = ((sides * back).sum(axis=2) > 0.0).all(axis=1)
    cut = mx.select_cells(mx.from_triangles(sheared, mesh.cell_vertices), acute)
    return mx.plane_geometry(cut, dual=mx.VoronoiDual())


@pytest.fixture(scope="session")
def sphere_geometries() -> dict[int, mx.MeshGeometry]:
    """The unit sphere at levels 2 to 4, with the Voronoi dual."""
    return {
        level: mx.sphere_geometry(
            mx.icosphere(level, earth=UNIT_SPHERE),
            earth=UNIT_SPHERE,
            dual=mx.VoronoiDual(),
        )
        for level in (2, 3, 4)
    }
