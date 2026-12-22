"""Triangle meshes, and conservative finite-volume operators on them."""

from __future__ import annotations

from meshax import build
from meshax._src.boundary import (
    Dirichlet,
    EdgeCondition,
    Outflow,
    Wall,
)
from meshax._src.geometry import (
    DualRule,
    MedianDual,
    MeshGeometry,
    MeshQuality,
    VoronoiDual,
    plane_geometry,
    quality,
    sphere_geometry,
)
from meshax._src.mask import (
    boundary_loops,
    clean,
    select_cells,
    tag_edges,
)
from meshax._src.mesh import (
    TriMesh,
    cell_centroids,
    from_triangles,
    icosphere,
)
from meshax._src.operators import (
    area_flux_from_streamfunction,
    area_mean,
    area_sum,
    cell_gradient,
    courant_number,
    curl,
    divergence,
    dual_flux_from_streamfunction,
    gradient,
    laplacian,
    stiffness_apply,
)
from meshax._src.schemes import (
    BarthJespersen,
    Centred,
    GradientRule,
    GreenGauss,
    LeastSquares,
    Limiter,
    Muscl,
    Reconstruction,
    Unlimited,
    Upwind,
    Venkatakrishnan,
    advect,
    diffuse,
    reconstruct,
)
from meshax.exceptions import (
    BoundaryError,
    GeometryError,
    MeshaxError,
    MeshError,
    MissingExtraError,
    SolverError,
)


__version__ = "0.0.0"

__all__ = [
    "BarthJespersen",
    "BoundaryError",
    "Centred",
    "Dirichlet",
    "DualRule",
    "EdgeCondition",
    "GeometryError",
    "GradientRule",
    "GreenGauss",
    "LeastSquares",
    "Limiter",
    "MedianDual",
    "MeshError",
    "MeshGeometry",
    "MeshQuality",
    "MeshaxError",
    "MissingExtraError",
    "Muscl",
    "Outflow",
    "Reconstruction",
    "SolverError",
    "TriMesh",
    "Unlimited",
    "Upwind",
    "Venkatakrishnan",
    "VoronoiDual",
    "Wall",
    "__version__",
    "advect",
    "area_flux_from_streamfunction",
    "area_mean",
    "area_sum",
    "boundary_loops",
    "build",
    "cell_centroids",
    "cell_gradient",
    "clean",
    "courant_number",
    "curl",
    "diffuse",
    "divergence",
    "dual_flux_from_streamfunction",
    "from_triangles",
    "gradient",
    "icosphere",
    "laplacian",
    "plane_geometry",
    "quality",
    "reconstruct",
    "select_cells",
    "sphere_geometry",
    "stiffness_apply",
    "tag_edges",
]
