"""The stiffness and Helmholtz operators with their boundary tags, and the solves.

It needs the ``jax`` extra: the matrices are gaussx's, and so are the solvers.
"""

from __future__ import annotations

import collections
import hashlib
from collections.abc import Mapping
from typing import Any

import equinox as eqx
import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, ArrayLike, Float, Int
from pipekit_array.arrays import concrete

from meshax._src._arrays import check_length, metric_like
from meshax._src.boundary import Dirichlet, EdgeCondition, Wall, check_tags
from meshax._src.geometry import MeshGeometry
from meshax._src.operators import stiffness_apply
from meshax._src.topology import connected_components
from meshax.exceptions import BoundaryError, MissingExtraError, SolverError


__all__ = [
    "EllipticOperator",
    "HostLU",
    "helmholtz_operator",
    "solve_helmholtz",
    "solve_poisson",
    "stiffness_operator",
]


class EllipticOperator(eqx.Module):
    """The matrix G + W k² on the vertices whose value is not given.

    Split the vertices into the free ones, f, and the ones on a boundary with a
    given value, d. The problem (G + W k²) ψ = b, with ψ_d given, is

        A ψ_f = b_f − G_fd ψ_d,   A = G_ff + W_ff k²

    Build one with [`helmholtz_operator`][meshax.solvers.helmholtz_operator] or
    [`stiffness_operator`][meshax.solvers.stiffness_operator].

    Attributes:
        matrix: A, a sparse symmetric positive (semi-)definite operator.
        free: The indices f of the free vertices.
        boundary_value: ψ_d at the vertices d, and 0 at the free ones.
        lift: −G_fd ψ_d, what the given values add to the right-hand side.
        is_definite: Whether A has an inverse: a value is given somewhere, or
            k² is not known to be zero.
        has_shift: Whether k² is there at all.
    """

    matrix: gl.SparseOperator
    free: Int[Array, " free"]
    boundary_value: Float[Array, " vertex"]
    lift: Float[Array, " free"]
    is_definite: bool = eqx.field(static=True)
    has_shift: bool = eqx.field(static=True)


def _given_values(
    geometry: MeshGeometry, boundary: Mapping[str, EdgeCondition]
) -> tuple[np.ndarray, Float[Array, " vertex"]]:
    """Which vertices have a given value, and the values, 0 at the others.

    Where two tags meet the last one named wins.

    Raises:
        BoundaryError: If a condition is not a `Wall` or a `Dirichlet`.
    """
    mesh = geometry.mesh
    given = np.zeros(mesh.n_vertices, dtype=bool)
    values = jnp.zeros(mesh.n_vertices, dtype=jnp.asarray(geometry.edge_weight).dtype)
    for tag, condition in boundary.items():
        if isinstance(condition, Wall):
            # no normal gradient: the natural condition of the weak form
            continue
        if not isinstance(condition, Dirichlet):
            msg = f"{tag!r} needs a Wall or a Dirichlet here, got {condition!r}"
            raise BoundaryError(msg)
        ends = np.unique(mesh.edge_vertices[mesh.tagged(tag)])
        on_tag = np.zeros(mesh.n_vertices, dtype=bool)
        on_tag[ends] = True
        given |= on_tag
        values = jnp.where(on_tag, metric_like(condition.value, values), values)
    return given, values


def helmholtz_operator(
    geometry: MeshGeometry,
    *,
    shift: Float[ArrayLike, "*#vertex"],
    boundary: Mapping[str, EdgeCondition] | None = None,
) -> EllipticOperator:
    """The operator −∇² + k² in its weak form, with the conditions of the tags.

        A = G + diag(w_v k²_v)

    With k² = 1 / L_d² it turns potential vorticity into a streamfunction, with
    L_d the deformation radius.

    Args:
        geometry: The geometry of the mesh.
        shift: k² ≥ 0, a number or one value per vertex, in m⁻².
        boundary: The condition of each boundary tag:
            [`Dirichlet`][meshax.Dirichlet] gives the value of the unknown at the
            vertices of the tag, and [`Wall`][meshax.Wall], also that of a tag
            that is not named, lets no gradient through.

    Returns:
        The operator, for [`solve_helmholtz`][meshax.solvers.solve_helmholtz].

    Raises:
        BoundaryError: If a tag is unknown, or its condition is another one.
        SolverError: If ``shift`` is negative, or no vertex is free.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build, solvers
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 1.0))
        >>> geometry = mx.plane_geometry(mesh)
        >>> operator = solvers.helmholtz_operator(
        ...     geometry, shift=0.25, boundary={"boundary": mx.Dirichlet(0.0)}
        ... )
        >>> operator.matrix.in_size() == int(mesh.interior.sum())
        True
    """
    mesh = geometry.mesh
    conditions = {} if boundary is None else dict(boundary)
    check_tags(mesh.topology, conditions)
    # None under jit or grad, where a value cannot be read
    known_shift = concrete(shift)
    if known_shift is not None and np.any(known_shift < 0.0):
        msg = "'shift' must be ≥ 0"
        raise SolverError(msg)
    given, boundary_value = _given_values(geometry, conditions)
    free = np.flatnonzero(~given)
    if free.size == 0:
        msg = "every vertex is on a boundary with a given value"
        raise SolverError(msg)

    # --- [G]_{tail,head} = −d_e/ℓ_e, and the diagonal that makes a row sum to 0 ---
    tail, head = np.unstack(mesh.edge_vertices, axis=1)
    weight = jnp.asarray(geometry.edge_weight)
    diagonal = jnp.zeros(mesh.n_vertices, dtype=weight.dtype)
    diagonal = diagonal.at[tail].add(weight).at[head].add(weight)
    # A = G + diag(w_v k²_v)
    diagonal = diagonal + jnp.asarray(geometry.vertex_area) * shift

    # --- the free block, each pair of vertices once ---
    row_of = np.full(mesh.n_vertices, -1)
    row_of[free] = np.arange(free.size)
    is_free = np.flatnonzero(~given[tail] & ~given[head])
    matrix = gl.SparseOperator.from_coo(
        np.concatenate([row_of[head[is_free]], np.arange(free.size)]),
        np.concatenate([row_of[tail[is_free]], np.arange(free.size)]),
        jnp.concatenate([-weight[is_free], diagonal[free]]),
        (free.size, free.size),
        symmetric=True,
        tags=lx.positive_semidefinite_tag,
    )
    # −G_fd ψ_d, with ψ_d = 0 at the free vertices
    lift = -stiffness_apply(boundary_value, geometry)
    known_zero = known_shift is not None and not np.any(known_shift)
    # a basin with no given value and no shift has a constant in its null space
    basin = connected_components(mesh.n_vertices, mesh.edge_vertices)
    settled = given.copy()
    if known_shift is None:
        # traced, so taken as positive
        settled[:] = True
    else:
        settled |= np.broadcast_to(known_shift > 0.0, settled.shape)
    every_basin = np.unique(basin[settled]).size == np.unique(basin).size
    return EllipticOperator(
        matrix=matrix,
        free=jnp.asarray(free),
        boundary_value=boundary_value,
        lift=lift[free],
        is_definite=every_basin,
        has_shift=not known_zero,
    )


def stiffness_operator(
    geometry: MeshGeometry, *, boundary: Mapping[str, EdgeCondition] | None = None
) -> EllipticOperator:
    """The operator −∇² in its weak form, with the conditions of the tags.

        G = B_evᵀ diag(d_e/ℓ_e) B_ev

    Without a [`Dirichlet`][meshax.Dirichlet] condition it is the stiffness
    matrix on every vertex, which has the constants in its null space.

    Args:
        geometry: The geometry of the mesh.
        boundary: As in [`helmholtz_operator`][meshax.solvers.helmholtz_operator].

    Returns:
        The operator, for [`solve_poisson`][meshax.solvers.solve_poisson].

    Raises:
        BoundaryError: If a tag is unknown, or its condition is another one.
        SolverError: If no vertex is free.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build, solvers
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 1.0))
        >>> stiffness = solvers.stiffness_operator(mx.plane_geometry(mesh))
        >>> row_sum = stiffness.matrix.mv(np.ones(mesh.n_vertices))
        >>> bool(np.allclose(row_sum, 0.0, atol=1e-5))
        True
    """
    return helmholtz_operator(geometry, shift=0.0, boundary=boundary)


# The factors that `HostLU` keeps, the most recently used last.
_FACTORS: collections.OrderedDict[bytes, Any] = collections.OrderedDict()
_MAX_FACTORS = 8


def _host_factor(pattern: gl.SparsityPattern, values: np.ndarray) -> Any:
    """SciPy's sparse LU of a symmetric matrix, kept for the next call."""
    from scipy.sparse import csc_matrix
    from scipy.sparse.linalg import splu

    values = np.asarray(values, dtype=np.float64)
    key = hashlib.blake2b(pattern.digest.encode() + values.tobytes()).digest()
    if key in _FACTORS:
        _FACTORS.move_to_end(key)
        return _FACTORS[key]
    rows = np.asarray(pattern.rows)
    cols = np.asarray(pattern.cols)
    # the pattern has each pair of vertices once
    below = rows != cols
    full_values = np.concatenate([values, values[below]])
    full_rows = np.concatenate([rows, cols[below]])
    full_cols = np.concatenate([cols, rows[below]])
    matrix = csc_matrix((full_values, (full_rows, full_cols)), shape=pattern.shape)
    # the matrix is positive definite, so it needs no pivoting
    factor = splu(
        matrix,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    _FACTORS[key] = factor
    if len(_FACTORS) > _MAX_FACTORS:
        _FACTORS.popitem(last=False)
    return factor


class HostLU(gl.AbstractSolveStrategy):
    """An exact solve on the CPU, by SciPy's sparse LU behind a callback.

    On a fixed matrix it is the fastest choice on a CPU: the factor is made once
    and kept, and each solve is two triangular ones. It works under ``jit``,
    ``grad`` and ``vmap`` (one vector at a time), but it leaves the accelerator
    at every call. It needs the ``scipy`` extra.

    Examples:
        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build, solvers
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 1.0))
        >>> operator = solvers.helmholtz_operator(
        ...     mx.plane_geometry(mesh), shift=0.25
        ... )
        >>> source = np.random.default_rng(0).normal(size=mesh.n_vertices)
        >>> exact = solvers.solve_helmholtz(
        ...     operator, source, solver=solvers.HostLU()
        ... )
        >>> bool(np.allclose(operator.matrix.mv(exact), source, atol=1e-4))
        True
    """

    def solve(
        self, operator: lx.AbstractLinearOperator, vector: Float[Array, " free"]
    ) -> Float[Array, " free"]:
        """Solve A x = b for a symmetric positive-definite sparse A.

        Args:
            operator: A, a symmetric gaussx ``SparseOperator``.
            vector: b.

        Returns:
            x, in the dtype of b.

        Raises:
            MissingExtraError: If SciPy is not installed.
            SolverError: If ``operator`` is not a symmetric sparse operator.
        """
        try:
            import scipy.sparse.linalg  # noqa: F401
        except ImportError as err:
            msg = "HostLU needs SciPy: install 'meshax[scipy]'"
            raise MissingExtraError(msg) from err
        if not isinstance(operator, gl.SparseOperator) or not lx.is_symmetric(operator):
            msg = "HostLU needs a symmetric SparseOperator"
            raise SolverError(msg)
        pattern = operator.pattern
        dtype = vector.dtype

        def on_host(values: np.ndarray, right_side: np.ndarray) -> np.ndarray:
            factor = _host_factor(pattern, np.asarray(values))
            exact = factor.solve(np.asarray(right_side, dtype=np.float64))
            return exact.astype(dtype)

        def solve(_: Any, right_side: Float[Array, " free"]) -> Float[Array, " free"]:
            return jax.pure_callback(
                on_host,
                jax.ShapeDtypeStruct(right_side.shape, dtype),
                operator.values,
                right_side,
                vmap_method="sequential",
            )

        # differentiates A x = b itself, with the same solve for the adjoint
        return jax.lax.custom_linear_solve(operator.mv, vector, solve, symmetric=True)


def _default_solver(dtype: np.dtype) -> gl.CGSolver:
    """Conjugate gradients close to the rounding of the dtype."""
    tolerance = 1e-12 if dtype == np.float64 else 1e-6
    return gl.CGSolver(
        rtol=tolerance,
        atol=tolerance,
        max_steps=20_000,
        preconditioner=gl.JacobiPreconditioner(),
    )


def solve_helmholtz(
    operator: EllipticOperator,
    integrated_source: Float[ArrayLike, "*batch vertex"],
    *,
    solver: gl.AbstractSolveStrategy | None = None,
) -> Float[Array, "*batch vertex"]:
    """Solve (G + W k²) ψ = b, with ψ given on the Dirichlet tags.

    The right-hand side is integrated over the dual cells. For the potential
    vorticity equation ∇²ψ − ψ/L_d² = q it is b = −w_v q_v.

    A derivative is taken of the solution and not of the iterations: reverse
    mode costs one more solve with the same matrix.

    Algorithm:
        1. Take b at the free vertices and add the lift −G_fd ψ_d.
        2. Divide by the largest entry, so that a tolerance has no unit. The
           adjoint does the same with its own right-hand side.
        3. Solve A ψ_f = b_f, for each batch entry.
        4. Put ψ_f and the given values together.

    Args:
        operator: The operator, from
            [`helmholtz_operator`][meshax.solvers.helmholtz_operator].
        integrated_source: b_v = w_v × the source, in the unit of ψ.
        solver: Any gaussx solver. The default is conjugate gradients with a
            Jacobi preconditioner, to 10⁻¹² in float64, which runs on any device.
            On a CPU [`HostLU`][meshax.solvers.HostLU] is many times faster.

    Returns:
        ψ_v at every vertex.

    Raises:
        MeshError: If ``integrated_source`` has not one value per vertex.
        SolverError: If the problem has no unique solution: a basin has k² = 0
            and no given value.

    Examples:
        From a streamfunction to its potential vorticity and back:

        >>> import jax
        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build, solvers
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 1.0))
        >>> geometry = mx.plane_geometry(mesh)
        >>> psi = np.random.default_rng(0).normal(size=mesh.n_vertices)
        >>> psi = psi * mesh.interior
        >>> source = mx.stiffness_apply(psi, geometry)
        >>> source = source + 0.25 * geometry.vertex_area * psi
        >>> operator = solvers.helmholtz_operator(
        ...     geometry, shift=0.25, boundary={"boundary": mx.Dirichlet(0.0)}
        ... )
        >>> found = solvers.solve_helmholtz(operator, source)
        >>> bool(np.allclose(found, psi, atol=1e-4))
        True
    """
    n_vertices = operator.boundary_value.shape[0]
    source = jnp.asarray(integrated_source)
    check_length(source, n_vertices, name="integrated_source", dim="vertex")
    if not operator.is_definite:
        msg = (
            "ψ is known up to a constant only: give a Dirichlet condition to a "
            "boundary tag, or a shift > 0"
        )
        raise SolverError(msg)
    # b_f − G_fd ψ_d
    right_side = source[..., operator.free] + operator.lift

    def solve_one(vector: Float[Array, " free"]) -> Float[Array, " free"]:
        chosen = _default_solver(vector.dtype) if solver is None else solver

        def scaled_solve(_: Any, right: Float[Array, " free"]) -> Any:
            largest = jnp.max(jnp.abs(right))
            scale = jnp.where(largest > 0.0, largest, 1.0)
            return scale * gl.linear_solve(
                operator.matrix, right / scale, solver=chosen
            )

        # the adjoint goes through scaled_solve too, with a scale of its own:
        # a small cotangent would otherwise pass the tolerance unsolved
        return jax.lax.custom_linear_solve(
            operator.matrix.mv, vector, scaled_solve, symmetric=True
        )

    free_value = jnp.vectorize(solve_one, signature="(free)->(free)")(right_side)
    given = jnp.broadcast_to(operator.boundary_value, source.shape)
    return given.astype(free_value.dtype).at[..., operator.free].set(free_value)


def solve_poisson(
    operator: EllipticOperator,
    integrated_source: Float[ArrayLike, "*batch vertex"],
    *,
    solver: gl.AbstractSolveStrategy | None = None,
) -> Float[Array, "*batch vertex"]:
    """Solve G ψ = b, with ψ given on the Dirichlet tags.

    The right-hand side is integrated over the dual cells: for a relative
    vorticity ζ = ∇²ψ it is b = −w_v ζ_v.

    Args:
        operator: The operator, from
            [`stiffness_operator`][meshax.solvers.stiffness_operator], with a
            [`Dirichlet`][meshax.Dirichlet] condition on a tag at least.
        integrated_source: b_v = w_v × the source, in the unit of ψ.
        solver: As in [`solve_helmholtz`][meshax.solvers.solve_helmholtz].

    Returns:
        ψ_v at every vertex.

    Raises:
        MeshError: If ``integrated_source`` has not one value per vertex.
        SolverError: If the operator has a shift, or no value is given anywhere.

    Examples:
        With no source the solution interpolates the boundary; a linear one is
        found exactly:

        >>> import numpy as np
        >>> import meshax as mx
        >>> from meshax import build, solvers
        >>> mesh = build.triangulate(build.lattice((0.0, 0.0, 8.0, 8.0), 1.0))
        >>> eastward = mesh.vertices[:, 0]
        >>> stiffness = solvers.stiffness_operator(
        ...     mx.plane_geometry(mesh),
        ...     boundary={"boundary": mx.Dirichlet(eastward)},
        ... )
        >>> found = solvers.solve_poisson(stiffness, np.zeros(mesh.n_vertices))
        >>> bool(np.allclose(found, eastward, atol=1e-4))
        True
    """
    if operator.has_shift:
        msg = "the operator has a shift: use solve_helmholtz"
        raise SolverError(msg)
    return solve_helmholtz(operator, integrated_source, solver=solver)
