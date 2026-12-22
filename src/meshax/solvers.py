"""Elliptic problems with boundary tags: from potential vorticity to a streamfunction.

It needs JAX, gaussx and lineax: install ``meshax[jax]``.
"""

from __future__ import annotations

from meshax.exceptions import MissingExtraError


try:
    from meshax._src.solvers import (
        EllipticOperator,
        HostLU,
        helmholtz_operator,
        solve_helmholtz,
        solve_poisson,
        stiffness_operator,
    )
except ImportError as err:
    msg = "meshax.solvers needs JAX, gaussx and lineax: install 'meshax[jax]'"
    raise MissingExtraError(msg) from err


__all__ = [
    "EllipticOperator",
    "HostLU",
    "helmholtz_operator",
    "solve_helmholtz",
    "solve_poisson",
    "stiffness_operator",
]
