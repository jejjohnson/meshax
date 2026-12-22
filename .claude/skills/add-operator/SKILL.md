---
name: add-operator
description: Add a finite-volume operator to meshax — one function over ControlVolumes with an `at` argument, on NumPy and JAX, conservative by construction, with its exports, API page and tests. Use when asked to add a divergence, gradient, flux, average, diagnostic or any other discrete operation on a mesh.
---

# Add an operator

1. **Search first**: `docs/api/capabilities.md`, then the "Reuse before you write" table in `.claude/rules/code.md`.
2. **Write the equation** with its sign, at vertices and at cells. If it holds at one place only, or needs an orthogonal dual, say so in the docstring and call `check_orthogonal`.
3. **Write one function** in `src/meshax/_src/operators.py`: `name(field, geometry, *, at)`. Take `control_volumes(geometry, at)`, call `volumes.check(field)`, form one value per face and return `volumes.outflow(...)` or `divergence(...)`. Move geometry to the field's backend with `metric_like`.
4. **Docstring**: summary, Unicode equation, `Args:`, `Returns:`, `Raises:`, and an example small enough to check by hand.
5. **Export** it from `src/meshax/__init__.py`, add a `:::` line to `docs/api/operators.md` and its name to the table in `docs/api/index.md`, then run `uv run poe capabilities`.
6. **Test** in `tests/test_operators.py`: exact on the field it should be exact on, zero area sum in a closed basin, order of convergence on `sphere_geometries`, NumPy against `jax.jit`, float32 kept, and a mesh of one triangle.
7. Follow the `pre-pr-check` skill.
