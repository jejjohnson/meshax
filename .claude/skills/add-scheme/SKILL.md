---
name: add-scheme
description: Add a transport scheme to meshax — a Reconstruction, GradientRule, Limiter, EdgeCondition or DualRule subclass, a frozen dataclass with finite gradients, its exports, API page and tests. Use when asked to add a face value, a gradient reconstruction, a limiter, a boundary condition or a kind of dual cell.
---

# Add a scheme

1. **Pick the base**: `Reconstruction.face_value` (the value at a face), `GradientRule.__call__` (one vector per volume), `Limiter.factor` (a factor per face of a volume), `EdgeCondition.transport` in `boundary.py`, or `DualRule` in `geometry.py`.
2. **Write a frozen dataclass** with the parameters as fields, beside its siblings. Validate them in `__post_init__`.
3. **Leave the boundary alone** in a reconstruction: `advect` replaces the transport there.
4. **Keep gradients finite**: replace the denominator before dividing, not the result after.
5. **Docstring**: the equation, the order, when to use it, an example with numbers and the paper.
6. **Export** it, add it to `docs/api/schemes.md` (or `geometry.md`), `docs/api/index.md` and the table in `docs/guide/quickstart.md`; run `uv run poe capabilities`.
7. **Test** in `tests/test_schemes.py` by adding it to the parametrised lists: linear exactness (or first order), the total kept, no new extremum for a limiter at cells, `jax.grad` against a centred difference, NumPy against JAX.
8. Follow the `pre-pr-check` skill.
