# Building with agents

Coding agents re-implement what they cannot see: an edge table built with a dictionary, a cotangent formula with one sign wrong, a loop over triangles. Three things let them find meshax instead.

## The capability index

The [capability index](https://jejjohnson.github.io/meshax/reference/capabilities/) lists every public name with a one-line summary. It is generated from the code and checked by a test.

## The Claude Code plugin

The repository is a Claude Code plugin marketplace. In any project:

```text
/plugin marketplace add jejjohnson/meshax
/plugin install meshax@meshax
```

It adds a skill, **`discretise-with-meshax`**, that loads when a task needs a triangle mesh or an operator on one, and a read-only reviewer, **`meshax-reuse-reviewer`**, that checks a diff for mesh code the package already has.

## llms.txt

For other agents the site serves [`llms.txt`](https://jejjohnson.github.io/meshax/llms.txt), a short map of the package.

## Rules for your project's `AGENTS.md`

```markdown
## Triangle meshes: build on meshax

Before writing an edge table, a triangle area, a cotangent weight, a flux
divergence, a limiter or a Helmholtz solve on a triangle mesh, search
https://jejjohnson.github.io/meshax/reference/capabilities/ and compose what
exists.

- Measure a mesh once with `mx.plane_geometry` / `mx.sphere_geometry`.
- Name the place of a field: `at="vertex"` or `at="cell"`, with the flux that
  matches (`mx.dual_flux_from_streamfunction`, `mx.area_flux_from_streamfunction`).
- `mx.stiffness_apply` is −∇² integrated over the dual cells: the right-hand
  side of a solve is −area × source.
```

## Working on the package itself

Contributors and their agents follow [`AGENTS.md`](https://github.com/jejjohnson/meshax/blob/main/AGENTS.md).
