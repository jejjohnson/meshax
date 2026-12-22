# meshax

> Descriptive statistics, smoothing filters, and composable transforms for
> one-dimensional numeric series — with zero runtime dependencies.

`meshax` is the worked example that ships with this project template. It is
small enough to read in one sitting and complete enough that every tool in the
template has something real to chew on: `mkdocstrings` renders its docstrings,
`ty` checks its annotations, `pytest` exercises its branches, and every
`Examples:` block on this site is executed on each test run.

:::{tip} Using this as a template
Replace `meshax` with your own package and delete what you don't need.
The point of keeping a real library here is that the docs build, the API
reference, the notebooks, and the coverage gate all start out *working* —
so when they break, it's because of something you changed.
:::

## Installation

::::{tab-set}
:::{tab-item} uv

```bash
uv add meshax
```
:::
:::{tab-item} pip

```bash
pip install meshax
```
:::
:::{tab-item} From source

```bash
git clone https://github.com/jejjohnson/meshax.git
cd meshax
uv run poe install
```
:::
::::

## Quickstart

```python
import meshax as mp

series = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]

summary = mp.summarize(series)
print(summary.mean, summary.std)  # 5.0 2.138...

smoothed = mp.moving_average(series, window=3)
pipeline = mp.chain(mp.Standardize(), mp.Clip(-2.0, 2.0))
scaled = pipeline.fit_apply(series)
```

Or from the shell:

```bash
echo "2 4 4 4 5 5 7 9" | meshax summarize - --json
```

## The three layers

::::{grid} 1 1 3 3

:::{grid-item-card} Statistics
:link: guide/statistics.md

Batch summaries and a streaming accumulator.

[`summarize`](xref:api#meshax.summarize) ·
[`quantile`](xref:api#meshax.quantile) ·
[`zscores`](xref:api#meshax.zscores) ·
[`RunningStats`](xref:api#meshax.RunningStats)
:::

:::{grid-item-card} Smoothing
:link: guide/smoothing.md

Linear and non-linear filters with explicit boundary handling.

[`moving_average`](xref:api#meshax.moving_average) ·
[`exponential_moving_average`](xref:api#meshax.exponential_moving_average) ·
[`median_filter`](xref:api#meshax.median_filter)
:::

:::{grid-item-card} Transforms
:link: guide/transforms.md

A fit/apply lifecycle with structural typing.

[`Standardize`](xref:api#meshax.Standardize) ·
[`MinMaxScale`](xref:api#meshax.MinMaxScale) ·
[`Clip`](xref:api#meshax.Clip) ·
[`Pipeline`](xref:api#meshax.Pipeline)
:::

::::

## Design rules

The library follows four rules, and the test suite enforces all of them:

1. **Pure where possible.** Every function returns a new list and never
   mutates its input. Stateful objects confine their state to a `fit` step.
2. **Validate once, at the boundary.** Public entry points coerce and check
   their inputs through [`as_floats`](xref:api#meshax.as_floats) and friends, so
   internal helpers can assume well-formed data.
3. **Fail with a typed exception.** Everything raised derives from
   [`MeshaxError`](xref:api#meshax.MeshaxError) *and* from the closest
   standard-library exception, so `except ValueError` still works.
4. **Structural, not nominal, typing.** [`Pipeline`](xref:api#meshax.Pipeline)
   accepts anything with an `apply` method — no base class, no registry.

## Where to go next

| I want to… | Start here |
|---|---|
| See it all in 5 minutes | [Quickstart](guide/quickstart.md) |
| Understand the filters | [Smoothing](guide/smoothing.md) |
| Build my own transform | [Transforms](guide/transforms.md) |
| Use it from the shell | [CLI](guide/cli.md) |
| Read the full API | [API reference](xref:api#meshax) |
| Run an executable example | [Guided tour](notebooks/tour.ipynb) |
