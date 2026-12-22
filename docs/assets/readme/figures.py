"""Draw the README's figure from the code of the quickstart.

The first block of docs/guide/quickstart.md is run as it is, so the picture
shows what the page computes. Run it from the repo root:

    uv run --group docs python docs/assets/readme/figures.py
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
from cyclopts import App
from loguru import logger


OUT = Path(__file__).parent
QUICKSTART = OUT.parents[1] / "guide" / "quickstart.md"
app = App(help="Draw the README's figure from the quickstart's own code.")

SEA, LAND, LINE = "#dbe7ef", "#e9e2d3", "#4d7188"


@app.default
def main() -> None:
    """Write quickstart.png next to this script."""
    block = re.findall(r"```python\n(.*?)```", QUICKSTART.read_text(), flags=re.S)[0]
    found: dict = {}
    exec(compile(block, QUICKSTART.name, "exec"), found)
    mesh, days = found["mesh"], 20
    x, y = (mesh.vertices / 1.0e3).T
    triangles = mesh.cell_vertices

    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11.0, 5.6), sharey=True, layout="constrained"
    )
    left.tripcolor(x, y, triangles, facecolors=0.0 * found["start"], cmap="Blues")
    left.collections[-1].set(cmap=None, facecolor=SEA, edgecolor="none", array=None)
    left.triplot(x, y, triangles, color=LINE, linewidth=0.35)
    left.set_title(
        f"The mesh: {mesh.n_cells} triangles, 5 km by the coasts, 10 km offshore",
        loc="left",
        fontsize=10.5,
    )
    drawn = right.tripcolor(
        x, y, triangles, facecolors=found["tracer"], cmap="YlOrRd", vmin=0.0
    )
    right.tricontour(
        x,
        y,
        triangles,
        found["streamfunction"] / 1.0e3,
        levels=[3.0, 6.0, 9.0, 11.0],
        colors=LINE,
        linewidths=0.6,
    )
    middles = (found["geometry"].cell_centre / 1.0e3).T
    right.tricontour(
        *middles, found["start"], levels=[0.5], colors="black", linestyles="--"
    )
    right.set_title(
        f"The tracer after {days} days, over streamlines (dashed: its start)",
        loc="left",
        fontsize=10.5,
    )
    figure.colorbar(drawn, ax=right, shrink=0.85, label="tracer (1 at the start)")
    for axes in (left, right):
        axes.set(
            aspect="equal",
            facecolor=LAND,
            xlabel="x (km)",
            xlim=(0.0, 300.0),
            ylim=(0.0, 300.0),
        )
        axes.spines[:].set_visible(False)
    left.set_ylabel("y (km)")
    figure.savefig(OUT / "quickstart.png", dpi=150)
    logger.info("wrote quickstart.png")


if __name__ == "__main__":
    app()
