"""Keep the Claude Code plugin's guidance runnable and current.

``plugins/meshax/skills/discretise-with-meshax/SKILL.md`` is what
agents in downstream projects read before writing code on the package, so a
stale name or a broken example there teaches them the wrong API. These tests
run its worked example, check the numbers its prose quotes, and check that
every ``mx.X`` / ``meshax.X`` / ``meshax.solvers.X`` it and the plugin's
reviewer name is a current public name.

The guides are run too, since their code is what people copy.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins" / "meshax"
SKILL = PLUGIN / "skills" / "discretise-with-meshax" / "SKILL.md"
AGENT = PLUGIN / "agents" / "meshax-reuse-reviewer.md"
if not SKILL.is_file():
    # A built distribution ships tests/ without the repository root.
    pytest.skip("the plugin is not present", allow_module_level=True)

_ALIASES = {"mx": "meshax"}
# Not preceded by a word character, dot or slash, so URLs do not match.
_NAME = re.compile(
    r"(?<![\w./])(mx|meshax\.solvers|meshax\.build|meshax)\.([A-Za-z_]\w*)"
)
_BLOCKS = re.compile(r"```python\n(.*?)```", re.S)


@pytest.mark.docs
def test_worked_example_runs_and_its_claims_hold() -> None:
    (block,) = _BLOCKS.findall(SKILL.read_text())
    found: dict = {}
    exec(block, found)
    # "There are 2 coasts"
    assert found["n_coasts"] == 2
    # "the streamfunction is negative where the vorticity is positive"
    inside = found["mesh"].interior
    assert (np.asarray(found["streamfunction"])[inside] < 0.0).all()
    # "the budget is zero to rounding", of a sum of some 400 terms
    assert abs(found["budget"]) < 1e-13 * found["scale"]


@pytest.mark.docs
@pytest.mark.parametrize("name", ["quickstart", "quasi_geostrophic"])
def test_guide_runs_and_prints_what_it_says(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    text = (ROOT / "docs" / "guide" / f"{name}.md").read_text()
    found: dict = {}
    for block in _BLOCKS.findall(text):
        exec(block, found)
    printed = capsys.readouterr().out.splitlines()
    expected = {
        "quickstart": ["2 True True", "28100.0"],
        "quasi_geostrophic": ["True", "True"],
    }
    assert printed == expected[name]


@pytest.mark.docs
def test_readme_has_the_example_of_the_quickstart() -> None:
    guide = (ROOT / "docs" / "guide" / "quickstart.md").read_text()
    assert _BLOCKS.findall(guide)[0] in (ROOT / "README.md").read_text()


@pytest.mark.docs
@pytest.mark.parametrize("path", [SKILL, AGENT], ids=lambda p: p.name)
def test_named_api_is_current(path: Path) -> None:
    stale = []
    for prefix, attr in set(_NAME.findall(path.read_text())):
        module_name = _ALIASES.get(prefix, prefix)
        module = importlib.import_module(module_name)
        if attr in getattr(module, "__all__", dir(module)):
            continue
        try:  # a submodule path such as ``meshax.solvers``
            importlib.import_module(f"{module_name}.{attr}")
        except ImportError:
            stale.append(f"{module_name}.{attr}")
    assert not stale, f"{path.name} names objects that do not exist: {sorted(stale)}"
