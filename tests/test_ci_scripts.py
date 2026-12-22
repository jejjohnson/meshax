"""The planning half of the synced CI scripts (`.github/scripts/ci*.py`).

Only the template tests them; a repository that receives a copy does not.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / ".github" / "scripts"
if not SCRIPTS.is_dir():
    # A built distribution ships tests/ without the repository root.
    pytest.skip(".github/scripts is not present", allow_module_level=True)


@pytest.fixture
def ci_paths(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module("ci_paths")


@pytest.fixture
def ci(ci_paths: ModuleType) -> ModuleType:
    return importlib.import_module("ci")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Three packages: ``top`` needs ``mid``, which needs ``my-core``."""
    for name, needs in {
        "core": '[project]\nname = "my-core"\n',
        "mid": '[project]\nname = "mid"\ndependencies = ["My_Core>=1"]\n',
        "top": '[project]\nname = "top"\n[dependency-groups]\ndev = ["mid"]\n',
    }.items():
        folder = tmp_path / "packages" / name
        folder.mkdir(parents=True)
        (folder / "pyproject.toml").write_text(needs)
    return tmp_path


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("README.md", "docs"),
        ("docs/design/prototypes/model.py", "docs"),
        ("packages/core/README.md", "docs"),
        ("packages/core/docs/page.md", "docs"),
        (".github/copilot-instructions.md", "docs"),
        ("src/pkg/data/README.md", "source"),
        ("packages/core/src/core/a.py", "source"),
        ("tests/test_a.py", "source"),
        (".github/ISSUE_TEMPLATE/bug.md", "meta"),
        (".github/workflows/lint.yml", "meta"),
        (".github/workflows/ci.yml", "everything"),
        (".github/scripts/ci_paths.py", "everything"),
        ("uv.lock", "everything"),
        ("pixi.toml", "everything"),
        ("scripts/build_docs.py", "docs"),
        ("tests/fast/test_build_docs.py", "docs"),
        ("scripts/simulate.py", "source"),
        ("tests/proofs/test_noether_flux.py", "proof"),
        ("lean/Noether/Proofs/Flux.lean", "proof"),
        ("a-new-kind-of-file", "everything"),
    ],
)
def test_change_class(ci_paths: ModuleType, path: str, expected: str) -> None:
    assert ci_paths.classify(path) == expected


PROJECT = """
[project]
name = "pkg"
version = "1.0"
dependencies = ["numpy>=2"]
[dependency-groups]
dev = ["pytest>=9", "ruff>=0.15"]
docs = ["mkdocs>=1"]
[tool.ruff]
line-length = 88
[tool.pytest.ini_options]
testpaths = ["tests"]
"""


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ('"mkdocs>=1"', '"zensical>=0.0.74"', "docs"),
        ('version = "1.0"', 'version = "1.1"', "docs"),
        ("line-length = 88", "line-length = 100", "docs"),
        ('"ruff>=0.15"', '"poethepoet>=0.49"', "docs"),
        ("[tool.ruff]", '[tool.poe.tasks]\ntest = "pytest"\n[tool.ruff]', "docs"),
        ('"numpy>=2"', '"numpy>=2.1"', "everything"),
        ('"pytest>=9"', '"pytest>=9", "pytest-xdist"', "everything"),
        ('["tests"]', '["tests", "src"]', "everything"),
        ('dev = ["pytest>=9", ', 'test = ["pytest>=9"]\ndev = [', "everything"),
        (
            "[dependency-groups]",
            '[project.optional-dependencies]\ndocs = ["x"]\n[dependency-groups]',
            "everything",
        ),
        ('docs = ["mkdocs>=1"]', 'docs = [{ include-group = "dev" }]', "docs"),
        ('"ruff>=0.15"]', '{ include-group = "docs" }]', "everything"),
    ],
)
def test_the_content_of_pyproject_decides(
    ci_paths: ModuleType, old: str, new: str, expected: str
) -> None:
    after = PROJECT.replace(old, new)
    assert after != PROJECT
    assert ci_paths.classify_change("pyproject.toml", {}, PROJECT, after) == expected


@pytest.mark.parametrize(
    "table",
    [{"sync": ["--all-groups"]}, {"lanes": [{"sync": ["--group", "docs"]}]}],
    ids=["all", "lane"],
)
def test_a_group_that_a_lane_installs_counts(ci_paths: ModuleType, table: dict) -> None:
    after = PROJECT.replace('"mkdocs>=1"', '"mkdocs>=2"')
    change = ("pyproject.toml", table, PROJECT, after)
    assert ci_paths.classify_change(*change) == "everything"
    lock = _lock(mkdocs="2")
    assert ci_paths.classify_change("uv.lock", table, _lock(), lock) == "everything"


def _lock(**versions: str) -> str:
    """A lock of ``pkg``, which needs numpy, pytest to test and mkdocs for its docs."""
    text = """
[[package]]
name = "pkg"
source = { editable = "." }
dependencies = [{ name = "numpy" }]
[package.dev-dependencies]
dev = [{ name = "pytest" }, { name = "ruff" }]
docs = [{ name = "mkdocs" }]
"""
    needs = {"pytest": "pluggy", "mkdocs": "jinja2"}
    for name in ("numpy", "pytest", "pluggy", "ruff", "mkdocs", "jinja2"):
        text += f'[[package]]\nname = "{name}"\nversion = "{versions.get(name, "1")}"\n'
        if name in needs:
            text += f'dependencies = [{{ name = "{needs[name]}" }}]\n'
    return text


@pytest.mark.parametrize(
    ("package", "expected"),
    [
        ("mkdocs", "docs"),
        ("jinja2", "docs"),
        ("ruff", "docs"),
        ("numpy", "everything"),
        ("pluggy", "everything"),
    ],
)
def test_a_lock_counts_for_what_the_tests_install(
    ci_paths: ModuleType, package: str, expected: str
) -> None:
    after = _lock(**{package: "2"})
    assert ci_paths.classify_change("uv.lock", {}, _lock(), after) == expected


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ('[{ name = "numpy" }]', '[{ name = "numpy", marker = "os_name == \'nt\'" }]'),
        ('dev = [{ name = "pytest" }', 'test = [{ name = "pytest" }'),
    ],
    ids=["marker", "group"],
)
def test_a_lock_counts_how_a_package_is_needed(
    ci_paths: ModuleType, before: str, after: str
) -> None:
    changed = _lock().replace(before, after)
    assert changed != _lock()
    assert ci_paths.classify_change("uv.lock", {}, _lock(), changed) == "everything"


def test_a_new_lock_runs_everything(ci_paths: ModuleType) -> None:
    assert ci_paths.classify_change("uv.lock", {}, None, _lock()) == "everything"


def test_a_repository_can_declare_a_path(ci_paths: ModuleType) -> None:
    table = {"paths": {"docs": ["gallery/*"]}}
    assert ci_paths.classify("gallery/a.png", table) == "docs"


def test_consumers_are_transitive(ci_paths: ModuleType, workspace: Path) -> None:
    assert ci_paths.consumers(workspace) == {
        "core": {"core", "mid", "top"},
        "mid": {"mid", "top"},
        "top": {"top"},
    }


def test_a_package_change_keeps_the_workspace_tests(ci: ModuleType) -> None:
    lane = ci.Lane(paths=("tests", "packages/core/tests", "packages/mid/tests"))
    assert ci._selected(lane, {"mid"}) == ("tests", "packages/mid/tests")
    assert ci._selected(lane, None) == lane.paths
    assert ci._selected(ci.Lane(paths=("packages/core/tests",)), {"mid"}) is None


@pytest.mark.parametrize(
    ("spec", "expected"),
    [(">=3.12", ["3.12", "3.14"]), (">=3.12,<3.14", ["3.12", "3.13"])],
)
def test_weekly_pythons(ci: ModuleType, spec: str, expected: list[str]) -> None:
    pyproject = {"project": {"requires-python": spec}}
    assert ci._pythons(pyproject, weekly=False) == ["3.12"]
    assert ci._pythons(pyproject, weekly=True) == expected


# --- The proofs --------------------------------------------------------------


def _planned(
    ci: ModuleType, root: Path, monkeypatch: pytest.MonkeyPatch, *changed: str, **kw
) -> set[str]:
    """The tiers that a pull request changing ``changed`` runs in ``root``."""
    (root / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.12"\n')
    outputs: dict[str, Any] = {}
    monkeypatch.setattr(ci, "ROOT", root)
    monkeypatch.setattr(ci, "_emit", outputs.__setitem__)
    monkeypatch.setattr(ci, "_out", lambda *_: "0123abc")
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    classes = {path: ci.classify_change(path, {}, None, None) for path in changed}
    monkeypatch.setattr(ci, "_changed", lambda *_: classes)
    ci.plan(**kw)
    return {tier for tier in ci.TIERS if outputs[tier]}


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        ("tests/proofs/test_noether_a.py", {"proof"}),
        ("src/pkg/a.py", {"unit", "docs", "proof"}),
        ("tests/test_a.py", {"unit", "docs"}),
        ("README.md", {"docs"}),
    ],
)
def test_a_change_that_can_reach_a_claim_checks_the_proofs(
    ci: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed: str,
    expected: set[str],
) -> None:
    (tmp_path / "tests" / "proofs").mkdir(parents=True)
    assert _planned(ci, tmp_path, monkeypatch, changed) == expected


@pytest.mark.parametrize("has_proofs", [True, False])
def test_the_weekly_run_proves_what_there_is(
    ci: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_proofs: bool
) -> None:
    if has_proofs:
        (tmp_path / "tests" / "proofs").mkdir(parents=True)
    expected = set(ci.TIERS) - (set() if has_proofs else {"proof"})
    assert _planned(ci, tmp_path, monkeypatch, weekly=True) == expected


def test_a_theorem_is_proved_once(ci: ModuleType, tmp_path: Path, monkeypatch) -> None:
    """One job on one worker, whatever Pythons, systems and lanes the repository has."""
    (tmp_path / "tests" / "proofs").mkdir(parents=True)
    monkeypatch.setattr(ci, "ROOT", tmp_path)
    lanes = [ci.Lane(sync=("--extra", "test"), pytest=("-n", "2"), shards=2)] * 2
    jobs = ci._matrix("proof", lanes, set(), ["3.12", "3.14"], ["ubuntu", "macos"])
    assert [(job["python"], job["os"]) for job in jobs] == [("3.12", "ubuntu")]
    (lane,) = ci._tier_lanes("proof", lanes)
    assert (lane.pytest, lane.sync) == ((), ("--extra", "test", "--group", "proof"))


def test_a_skipped_proof_fails(tmp_path: Path) -> None:
    tests = """
import pytest
def test_no_lean(): pytest.skip("Lean not available")
@pytest.mark.xfail(strict=True)
def test_false_claim(): assert False
"""
    report = _run_plugin(tmp_path, {"test_a.py": tests}, CI_TIER="proof")
    assert report["failed"] == ["tests/test_a.py::test_no_lean"]


def test_a_skipped_module_of_proofs_fails(tmp_path: Path) -> None:
    files = {
        "test_a.py": 'import pytest\npytest.importorskip("no_such_package")\n',
        "test_b.py": "def test_proved(): pass\n",
    }
    report = _run_plugin(tmp_path, files, CI_TIER="proof")
    assert report["failed"] == ["tests/test_a.py"]


def _repository(root: Path, pin: str = "1") -> str:
    """A git repository with two claims; returns its commit."""
    (root / "tests" / "proofs").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "proofs" / "test_a.py").touch()
    (root / "pyproject.toml").write_text(
        f'[dependency-groups]\nproof = ["noether-jax=={pin}"]\n'
    )
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "a"]):
        subprocess.run([*git, *command], cwd=root, check=True)
    shown = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True
    )
    return shown.stdout.strip()


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ({"a": ["1"], "b": ["2"]}, {"a": ["1"], "b": ["2"]}, []),
        ({"a": ["1"], "b": ["2"]}, {"a": ["1"], "b": ["3"]}, ["b"]),
        ({}, {"a": ["1"]}, ["a"]),  # a new claim
        ({"a": None}, {"a": None}, ["a"]),  # noether could not trace it
        ({"a": ["1"]}, {}, None),  # nothing collected: prove all, and see why
    ],
)
def test_only_the_claims_that_changed_are_proved(
    ci: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before: dict[str, Any],
    after: dict[str, Any],
    expected: list[str] | None,
) -> None:
    since = _repository(tmp_path)
    monkeypatch.setattr(ci, "ROOT", tmp_path)
    monkeypatch.setattr(
        ci, "_claims", lambda root, _: after if root == tmp_path else before
    )
    assert ci._changed_claims(ci.Lane(), since) == expected


def test_a_new_noether_proves_every_claim(
    ci: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    since = _repository(tmp_path, "1")
    _repository(tmp_path, "2")
    monkeypatch.setattr(ci, "ROOT", tmp_path)
    assert ci._changed_claims(ci.Lane(), since) is None


def test_no_changed_claim_needs_no_lean(
    ci: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ci, "_changed_claims", lambda *_: [])
    monkeypatch.setattr(ci, "_set_up_lean", lambda _: pytest.fail("fetched Lean"))
    assert ci._prove(ci.Lane(), "0123abc", (), ()) == 0


def test_a_new_noether_runs_the_proofs(ci: ModuleType) -> None:
    """Its pin is in a group that no other tier installs."""
    old, new = (f'[dependency-groups]\nproof = ["noether-jax=={v}"]' for v in "12")
    assert ci.classify_change("pyproject.toml", {}, old, new) == "proof"


def test_a_test_is_in_one_tier(ci: ModuleType) -> None:
    """Also one that carries several markers."""
    markers = ("docs", "slow", "integration", "validation", "proof")
    for held in product([False, True], repeat=len(markers)):
        names = dict(zip(markers, held, strict=True))
        tiers = [tier for tier, rule in ci.SELECT.items() if eval(rule, {}, names)]
        assert len(tiers) == 1, names


# --- The failure issue (R9), against a stand-in for `gh` ---------------------

JOB = {
    "key": "unit-tests-1-3.12-ubuntu-latest",
    "python": "3.12",
    "os": "ubuntu-latest",
}
TITLE = "CI failure on main: unit tests, Python 3.12, Ubuntu"
OPEN = {"number": 7, "title": TITLE, "body": f"- Commit: {'a' * 40}"}


@pytest.mark.parametrize(
    ("result", "issues", "newer", "expected"),
    [
        ({"ok": False, "failed": ["tests/test_a.py::test_b"]}, [], True, ["create"]),
        (None, [], True, ["create"]),
        ({"ok": False, "failed": []}, [OPEN], True, ["comment", "edit"]),
        ({"ok": False, "failed": []}, [OPEN], False, ["comment"]),
        ({"ok": True, "failed": []}, [OPEN], True, ["close"]),
        ({"ok": True, "failed": []}, [OPEN], False, []),
        ({"ok": True, "failed": []}, [], True, []),
        ({"ok": True, "failed": []}, [OPEN | {"title": "another tier"}], True, []),
    ],
    ids=[
        "new",
        "no-result",
        "again",
        "late-failure",
        "fixed",
        "late-pass",
        "green",
        "other-tier",
    ],
)
def test_failure_issue(
    ci: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    result: dict | None,
    issues: list[dict],
    newer: bool,
    expected: list[str],
) -> None:
    if result is not None:
        (tmp_path / "result-x.json").write_text(
            json.dumps({"key": JOB["key"], **result})
        )
    calls: list[str] = []
    monkeypatch.setattr(ci, "REPORTS", tmp_path)
    monkeypatch.setattr(ci, "_out", lambda *command: json.dumps(issues))
    monkeypatch.setattr(ci, "_api", lambda path, query: "#1")
    monkeypatch.setattr(ci, "_contains", lambda repo, commit, head: newer)
    monkeypatch.setattr(
        ci.subprocess,
        "run",
        lambda command, **_: (
            calls.append(command[2]) if command[1] == "issue" else None
        ),
    )
    for name in ("GITHUB_REPOSITORY", "GITHUB_RUN_ID"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("GITHUB_SHA", "b" * 40)
    ci.issue(json.dumps([JOB]))
    assert calls == expected


# --- The check on what a unit test reads (R2), in a small repository ----------


def _run_plugin(folder: Path, tests: dict[str, str], **options: str) -> dict[str, Any]:
    """Run ``tests`` as a repository's unit tier; return the plugin's report."""
    scripts = folder / ".github" / "scripts"
    scripts.mkdir(parents=True)
    for name in ("ci_paths.py", "ci_tiers.py"):
        (scripts / name).write_text((SCRIPTS / name).read_text())
    (folder / "pyproject.toml").write_text("")
    (folder / "README.md").write_text("text")
    (folder / "tests").mkdir()
    for name, text in tests.items():
        (folder / "tests" / name).write_text(text)
    report = folder / "report.json"
    environment = {
        **{k: v for k, v in os.environ.items() if not k.startswith("CI_")},
        "PYTHONPATH": str(scripts),
        "CI_TIER": "unit",
        "CI_REPORT": str(report),
        **options,
    }
    command = [sys.executable, "-m", "pytest", "-q", "-p", "ci_tiers", "-p"]
    subprocess.run(
        [*command, "no:cacheprovider", "tests"],
        cwd=folder,
        env=environment,
        capture_output=True,
    )
    return json.loads(report.read_text())


def test_the_budget_fails_only_the_files_a_pull_request_changes(tmp_path: Path) -> None:
    slow = """
import time
def test_slow(): time.sleep(0.5)
def test_over(): time.sleep(0.3)
def test_quick(): pass
"""
    report = _run_plugin(
        tmp_path,
        {"test_a.py": slow, "test_b.py": slow},
        CI_BUDGET="0.2",
        CI_CHANGED_TESTS="tests/test_a.py",
    )
    assert report["wrong_tier"] == {"tests/test_a.py::test_slow": "slow"}
    assert report["failed"] == ["tests/test_a.py::test_slow"]
    assert sorted(report["over_budget"]) == [
        "tests/test_a.py::test_over",
        "tests/test_a.py::test_slow",
        "tests/test_b.py::test_over",
        "tests/test_b.py::test_slow",
    ]


def test_a_docs_read_is_found_wherever_it_happens(tmp_path: Path) -> None:
    """In the test, in a shared fixture after its first use, and at import."""
    reads_late = """
from pathlib import Path
import pytest
README = Path(__file__).parents[1] / "README.md"

@pytest.fixture(scope="module")
def shared():
    return README.read_text()

def test_clean(): pass
def test_direct(): README.read_text()
def test_first(shared): pass
def test_second(shared): pass
"""
    reads_at_import = """
from pathlib import Path
TEXT = (Path(__file__).parents[1] / "README.md").read_text()

def test_import(): pass
"""
    report = _run_plugin(
        tmp_path,
        {"test_a.py": reads_late, "test_b.py": reads_at_import},
        CI_INPUTS="1",
    )
    assert sorted(report["wrong_tier"]) == [
        "tests/test_a.py::test_direct",
        "tests/test_a.py::test_first",
        "tests/test_a.py::test_second",
        "tests/test_b.py::test_import",
    ]


INIT = '"""Things."""\n\n__version__ = "0.1.0"{mark}\n\nSIZE = 3\n'


@pytest.mark.parametrize("mark", ["", "  # x-release-please-version"])
def test_a_release_that_writes_the_version_is_docs(
    ci_paths: ModuleType, mark: str
) -> None:
    before = INIT.format(mark=mark)
    path = "packages/thing/src/thing/__init__.py"
    released = before.replace("0.1.0", "0.2.0")
    assert ci_paths.classify_change(path, {}, before, released) == "docs"
    changed = released.replace("SIZE = 3", "SIZE = 4")
    assert ci_paths.classify_change(path, {}, before, changed) == "source"
    assert ci_paths.classify_change(path, {}, None, released) == "source"
