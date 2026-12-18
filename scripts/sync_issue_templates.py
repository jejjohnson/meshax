# /// script
# requires-python = ">=3.11"
# dependencies = ["cyclopts>=3", "loguru>=0.7"]
# ///
"""Copy this template's issue templates into other repositories.

It also keeps the ``link-gh-issues`` skill in step where a repository has it,
and removes the retired ``create-gh-issue`` skill.

The templates in ``.github/ISSUE_TEMPLATE`` are copied by hand into every
repository made from this one, and the copies drift. This script brings them
back in line without touching any working tree: ``commit`` builds a commit on
top of each repository's ``origin/<default branch>`` with git plumbing and
puts it on a new local branch, so a checkout that sits on a feature branch,
or has uncommitted work, is safe. Nothing is pushed.

Usage (from the template's root)::

    uv run --script scripts/sync_issue_templates.py plan ~/code/repos
    uv run --script scripts/sync_issue_templates.py commit ~/code/repos --skip gaussx
    uv run --script scripts/sync_issue_templates.py labels ~/code/repos

A path is either a repository or a folder whose children (or grandchildren)
are repositories. Linked worktrees are skipped, since they share their main
checkout's repository.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cyclopts
from loguru import logger


TEMPLATE_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = TEMPLATE_ROOT / ".github" / "ISSUE_TEMPLATE"
LABELS_SCRIPT = TEMPLATE_ROOT / ".github" / "scripts" / "create-labels.sh"
TARGET_DIR = ".github/ISSUE_TEMPLATE"

# Files kept in step only where a target already has them.
UPDATE_IF_PRESENT = (".claude/skills/link-gh-issues/SKILL.md",)

# Files a target gets only when it has none: a repository customises its issue
# chooser (contact links, blank issues), so an existing copy is left alone.
ADD_IF_MISSING = (f"{TARGET_DIR}/config.yml",)

# Files every target gets, beside the issue templates.
ALWAYS = (
    ".github/pull_request_template.md",
    ".github/workflows/add-to-project.yml",
    ".github/scripts/add-to-project.sh",
    ".github/scripts/link-issues.sh",
)

# The testing standard. A repository adopts it in a pull request of its own
# (markers, [tool.geostack.ci], slow tests marked); from then on this script
# keeps these files in step, and it never adds them to a repository without
# the first one.
CI_STANDARD = (
    ".github/scripts/ci.py",
    ".github/scripts/ci_paths.py",
    ".github/scripts/ci_tiers.py",
    ".github/actions/run-tier/action.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/full-tests.yml",
    ".github/workflows/stack-top.yml",
)

# Not synced: scripts/review_guidelines.py imports cyclopts and loguru, which a
# target may not install, and it needs the target's own Review guidelines in
# AGENTS.md. A repository adds it, with its test and poe task, when it writes
# that section.

# Paths this script once managed and the template has since dropped. A
# directory is removed with everything under it. A target loses a path only
# when the source no longer has it.
RETIRED = (
    *(
        f"{TARGET_DIR}/{name}"
        for name in ("epic-wave.md", "epic-theme.md", "research.md", "docs.md")
    ),
    ".claude/skills/create-gh-issue",
)

app = cyclopts.App(help="Sync .github/ISSUE_TEMPLATE from pypackage_template.")


@dataclass(frozen=True)
class Plan:
    """What one repository needs.

    Attributes:
        repo: The repository's main checkout.
        base: The ref the commit goes on, e.g. ``origin/main``.
        added: Repo-relative paths the base does not have.
        changed: Paths whose content differs from the source.
        removed: Retired paths the base still has, one per file.
        has_poe: Whether the repository's pyproject defines poe tasks.
    """

    repo: Path
    base: str
    added: tuple[str, ...]
    changed: tuple[str, ...]
    removed: tuple[str, ...]
    has_poe: bool

    @property
    def empty(self) -> bool:
        """True when the repository already matches the source."""
        return not (self.added or self.changed or self.removed)


def _git(
    repo: Path,
    *args: str,
    env: dict[str, str] | None = None,
    stdin: bytes | None = None,
) -> str:
    """Run git in ``repo`` and return its stripped stdout."""
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        input=stdin,
        capture_output=True,
        check=True,
        env={**os.environ, **(env or {})},
    )
    return result.stdout.decode().strip()


def _source_files() -> dict[str, bytes]:
    """Map each managed repo-relative path to the template's bytes."""
    files = {
        f"{TARGET_DIR}/{p.name}": p.read_bytes()
        for p in sorted(SOURCE_DIR.iterdir())
        if p.is_file()
    }
    files.update(
        {
            path: (TEMPLATE_ROOT / path).read_bytes()
            for path in (*UPDATE_IF_PRESENT, *ALWAYS, *CI_STANDARD)
        }
    )
    return files


def _discover(paths: list[Path], skip: list[str]) -> list[Path]:
    """Find the main checkouts under ``paths`` that carry issue templates."""
    found: list[Path] = []
    for path in paths:
        candidates = [path, *path.glob("*"), *path.glob("*/*")]
        for repo in candidates:
            if not (repo / ".git").is_dir() or not (repo / TARGET_DIR).is_dir():
                continue
            if repo.resolve() == TEMPLATE_ROOT or repo.name in skip:
                continue
            found.append(repo.resolve())
    return sorted(set(found))


def _slug(repo: Path) -> str:
    """Return ``owner/name`` from the repository's origin URL."""
    url = _git(repo, "remote", "get-url", "origin")
    return re.sub(r"^.*github\.com[:/]|\.git$", "", url)


def _default_base(repo: Path) -> str:
    """Fetch the remote default branch and return it as ``origin/<name>``."""
    try:
        head = _git(repo, "symbolic-ref", "--short", "refs/remotes/origin/HEAD")
    except subprocess.CalledProcessError:
        head = "origin/main"
    _git(repo, "fetch", "--quiet", "origin", head.removeprefix("origin/"))
    return head


def _blob(repo: Path, ref: str, path: str) -> bytes | None:
    """Return a file's bytes at ``ref``, or None when it is absent."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "show", f"{ref}:{path}"],
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError:
        return None
    return out.stdout


def _plan(repo: Path, source: dict[str, bytes]) -> Plan:
    """Compare the source templates with the repository's default branch."""
    base = _default_base(repo)
    added, changed = [], []
    adopted = _blob(repo, base, CI_STANDARD[0]) is not None
    for path, content in source.items():
        if path in CI_STANDARD and not adopted:
            continue
        current = _blob(repo, base, path)
        if current is None:
            if path not in UPDATE_IF_PRESENT:
                added.append(path)
        elif current != content and path not in ADD_IF_MISSING:
            changed.append(path)
    removed = [
        path
        for retired in RETIRED
        if retired not in source
        for path in _git(
            repo, "ls-tree", "-r", "--name-only", base, "--", retired
        ).split()
    ]
    pyproject = _blob(repo, base, "pyproject.toml") or b""
    return Plan(
        repo,
        base,
        tuple(added),
        tuple(changed),
        tuple(removed),
        b"[tool.poe" in pyproject,
    )


def _report(plan: Plan) -> None:
    """Log one repository's plan."""
    if plan.empty:
        logger.info("{}: up to date with {}", plan.repo.name, plan.base)
        return
    logger.info(
        "{} ({}): add {} · change {} · remove {}",
        plan.repo.name,
        plan.base,
        list(plan.added) or "-",
        list(plan.changed) or "-",
        sorted({next(r for r in RETIRED if f.startswith(r)) for f in plan.removed})
        or "-",
    )
    if not plan.has_poe:
        logger.warning(
            "{}: no poe tasks, so `uv run poe check` in the templates will not run",
            plan.repo.name,
        )


@app.command
def plan(paths: list[Path], *, skip: list[str] | None = None) -> None:
    """Show what each repository would gain, change and lose.

    Args:
        paths: Repositories, or folders that hold them.
        skip: Repository folder names to leave out.
    """
    source = _source_files()
    for repo in _discover(paths, skip or []):
        _report(_plan(repo, source))


@app.command
def commit(
    paths: list[Path],
    *,
    skip: list[str] | None = None,
    branch: str = "docs/issue-templates",
) -> None:
    """Commit the source templates onto a new branch in each repository.

    The commit's parent is ``origin/<default>``; the working tree, the index
    and the checked-out branch are untouched. A repository that already has
    ``branch`` is skipped.

    Args:
        paths: Repositories, or folders that hold them.
        skip: Repository folder names to leave out.
        branch: The local branch to create in each repository.
    """
    managed = [
        str(SOURCE_DIR),
        *(str(TEMPLATE_ROOT / p) for p in (*UPDATE_IF_PRESENT, *ALWAYS, *CI_STANDARD)),
    ]
    if _git(TEMPLATE_ROOT, "status", "--porcelain", "--", *managed):
        logger.error("Commit the issue templates first, so the sync names a commit")
        raise SystemExit(1)
    source = _source_files()
    template_sha = _git(TEMPLATE_ROOT, "rev-parse", "--short", "HEAD")
    for repo in _discover(paths, skip or []):
        p = _plan(repo, source)
        _report(p)
        if p.empty:
            continue
        if _git(repo, "branch", "--list", branch):
            logger.warning("{}: branch {} exists, skipped", repo.name, branch)
            continue
        with tempfile.TemporaryDirectory() as tmp:
            env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
            _git(repo, "read-tree", p.base, env=env)
            for path in (*p.added, *p.changed):
                blob = _git(repo, "hash-object", "-w", "--stdin", stdin=source[path])
                _git(
                    repo,
                    "update-index",
                    "--add",
                    "--cacheinfo",
                    f"100644,{blob},{path}",
                    env=env,
                )
            for path in p.removed:
                _git(repo, "update-index", "--force-remove", path, env=env)
            tree = _git(repo, "write-tree", env=env)
        message = (
            "docs(github): sync issue templates from pypackage_template\n\n"
            f"Copied from jejjohnson/pypackage_template@{template_sha}.\n"
        )
        sha = _git(repo, "commit-tree", tree, "-p", p.base, "-m", message)
        _git(repo, "branch", branch, sha)
        logger.success("{}: {} at {}", repo.name, branch, sha[:7])


@app.command
def labels(
    paths: list[Path], *, skip: list[str] | None = None, dry_run: bool = False
) -> None:
    """Create the ``type:*`` and ``research:*`` labels a repository lacks.

    Existing labels are left as they are. The names, colours and descriptions
    come from ``.github/scripts/create-labels.sh``.

    Args:
        paths: Repositories, or folders that hold them.
        skip: Repository folder names to leave out.
        dry_run: Log the labels that would be created, and create none.
    """
    pattern = re.compile(
        r'^create "((?:type|research|docs):[^"]+)"\s+"([0-9a-f]{6})"\s+"([^"]*)"', re.M
    )
    wanted = pattern.findall(LABELS_SCRIPT.read_text())
    for repo in _discover(paths, skip or []):
        slug = _slug(repo)
        have = set(
            subprocess.run(
                [
                    "gh",
                    "label",
                    "list",
                    "-R",
                    slug,
                    "--limit",
                    "200",
                    "--json",
                    "name",
                    "--jq",
                    ".[].name",
                ],
                capture_output=True,
                check=True,
                text=True,
            ).stdout.split()
        )
        missing = [w for w in wanted if w[0] not in have]
        if not missing:
            logger.info("{}: every type label exists", slug)
            continue
        for name, colour, description in missing:
            if dry_run:
                logger.info("{}: would create {}", slug, name)
                continue
            subprocess.run(
                [
                    "gh",
                    "label",
                    "create",
                    name,
                    "-R",
                    slug,
                    "--color",
                    colour,
                    "--description",
                    description,
                ],
                check=True,
                capture_output=True,
            )
            logger.success("{}: created {}", slug, name)


@app.command
def project(
    paths: list[Path],
    *,
    number: int,
    layer: str,
    initiative: str | None = None,
    owner: str | None = None,
    token_file: Path | None = None,
    skip: list[str] | None = None,
    dry_run: bool = False,
) -> None:
    """Point each repository's add-to-project workflow at a project.

    Sets the repository variables the workflow reads, and the PROJECT_TOKEN
    secret when ``token_file`` is given. Run it once per group of
    repositories that share a Layer.

    Args:
        paths: Repositories, or folders that hold them.
        number: The project number, e.g. 13.
        layer: The Layer option for these repositories.
        initiative: The Initiative option, when it is not the repository name.
        owner: The project's owner, when it is not the repository's owner.
        token_file: A file holding a classic token with the ``project`` scope.
        skip: Repository folder names to leave out.
        dry_run: Log what would be set, and set nothing.
    """
    values = {"PROJECT_NUMBER": str(number), "PROJECT_LAYER": layer}
    if initiative:
        values["PROJECT_INITIATIVE"] = initiative
    if owner:
        values["PROJECT_OWNER"] = owner
    for repo in _discover(paths, skip or []):
        slug = _slug(repo)
        if dry_run:
            logger.info(
                "{}: would set {}{}",
                slug,
                values,
                " and PROJECT_TOKEN" if token_file else "",
            )
            continue
        for name, value in values.items():
            subprocess.run(
                ["gh", "variable", "set", name, "-R", slug, "--body", value],
                check=True,
                capture_output=True,
            )
        if token_file:
            with token_file.open("rb") as token:
                subprocess.run(
                    ["gh", "secret", "set", "PROJECT_TOKEN", "-R", slug],
                    stdin=token,
                    check=True,
                    capture_output=True,
                )
        logger.success(
            "{}: set {}{}",
            slug,
            sorted(values),
            " and PROJECT_TOKEN" if token_file else "",
        )


if __name__ == "__main__":
    app()
