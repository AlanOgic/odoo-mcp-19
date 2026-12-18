"""Guard the FastMCP / MCP SDK major versions this server is written against.

This repo is deliberately **not** on PyPI: the documented install path is
``pip install git+https://github.com/AlanOgic/odoo-mcp-19.git``, which resolves
dependencies fresh and ignores ``uv.lock``. An unbounded ``fastmcp`` requirement
therefore drifts silently on every install, and a FastMCP major is not a drop-in.
The 3.x -> 4.x move (MCP spec 2026-07-28, MCP SDK v2) showed what a major costs:

  - server-initiated requests went away, which removed the ``configure_odoo``
    elicitation tool;
  - the wire types moved to ``mcp-types`` with snake_case fields, which changed
    ``app.py`` / ``skill_visibility.py``;
  - background tasks became the ``fastmcp-tasks`` package and task-enabled tools
    need an explicit ``TasksExtension``, or the server refuses to start.

Two independent assertions, because they catch different failures: the runtime
check catches a stale or bypassed lock, the declared check catches somebody
widening the constraint without doing the migration.

See ``docs/mcp-2026-07-28-migration.md`` before raising either bound.
"""

import importlib.metadata as metadata
import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
DOCKERFILE = Path(__file__).resolve().parent.parent / "Dockerfile"

MIGRATION_DOC = "docs/mcp-2026-07-28-migration.md"

# Majors this codebase is written against.
FASTMCP_MAJOR = 4
MCP_SDK_MAJOR = 2

# The release just below the oldest one the full suite was verified on (4.2.10).
# Fixed on purpose: see test_fastmcp_floor_not_below_tested_baseline.
FASTMCP_LAST_UNVERIFIED = Version("4.2.9")

# FastMCP 4.2.0 requires Python 3.11: on 3.10 an install silently resolves the 4.1.x line.
PYTHON_LAST_UNSUPPORTED = Version("3.10")

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "tests.yml"


def _project() -> dict:
    with PYPROJECT.open("rb") as fh:
        return tomllib.load(fh)["project"]


def _declared_dependencies() -> list[str]:
    return _project()["dependencies"]


def _fastmcp_requirement() -> Requirement:
    for raw in _declared_dependencies():
        req = Requirement(raw)
        if req.name == "fastmcp":
            return req
    raise AssertionError("pyproject.toml declares no 'fastmcp' dependency")


class TestInstalledVersions:
    """The environment actually in use must match the supported majors."""

    def test_fastmcp_major_is_supported(self):
        installed = Version(metadata.version("fastmcp"))
        assert installed.major == FASTMCP_MAJOR, (
            f"fastmcp {installed} is installed but this server targets"
            f" {FASTMCP_MAJOR}.x. A FastMCP major changes the protocol engine,"
            f" background tasks and the wire types — see {MIGRATION_DOC}."
        )

    def test_installed_fastmcp_is_within_declared_constraint(self):
        """A stale lock or venv below the floor would verify a version users cannot get."""
        installed = Version(metadata.version("fastmcp"))
        req = _fastmcp_requirement()
        assert req.specifier.contains(installed, prereleases=True), (
            f"fastmcp {installed} is installed but pyproject.toml declares"
            f" {req.specifier}. Re-sync the environment (`uv sync --extra dev`)"
            " so the suite runs on a version a fresh install can get."
        )

    def test_mcp_sdk_major_is_supported(self):
        installed = Version(metadata.version("mcp"))
        assert installed.major == MCP_SDK_MAJOR, (
            f"mcp SDK {installed} is installed but this server targets"
            f" {MCP_SDK_MAJOR}.x. An SDK major changes the wire types used by"
            f" app.py — see {MIGRATION_DOC}."
        )

    def test_tasks_extra_is_installed(self):
        """``fastmcp[tasks]`` pulls pydocket on the 3.x line."""
        metadata.version("pydocket")


class TestDeclaredConstraint:
    """pyproject.toml must keep the ceiling that makes the above true."""

    def test_fastmcp_requirement_declares_tasks_extra(self):
        req = _fastmcp_requirement()
        assert "tasks" in req.extras, (
            "fastmcp must be requested as fastmcp[tasks]: batch_execute is"
            " declared with task=True and will not register without the extra."
        )

    def test_fastmcp_requirement_excludes_next_major(self):
        req = _fastmcp_requirement()
        next_major = Version(f"{FASTMCP_MAJOR + 1}.0.0")
        assert not req.specifier.contains(next_major, prereleases=True), (
            f"pyproject.toml allows fastmcp {next_major}; the declared"
            f" constraint is {req.specifier or '(none)'}. Restore the '<"
            f"{FASTMCP_MAJOR + 1}' bound, or complete the migration in"
            f" {MIGRATION_DOC} first."
        )

    def test_fastmcp_floor_not_below_tested_baseline(self):
        """The floor must refuse versions older than the one the suite was verified on.

        Measured against a fixed version, never the installed one. CI has no
        lockfile, so the installed version follows upstream: comparing the floor
        with it failed on new FastMCP releases with nothing changed in this repo.
        """
        req = _fastmcp_requirement()
        assert not req.specifier.contains(FASTMCP_LAST_UNVERIFIED), (
            f"pyproject.toml allows fastmcp {FASTMCP_LAST_UNVERIFIED}, older than"
            " the tested baseline. Restore the floor: an install must not be able"
            " to land on a version this suite never verified."
        )

    def test_python_floor_excludes_what_the_fastmcp_floor_dropped(self):
        """A Python that the FastMCP floor refuses would install an unverified FastMCP line."""
        requires = SpecifierSet(_project()["requires-python"])
        assert not requires.contains(PYTHON_LAST_UNSUPPORTED), (
            f"requires-python {requires} admits Python {PYTHON_LAST_UNSUPPORTED}, where"
            f" fastmcp {_fastmcp_requirement().specifier} cannot be installed."
        )

    def test_classifiers_and_ci_matrix_follow_the_python_floor(self):
        requires = SpecifierSet(_project()["requires-python"])
        classified = {
            c.rsplit(" :: ", 1)[1]
            for c in _project()["classifiers"]
            if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c)
        }
        matrix = re.search(r"python-version:\s*\[([^\]]*)\]", WORKFLOW.read_text(encoding="utf-8"))
        assert matrix, f"no python-version matrix found in {WORKFLOW.name}"
        assert set(re.findall(r'"(3\.\d+)"', matrix.group(1))) == classified
        assert all(
            requires.contains(Version(v)) for v in classified
        ), f"a classifier names a Python that requires-python {requires} refuses"


def _dockerfile_instructions() -> str:
    """The Dockerfile with comment lines stripped.

    Comments legitimately *name* dependencies while explaining the rule, so
    they must not be mistaken for an install instruction.
    """
    lines = DOCKERFILE.read_text(encoding="utf-8").splitlines()
    return "\n".join(ln for ln in lines if not ln.lstrip().startswith("#"))


def _pip_install_commands(instructions: str) -> list[str]:
    """Every `pip install` invocation, with backslash continuations joined.

    Joining matters: the drifted list this module guards against lived on
    continuation lines under a single ``pip install \\``, where a per-line
    scan would never see the package names next to the command.
    """
    joined = instructions.replace("\\\n", " ")
    return [line for line in joined.splitlines() if "pip install" in line]


class TestDockerfileUsesDeclaredDependencies:
    """The image must inherit pyproject's constraints, not restate them.

    The Dockerfile used to `pip install` a hand-copied requirement list and
    then `pip install --no-deps .`, so pyproject's `dependencies` never applied
    inside the image. That list had already drifted: it carried
    `fastmcp[tasks]>=3.2.0`, silently discarding the `<4` ceiling every other
    test in this module defends, and it omitted `cryptography>=42` entirely —
    token_crypto imported only because Authlib, a transitive FastMCP
    dependency, happens to pull cryptography in. Both are the same defect: a
    second, unchecked source of truth for the dependency set.
    """

    def test_dockerfile_does_not_restate_dependency_constraints(self):
        commands = _pip_install_commands(_dockerfile_instructions())
        restated = [
            req.name
            for req in map(Requirement, _declared_dependencies())
            if any(re.search(rf"\b{re.escape(req.name)}\b", command) for command in commands)
        ]
        assert not restated, (
            f"Dockerfile pins {', '.join(restated)} itself instead of taking"
            " them from pyproject.toml. A duplicated list drifts silently —"
            " that is how cryptography went missing and how the fastmcp <"
            f"{FASTMCP_MAJOR + 1} ceiling was lost. Install the project"
            " (`pip install .`) so the declared constraints apply."
        )

    def test_dockerfile_installs_the_project_with_dependencies(self):
        """At least one `pip install` must resolve deps from the project."""
        commands = _pip_install_commands(_dockerfile_instructions())
        installs_with_deps = [command for command in commands if "--no-deps" not in command]
        assert installs_with_deps, (
            "Dockerfile never runs a dependency-resolving `pip install`."
            " Every install is --no-deps, so the image would ship without"
            " fastmcp, requests, python-dotenv or cryptography."
        )

    def test_dockerfile_discards_the_stub_build_tree(self):
        """The dependency-resolving stub must not leave a `build/` directory behind.

        The stub installs an empty `src/odoo_mcp/__init__.py`. setuptools keeps it
        in `build/lib/`, and the real install then skips `__init__.py` because the
        stub copy is newer than the COPY'd source (which keeps its host mtime). The
        image shipped an empty `__init__.py`: no `__version__`, and no handler on
        the `odoo_mcp` logger, so safety audit lines never reached stderr.
        """
        run_steps = re.split(r"(?m)^RUN ", _dockerfile_instructions())[1:]
        stub_steps = [step for step in run_steps if "touch src/odoo_mcp/__init__.py" in step]
        assert len(stub_steps) == 1, "expected exactly one stub-package step in the Dockerfile"
        cleanup = re.search(r"rm -rf ([^&\n]+)", stub_steps[0])
        assert cleanup, "the stub step must remove what it created"
        removed = cleanup.group(1).split()
        assert "build" in removed, "stub step leaves build/ behind: the real package would ship the stub __init__.py"
        assert "src" in removed
