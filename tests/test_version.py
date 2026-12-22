"""The version is written in one place, and a build can be named exactly.

The same guards as gently's: one literal (`gently_perception/_version.py`),
which pyproject derives and `__init__` re-exports, and a `build_id()` that is
that version plus what has landed on `main` since it last changed.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = "gently_perception/_version.py"


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def test_pyproject_derives_the_version() -> None:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert cfg["project"].get("version") is None, "pyproject.toml has a hardcoded version again"
    assert "version" in cfg["project"].get("dynamic", [])
    assert cfg["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "gently_perception._version.__version__"
    }


def test_init_re_exports_and_never_redeclares() -> None:
    src = (ROOT / "gently_perception" / "__init__.py").read_text(encoding="utf-8")
    assert "from ._version import" in src
    assert not re.search(r"^__version__\s*=", src, re.M), "__init__.py redeclares the version"


def test_version_module_has_no_top_level_imports() -> None:
    """setuptools falls back to importing this file; it must need nothing."""
    src = (ROOT / VERSION_FILE).read_text(encoding="utf-8")
    toplevel = [
        line
        for line in src.splitlines()
        if line.startswith(("import ", "from ")) and not line.startswith("from __future__")
    ]
    assert not toplevel, f"{VERSION_FILE} grew top-level imports: {toplevel}"


def test_build_id_extends_the_version() -> None:
    from gently_perception import __version__, build_id

    assert re.match(r"^\d+\.\d+$", __version__), f"{__version__!r} is not MAJOR.MINOR"
    extra = build_id().removeprefix(__version__)
    assert build_id().startswith(__version__)
    assert extra == "" or re.match(r"^\.\d+(\+local)?$", extra), f"unexpected suffix {extra!r}"


def test_the_number_is_what_landed_on_main_since_the_version_changed() -> None:
    """In this checkout: the count git gives, and `+local` unless the tree is
    exactly a commit on a remote's main."""
    from gently_perception import __version__, build_commit, build_date, build_id

    if _git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        assert build_id() == __version__  # nothing to count
        return
    head = _git("rev-parse", "HEAD").stdout.strip()
    commit = build_commit()
    assert commit and head.startswith(commit.removesuffix("-dirty"))
    assert build_date()
    refs = _git("for-each-ref", "--format=%(refname)", "refs/remotes/*/main").stdout.split()
    on_main = any(head in _git("rev-list", "--first-parent", r).stdout.split() for r in refs)
    clean = _git("diff", "--quiet", "HEAD").returncode == 0
    assert build_id().endswith("+local") != (on_main and clean)
    if on_main:
        touched = _git("log", "--first-parent", "--format=%H", "--", VERSION_FILE).stdout.split()
        # None while the file has never been committed on main: counted from the beginning.
        bump = next(
            (
                c
                for c in touched
                if "\n+__version__ = " in _git("diff", f"{c}^", c, "--", VERSION_FILE).stdout
            ),
            None,
        )
        span = f"{bump}..HEAD" if bump else "HEAD"
        count = _git("rev-list", "--count", "--first-parent", span).stdout.strip()
        assert build_id().removesuffix("+local") == f"{__version__}.{count}"
