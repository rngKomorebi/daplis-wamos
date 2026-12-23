"""The version of daplis_wamos, read from CHANGELOG.md.

CHANGELOG.md is the only place a version number is written. Its newest
numbered heading, ``## [1.2.3] - 2026-01-31``, is the version: of the
package, of the build, and of the tag the release workflow creates. To
release, rename ``## [Unreleased]`` to that heading and merge to main.
Nothing else is edited by hand - not this file, not ``__init__.py``, not
``pyproject.toml``.

Where the version is read from, in this order:

1. the CHANGELOG.md bundled in a PyInstaller executable;
2. the CHANGELOG.md at the root of a source checkout (so an editable install
   follows the changelog without being reinstalled, and a build takes its
   version from the tree it is built from);
3. the installed distribution's metadata, which the build filled in from 2.

While ``## [Unreleased]`` holds notes, the version carries a ``+unreleased``
suffix (``1.2.3+unreleased``): the tree is no longer the 1.2.3 release, and
the release workflow ships nothing until the notes are given a number.

This module imports only the standard library and nothing from the package.
``pyproject.toml`` loads it as a single file at build time, before any
dependency is installed. Run it to print the version::

    python src/daplis_wamos/_version.py
"""

from __future__ import annotations

import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

__all__ = ["__version__", "version_from_changelog"]

#: Name of the distribution in pyproject.toml's ``[project] name``.
_DISTRIBUTION = "daplis_wamos"

# '## [1.2.3] - 2026-01-31', also with a1 / b1 / rc1 or .post1 appended.
_RELEASE = re.compile(
    r"^##\s*\[(\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?(?:\.post\d+)?)\]", re.MULTILINE
)
_UNRELEASED = re.compile(
    r"^##\s*\[Unreleased\][^\n]*\n(.*?)(?=^##\s*\[|\Z)",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def version_from_changelog(text: str) -> str | None:
    """Return the version a changelog states.

    Parameters
    ----------
    text : str
        Full contents of CHANGELOG.md.

    Returns
    -------
    str or None
        The newest numbered heading, with ``+unreleased`` appended when the
        ``[Unreleased]`` section holds notes. ``0.0.0+unreleased`` when
        nothing has been released yet. None when the text has neither a
        numbered nor an ``[Unreleased]`` heading.
    """
    text = _COMMENT.sub("", text)
    release = _RELEASE.search(text)
    unreleased = _UNRELEASED.search(text)
    # Empty '### Added' headings are the blank form, not notes.
    pending = unreleased is not None and any(
        line.strip() and not line.lstrip().startswith("#")
        for line in unreleased.group(1).splitlines()
    )
    if release is None:
        return "0.0.0+unreleased" if unreleased is not None else None
    return release.group(1) + ("+unreleased" if pending else "")


def _changelog_files() -> list[Path]:
    """List the places a CHANGELOG.md that belongs to this code can be."""
    files = []
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:  # running from a PyInstaller executable
        files.append(Path(bundle) / "CHANGELOG.md")
    # src/<package>/_version.py -> the repository root. Only with a
    # pyproject.toml beside it: installed, two folders up is the
    # interpreter's 'Lib', and a stray CHANGELOG.md there is not ours.
    root = Path(__file__).resolve().parents[2]
    if (root / "pyproject.toml").is_file():
        files.append(root / "CHANGELOG.md")
    return files


def _read_version() -> str:
    for path in _changelog_files():
        try:
            found = version_from_changelog(path.read_text(encoding="utf-8"))
        except OSError:
            continue
        if found:
            return found
    try:
        return version(_DISTRIBUTION)
    except PackageNotFoundError:  # not installed, no changelog within reach
        return "0.0.0+unknown"


__version__ = _read_version()

if __name__ == "__main__":
    print(__version__)
