"""CHANGELOG.md is the version: guards on that single source.

The newest numbered heading of CHANGELOG.md is the version of the package,
of the build and of the release tag (see 'src/daplis_wamos/_version.py').
These tests fail when a second place starts stating a version, or when the
headings are in a shape the release workflow would misread: a duplicate,
the newest one undated or not on top.

Nothing here hardcodes a version.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHANGELOG = ROOT / "CHANGELOG.md"
VERSION_FILE = next((ROOT / "src").glob("*/_version.py"))

HEADING = re.compile(r"^##\s*\[([^\]]+)\](.*)$", re.MULTILINE)
RELEASE = re.compile(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?")
DATE = re.compile(r"\s+-\s+\d{4}-\d{2}-\d{2}\s*")


def _load_version_module():
    # As a single file, the way pyproject.toml's build step loads it: this
    # must work without the package or its dependencies being importable.
    spec = importlib.util.spec_from_file_location(
        "_version_under_test", VERSION_FILE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _headings() -> list[tuple[str, str]]:
    text = re.sub(
        r"<!--.*?-->", "", CHANGELOG.read_text(encoding="utf-8"), flags=re.S
    )
    return HEADING.findall(text)


def _released() -> list[str]:
    return [name for name, _ in _headings() if name.lower() != "unreleased"]


def _key(version: str) -> tuple:
    major, minor, patch, pre, post = re.fullmatch(
        r"(\d+)\.(\d+)\.(\d+)((?:a|b|rc)\d+)?(?:\.post(\d+))?", version
    ).groups()
    # A pre-release sorts before its final release; a, b, rc sort by letter.
    letters = pre.rstrip("0123456789") if pre else "z"
    stage = (letters, int(pre[len(letters) :])) if pre else ("z", 0)
    return int(major), int(minor), int(patch), stage, int(post or 0)


def test_version_is_the_newest_changelog_heading():
    version = _load_version_module().__version__
    released = _released()
    base = released[0] if released else "0.0.0"
    assert version in (base, base + "+unreleased")


def test_unreleased_notes_mark_the_version():
    read = _load_version_module().version_from_changelog
    head = "# Changelog\n\n"
    assert read(head + "## [1.2.0] - 2026-01-31\n\n- a\n") == "1.2.0"
    assert (
        read(head + "## [Unreleased]\n\n## [1.2.0] - 2026-01-31\n\n- a\n")
        == "1.2.0"
    )
    assert (
        read(
            head + "## [Unreleased]\n\n### Added\n\n## [1.2.0] - 2026-01-31\n"
        )
        == "1.2.0"
    ), "empty subheadings are the blank form, not notes"
    assert (
        read(head + "## [Unreleased]\n\n- b\n\n## [1.2.0] - 2026-01-31\n")
        == "1.2.0+unreleased"
    )
    assert read(head + "## [Unreleased]\n\n- b\n") == "0.0.0+unreleased"
    assert (
        read(
            head
            + "<!-- ## [9.9.9] - 2026-01-31 -->\n## [1.2.0] - 2026-01-31\n"
        )
        == "1.2.0"
    )


def test_unreleased_comes_first():
    names = [name.lower() for name, _ in _headings()]
    assert "unreleased" not in names[1:], (
        "'## [Unreleased]' must be the top section"
    )


def test_released_headings_are_versions():
    bad = [v for v in _released() if not RELEASE.fullmatch(v)]
    assert not bad, f"headings that are not MAJOR.MINOR.PATCH: {bad}"


def test_newest_release_has_a_date():
    # Only the newest: it is the one about to ship. Old sections keep
    # whatever they were released with.
    numbered = [h for h in _headings() if h[0].lower() != "unreleased"]
    if numbered:
        name, rest = numbered[0]
        assert DATE.fullmatch(rest), (
            f"'## [{name}]{rest}' needs its date: '## [{name}] - YYYY-MM-DD'"
        )


def test_no_version_is_listed_twice():
    released = _released()
    twice = sorted({v for v in released if released.count(v) > 1})
    assert not twice, f"versions with more than one heading: {twice}"


def test_newest_version_is_on_top():
    released = [v for v in _released() if RELEASE.fullmatch(v)]
    if released:
        assert released[0] == max(released, key=_key), (
            "the first numbered heading is taken as the current version, "
            "so the newest must be on top"
        )


def test_no_other_file_states_a_version():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    project = pyproject.split("[project]", 1)[1].split("\n[", 1)[0]
    assert not re.search(r"^version\s*=", project, re.MULTILINE), (
        "pyproject.toml must not carry a version; it is read from CHANGELOG.md"
    )
    init = (VERSION_FILE.parent / "__init__.py").read_text(encoding="utf-8")
    assert not re.search(r"^__version__\s*=\s*['\"]", init, re.MULTILINE), (
        "__init__.py must import __version__ from _version.py, not state one"
    )


def test_changelog_ships_in_the_sdist():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert re.search(
        r"^include\s+CHANGELOG\.md\s*$", manifest, re.MULTILINE
    ), "the build reads the version from CHANGELOG.md, so the sdist needs it"
