"""Check that the package and citation versions agree."""

import re
from pathlib import Path

import graph_geometry as gg

ROOT = Path(__file__).resolve().parents[1]


def _pyproject_version() -> str:
    text = (ROOT / "pyproject.toml").read_text()
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    assert match, "no version in pyproject.toml"
    return match.group(1)


def _citation_version() -> str:
    text = (ROOT / "CITATION.cff").read_text()
    match = re.search(r"^version:\s*([^\s#]+)", text, re.MULTILINE)
    assert match, "no version in CITATION.cff"
    return match.group(1).strip('"\'')


def test_dunder_version_matches_pyproject():
    assert gg.__version__ == _pyproject_version()


def test_citation_version_matches_pyproject():
    assert _citation_version() == _pyproject_version()
