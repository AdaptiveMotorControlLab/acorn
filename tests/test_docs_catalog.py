"""The docs sources are consistent: every page is in the navigation, links resolve, tables match code.

These are static checks on ``docs/**/*.md``. They do not build the site (the docs workflow does).
"""

from __future__ import annotations

import re
from collections import deque
from pathlib import Path

from acorn import list_datasets, list_recipes
from acorn.data.registry import dataset_paper_name

_REPO = Path(__file__).resolve().parents[1]
_DOCS = _REPO / "docs"
_NOTEBOOKS = _REPO / "examples" / "notebooks"
_FIGURES = _REPO / "examples" / "figures"
_NOT_PAGES = {"plan-runs", "investigations", "_build", "_static", "_templates"}

# ----------------------------------------------------------------------------- parsing


def _page_files() -> list[Path]:
    return sorted(
        path
        for path in _DOCS.rglob("*.md")
        if not _NOT_PAGES & set(path.relative_to(_DOCS).parts)
        and path.relative_to(_DOCS).parts[:2] != ("demos", "notebooks")
    )


def _key(path: Path) -> str:
    return path.relative_to(_DOCS).with_suffix("").as_posix()


_FENCE_OPEN = re.compile(r"^(?P<fence>`{3,}|:{3,})\s*(?P<info>.*)$")


def _blocks(text: str):
    """Yield ``(fence_char, info, body)`` for every fenced block, innermost first is not needed."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        match = _FENCE_OPEN.match(lines[i].strip())
        if not match:
            i += 1
            continue
        fence, info = match["fence"], match["info"].strip()
        j = i + 1
        while j < len(lines) and not (
            lines[j].strip().startswith(fence[0] * len(fence))
            and set(lines[j].strip()) == {fence[0]}
        ):
            j += 1
        yield fence[0], info, "\n".join(lines[i + 1 : j])
        i = j + 1


def _toctree_entries(path: Path) -> list[tuple[str, bool]]:
    """``(target, is_glob)`` for every entry of every toctree in a page."""
    entries: list[tuple[str, bool]] = []
    text = path.read_text(encoding="utf-8")
    for _fence, info, body in _blocks(text):
        if info != "{toctree}":
            continue
        options = [line.strip() for line in body.splitlines() if line.strip().startswith(":")]
        is_glob = ":glob:" in options
        for line in body.splitlines():
            line = line.strip()
            if not line or line.startswith(":"):
                continue
            target = re.search(r"<([^>]+)>\s*$", line)
            entries.append((target.group(1) if target else line, is_glob))
    return entries


def _resolve_page(page: Path, target: str) -> list[str]:
    """Page keys a toctree entry points to ([] when it is external or a notebook)."""
    if target.startswith(("http://", "https://")) or target == "self":
        return []
    base = _DOCS if target.startswith("/") else page.parent
    path = (base / target.lstrip("/")).resolve()
    if "*" in target:
        return [_key(p) for p in sorted(path.parent.glob(path.name + ".md")) if p in _page_files()]
    candidate = path.with_suffix(".md") if path.suffix != ".md" else path
    return [_key(candidate)] if candidate.is_file() else [path.relative_to(_DOCS).as_posix()]


# ------------------------------------------------------------------------ navigation


def _navigation() -> tuple[set[str], list[str]]:
    """Pages reachable from the root toctree, and the toctree entries that resolve to nothing."""
    pages = {_key(p): p for p in _page_files()}
    seen: set[str] = set()
    missing: list[str] = []
    queue = deque(["index"])
    while queue:
        key = queue.popleft()
        if key in seen:
            continue
        seen.add(key)
        page = pages[key]
        for target, _is_glob in _toctree_entries(page):
            for resolved in _resolve_page(page, target):
                if resolved in pages:
                    queue.append(resolved)
                elif not resolved.startswith("demos/notebooks/") and not (
                    resolved.startswith("figures/notebooks/")
                    and (_FIGURES / f"{resolved.rsplit('/', 1)[1]}.ipynb").is_file()
                ):
                    missing.append(f"{key}.md -> {target}")
    return seen, missing


def test_the_root_page_exists():
    assert (_DOCS / "index.md").is_file()


def test_every_toctree_entry_points_to_a_page():
    _, missing = _navigation()
    assert not missing, "toctree entries that do not exist:\n" + "\n".join(missing)


def test_every_docs_page_is_in_a_toctree():
    reachable, _ = _navigation()
    orphans = sorted(_key(p) for p in _page_files() if _key(p) not in reachable)
    assert not orphans, "pages that are not reachable from the root toctree:\n" + "\n".join(orphans)


# ------------------------------------------------------------------------------ links

_MD_LINK = re.compile(r"!?\[[^\]\n]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_HTML_REF = re.compile(r"""\b(?:href|src)\s*=\s*["']([^"']+)["']""")
_DOC_ROLE = re.compile(r"\{doc\}`(?:[^`<]*<)?([^`>]+)>?`")
_OPTION_LINK = re.compile(r"^:(?:link|img-top|img-bottom|figure-image):\s*(\S+)", re.M)
_INLINE_CODE = re.compile(r"`[^`\n]+`")


def _prose(text: str) -> str:
    """The page without literal code blocks and inline code, where links are not links."""
    for fence, info, body in _blocks(text):
        if fence == "`" and not info.startswith("{"):
            text = text.replace(body, "")
    return _INLINE_CODE.sub("", text)


def _links(path: Path) -> list[tuple[int, str]]:
    text = path.read_text(encoding="utf-8")
    prose = _prose(text)
    found: list[tuple[int, str]] = []
    for pattern in (_MD_LINK, _HTML_REF, _DOC_ROLE, _OPTION_LINK):
        for match in pattern.finditer(prose):
            line = (
                text[: text.find(match.group(0))].count("\n") + 1 if match.group(0) in text else 0
            )
            found.append((line, match.group(1)))
    return found


def _external(target: str) -> bool:
    return target.startswith(
        ("http://", "https://", "mailto:", "#", "tel:", "data:", "javascript:")
    )


def _link_resolves(page: Path, target: str) -> bool:
    target = re.split(r"[#?]", target, maxsplit=1)[0]
    if not target:
        return True
    base = _DOCS if target.startswith("/") else page.parent
    path = (base / target.lstrip("/")).resolve()
    if path.suffix in {".html", ""}:  # a page: a source file, a directory index or a doc name
        stem = path.with_suffix("")
        if stem.with_suffix(".md").is_file() or (stem / "index.md").is_file():
            return True
    if path.is_file():
        return True
    # Demo notebooks are copied into docs/demos/notebooks/ at build time from examples/.
    if path.parent == _DOCS / "demos" / "notebooks":
        return (_NOTEBOOKS / f"{path.stem}.ipynb").is_file()
    # The figure notebooks likewise come from examples/figures/.
    if path.parent == _DOCS / "figures" / "notebooks":
        return (_FIGURES / f"{path.stem}.ipynb").is_file()
    return False


def test_internal_links_resolve():
    broken: list[str] = []
    for page in _page_files():
        for line, target in _links(page):
            if not _external(target) and not _link_resolves(page, target):
                broken.append(f"{page.relative_to(_REPO)}:{line}: {target}")
    assert not broken, "internal links that do not resolve:\n" + "\n".join(broken)


# ------------------------------------------------------------ tables match the registry

_DATA_SOURCES = _DOCS / "guides" / "data-sources.md"
_MOTOR = _DOCS / "guides" / "motor-datasets.md"
_LANGUAGE = _DOCS / "guides" / "language-datasets.md"
_CUSTOMIZE = _DOCS / "guides" / "customize-the-model.md"


def test_data_sources_lists_every_non_perich_dataset_key():
    text = _DATA_SOURCES.read_text(encoding="utf-8")
    live = list_datasets()
    assert "demo" not in live
    missing = [key for key in live if not key.startswith("perich_") and f"`{key}`" not in text]
    assert not missing, f"dataset keys missing from {_DATA_SOURCES.name}: {missing}"


def test_motor_guide_covers_every_perich_group():
    text = _MOTOR.read_text(encoding="utf-8")
    groups = {key.rsplit("_", 1)[0] for key in list_datasets() if key.startswith("perich_")}
    assert groups
    missing = [group for group in groups if f"`{group}_1`" not in text]
    assert not missing, f"Perich groups missing from {_MOTOR.name}: {missing}"


def test_guides_use_the_paper_name_of_every_dataset():
    text = _MOTOR.read_text(encoding="utf-8") + _LANGUAGE.read_text(encoding="utf-8")
    keys = [k for k in list_datasets() if not k.startswith(("perich_", "hippo_"))]
    missing = [dataset_paper_name(key) for key in keys if dataset_paper_name(key) not in text]
    assert not missing, f"paper dataset names missing from the dataset guides: {missing}"


def test_customize_guide_lists_every_recipe():
    text = _CUSTOMIZE.read_text(encoding="utf-8")
    live = list_recipes()
    missing = [name for name in live if f"`{name}`" not in text]
    assert not missing, f"recipes missing from {_CUSTOMIZE.name}: {missing}"
    assert live == sorted(live)


def test_demo_gallery_links_every_notebook():
    gallery = (_DOCS / "demos" / "index.md").read_text(encoding="utf-8")
    notebooks = sorted(path.stem for path in _NOTEBOOKS.glob("*.ipynb"))
    assert notebooks, "no demo notebooks found"
    missing = [name for name in notebooks if f"notebooks/{name}" not in gallery]
    assert not missing, f"notebooks missing from the demo gallery: {missing}"
