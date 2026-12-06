"""Sphinx config for the ACORN documentation.

Build locally::

    uv pip install -e ".[docs]"
    python -m sphinx -W -b html docs docs/_build/html
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from docutils import nodes
from pydantic import BaseModel

_DOCS = Path(__file__).resolve().parent
_ROOT = _DOCS.parent

# -- Project ---------------------------------------------------------------

project = "ACORN"
author = "ACORN contributors"
copyright = "2026, ACORN contributors"
release = "0.1.0"
version = "0.1.0"

_GITHUB = "https://github.com/AdaptiveMotorControlLab/acorn"

# -- Extensions ------------------------------------------------------------

extensions = [
    "myst_nb",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinxcontrib.mermaid",
    "sphinxext.opengraph",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
]

root_doc = "index"
exclude_patterns = [
    "_build",
    "plan-runs",
    "investigations",
    "Thumbs.db",
    ".DS_Store",
    "**.ipynb_checkpoints",
    "**-readme.gif",  # README-only (docs/_static/media); the site plays the mp4 clips
]

# -- MyST / notebooks ------------------------------------------------------

myst_enable_extensions = [
    "colon_fence",
    "dollarmath",
    "deflist",
    "attrs_inline",
    "attrs_block",
]
myst_heading_anchors = 3
myst_fence_as_directive = ["mermaid"]

nb_execution_mode = "off"
nb_merge_streams = True
# Prefer stored PNG/SVG over matplotlib text/plain reprs when both exist.
nb_mime_priority_overrides = [
    ("html", "image/png", 10),
    ("html", "image/svg+xml", 20),
]
# The figure notebooks fold their code (cell tag ``hide-input``) under this toggle.
nb_code_prompt_show = "Show the code"
nb_code_prompt_hide = "Hide the code"

# -- Autodoc / napoleon ----------------------------------------------------

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True

autodoc_typehints = "description"
autodoc_class_signature = "separated"
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": False,
    "exclude-members": (
        "model_config, model_computed_fields, model_extra, model_fields, "
        "model_fields_set, model_post_init, construct, copy, dict, json, "
        "parse_obj, parse_raw, parse_file, schema, schema_json, validate, "
        "from_orm, update_forward_refs, model_dump, model_dump_json, "
        "model_validate, model_validate_json, model_rebuild, model_parametrized_name, "
        "model_construct, to_legacy_dict"
    ),
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "torch": ("https://pytorch.org/docs/stable/", None),
}
intersphinx_timeout = 10

# -- HTML ------------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = "ACORN"
html_static_path = ["_static"]
html_css_files = [
    "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800"
    "&family=JetBrains+Mono:wght@400;500;600&display=swap",
    "acorn.css",
    "notebooks.css",
]
# acorn-video.js plays the short animations (``video.acorn-video``) only while they
# are on screen; acorn-reveal.js fades the landing-page sections in as they scroll
# into view (a no-op under reduced motion; see _templates/layout.html).
html_js_files = [
    ("acorn-video.js", {"defer": "defer"}),
    ("acorn-reveal.js", {"defer": "defer"}),
]
html_favicon = "_static/brand/favicon.ico"
html_copy_source = True
html_show_sourcelink = False
templates_path = ["_templates"]

# The site is dark-only: no theme switcher, ``default_mode`` is "dark", and
# ``_templates/layout.html`` pins the theme attributes and stored mode to dark
# in <head> before first paint. ``_templates/navbar-logo.html`` emits one logo
# (the wordmark image alone; the theme's ``logo.text`` is deliberately unset).
html_theme_options = {
    "logo": {
        "image_light": "_static/brand/acorn-wordmark-nav.webp",
        "image_dark": "_static/brand/acorn-wordmark-nav.webp",
        "alt_text": "ACORN",
    },
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["navbar-icon-links"],
    "navbar_persistent": ["search-button-field"],
    "navbar_align": "left",
    "header_links_before_dropdown": 8,
    "icon_links": [
        {
            "name": "GitHub",
            "url": _GITHUB,
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        }
    ],
    "show_nav_level": 1,
    "navigation_depth": 3,
    "show_toc_level": 2,
    "collapse_navigation": False,
    "secondary_sidebar_items": ["page-toc"],
    "footer_start": ["acorn-footer"],
    "footer_center": [],
    "footer_end": [],
    "back_to_top_button": True,
    # Dark-only: the "light" slot uses the same dark style, so no light syntax CSS ships.
    "pygments_light_style": "github-dark",
    "pygments_dark_style": "github-dark",
}

html_sidebars = {
    "index": [],
    "**": ["sidebar-nav-bs"],
}

html_context = {"default_mode": "dark"}

# -- Social cards ----------------------------------------------------------

ogp_site_url = "https://adaptivemotorcontrollab.github.io/acorn/"
ogp_description_length = 200
ogp_image = ogp_site_url + "_static/brand/acorn-og.jpg"
ogp_image_alt = "ACORN: a zebra-striped wordmark whose O is an acorn"
ogp_custom_meta_tags = ['<meta name="twitter:card" content="summary_large_image">']

# The build must pass with ``-W``; keep this list empty unless a warning is understood.
suppress_warnings: list[str] = ["design.card_legacy"]

# -- Notebook staging ------------------------------------------------------
#
# ``examples/notebooks/*.ipynb`` is copied into ``docs/demos/notebooks/`` and
# ``examples/figures/*.ipynb`` into ``docs/figures/notebooks/`` (both gitignored)
# at build time, so the notebooks have one source of truth.
# Every notebook found is staged; nothing is hard-coded except the *planned*
# demo names below. A planned demo without a notebook yet gets a "coming soon"
# stub page so that the gallery links resolve.

_PLANNED_DEMOS = {
    "demo_macaque_com": "Macaque motor decoding on CO-M",
    "demo_macaque_multi": "ACORN-Multi on the four macaque motor datasets",
    "demo_perich_single": "Perich reaching, one session",
    "demo_perich_multi": "Perich reaching, many sessions with ACORN-Multi",
    "demo_nlp21": "Handwriting decoding on NLP21",
    "demo_nlp21_lm": "NLP21 with language-model rescoring",
    "demo_language_multi": "ACORN-Multi on the four language datasets",
    "demo_hippocampus_single": "Beyond the manuscript: rat hippocampus, one rat",
    "demo_hippocampus_multi": "Beyond the manuscript: rat hippocampus, four rats",
    "demo_hippocampus_fast": "Beyond the manuscript: fast multi-session training, four rats",
    "demo_nlp10_realtime": "Beyond the manuscript: handwriting decoding in real time",
}

_ACORN_COLAB = os.environ.get("ACORN_DOCS_COLAB", "").strip() == "1"
_COLAB_NB_ROOT = "https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks"

_TQDM_LINE = re.compile(r"(?:it/s|\?it/s|%\|)")
_DOCS_PAGE_HREF = re.compile(r"\]\((?:\.\./)+docs/([^)\s]+\.md)\)|\]\(/docs/([^)\s]+\.md)\)")


def _rewrite_docs_page_hrefs(text: str) -> str:
    """Map repo-root ``/docs/foo.md`` links in notebooks to the Sphinx page ``/foo.md``."""
    return _DOCS_PAGE_HREF.sub(lambda m: f"](/{m.group(1) or m.group(2)})", text)


def _stream_text(out: dict) -> str:
    text = out.get("text", "")
    return "".join(text) if isinstance(text, list) else str(text)


def _mime_blob(data: dict, mime: str) -> str:
    value = data.get(mime, "")
    if isinstance(value, list):
        return "".join(str(part) for part in value)
    return "" if value is None else str(value)


def _output_has_image(out: dict) -> bool:
    data = out.get("data")
    if not isinstance(data, dict):
        return False
    return any(
        mime in data and _mime_blob(data, mime).strip() for mime in ("image/png", "image/svg+xml")
    )


def _is_matplotlib_repr_only(out: dict) -> bool:
    """True when the output is only a Figure/Axes text repr (no image mime)."""
    if out.get("output_type") not in {"execute_result", "display_data"}:
        return False
    if _output_has_image(out):
        return False
    data = out.get("data") if isinstance(out.get("data"), dict) else {}
    text = _mime_blob(data, "text/plain")
    return any(marker in text for marker in ("Figure size", "[<Figure", "Axes"))


def _sanitize_notebook(nb: dict) -> dict:
    """Collapse tqdm stderr; drop Figure-repr-only outputs; never drop PNG/SVG."""
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            src = cell.get("source", "")
            if isinstance(src, list):
                cell["source"] = [_rewrite_docs_page_hrefs(part) for part in src]
            elif isinstance(src, str):
                cell["source"] = _rewrite_docs_page_hrefs(src)
            continue
        if cell.get("cell_type") != "code":
            continue
        kept: list[dict] = []
        last_tqdm = None
        n_tqdm = 0
        for out in cell.get("outputs") or []:
            if out.get("output_type") == "stream":
                out.setdefault("name", "stdout")
                text = _stream_text(out)
                if out.get("name") == "stderr" and _TQDM_LINE.search(text):
                    last_tqdm = text.strip().splitlines()[-1] if text.strip() else text.strip()
                    n_tqdm += 1
                    continue
            elif _is_matplotlib_repr_only(out):
                continue
            kept.append(out)
        if n_tqdm and last_tqdm:
            kept.append(
                {
                    "output_type": "stream",
                    "name": "stderr",
                    "text": [f"[training progress: {n_tqdm} updates] {last_tqdm}\n"],
                }
            )
        cell["outputs"] = kept
    return nb


def _stub_notebook(name: str, title: str) -> dict:
    text = (
        f"# {title}\n\n"
        "```{note}\nThis demo notebook is coming soon. "
        "See the [demo gallery](../index.md) for the notebooks that are available now.\n```\n"
    )
    return {
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _stage_notebooks(src_dir: Path, dest_dir: Path, planned: dict[str, str]) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    staged: set[str] = set()
    for src in sorted(src_dir.glob("*.ipynb")):
        stem = src.stem
        nb = json.loads(src.read_text(encoding="utf-8"))
        (dest_dir / f"{stem}.ipynb").write_text(
            json.dumps(_sanitize_notebook(nb)), encoding="utf-8"
        )
        staged.add(stem)
    for stem, title in planned.items():
        if stem not in staged:
            stub = _stub_notebook(stem, title)
            (dest_dir / f"{stem}.ipynb").write_text(json.dumps(stub), encoding="utf-8")
            staged.add(stem)
    for leftover in dest_dir.glob("*.ipynb"):
        if leftover.stem not in staged:
            leftover.unlink()


_stage_notebooks(_ROOT / "examples" / "notebooks", _DOCS / "demos" / "notebooks", _PLANNED_DEMOS)
_stage_notebooks(_ROOT / "examples" / "figures", _DOCS / "figures" / "notebooks", {})


# -- Hooks -----------------------------------------------------------------


def _pydantic_field_docs(app, what, name, obj, options, lines):
    """List pydantic fields (with their descriptions) under each config class."""
    if what != "class" or not isinstance(obj, type):
        return
    try:
        if not issubclass(obj, BaseModel):
            return
    except TypeError:
        return
    fields = getattr(obj, "model_fields", None)
    if not fields:
        return
    if any(line.strip() == "Attributes" for line in lines):
        return
    lines.append("")
    lines.append("Attributes")
    lines.append("----------")
    for field_name, field in fields.items():
        desc = field.description or ""
        lines.append(field_name)
        lines.append(f"    {desc}" if desc else "    ")


def _notebook_chrome(app, doctree, docname):
    """Optionally add an Open-in-Colab badge at the top of each demo notebook page."""
    if not _ACORN_COLAB or not docname.startswith("demos/notebooks/"):
        return
    stem = docname.rsplit("/", 1)[-1]
    if stem == "demo_nlp21_lm":  # runs in Docker, which Colab never has: no badge
        return
    url = f"{_COLAB_NB_ROOT}/{stem}.ipynb"
    badge = (
        f'<p class="acorn-colab"><a href="{url}">'
        '<img alt="Open in Colab" '
        'src="https://colab.research.google.com/assets/colab-badge.svg"></a></p>'
    )
    doctree.insert(0, nodes.raw("", badge, format="html"))


def setup(app):
    app.connect("autodoc-process-docstring", _pydantic_field_docs)
    app.connect("doctree-resolved", _notebook_chrome)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
