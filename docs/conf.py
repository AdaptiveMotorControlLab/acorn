"""Sphinx config for optional local HTML (``uv pip install -e ".[docs]"``)."""

from __future__ import annotations

import sys
from pathlib import Path

from pydantic import BaseModel

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

project = "Acorn"
copyright = "2026, acorn contributors"
author = "acorn contributors"
release = "0.1.0"
version = "0.1.0"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinxcontrib.mermaid",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"
exclude_patterns = [
    "_build",
    "plan-runs",
    "investigations",
    "Thumbs.db",
    ".DS_Store",
]

myst_enable_extensions = []
myst_heading_anchors = 2
myst_fence_as_directive = ["mermaid"]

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

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_copy_source = True
templates_path = ["_templates"]
html_title = "Acorn"
html_theme_options = {
    "header_links_before_dropdown": 5,
    "navbar_align": "left",
    "navbar_persistent": ["search-button-field"],
    "show_nav_level": 1,
    "navigation_depth": 2,
    "show_toc_level": 2,
    "logo": {"text": "Acorn"},
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/alijabbari00/acorn",
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        }
    ],
    "footer_start": ["copyright", "footer_project"],
}

suppress_warnings = ["toc.not_included"]

_SECTION_TOCS: dict[str, str] = {
    "index": """
```{toctree}
:hidden:
:maxdepth: 2

start/index
learn/index
guides/index
demos/index
api/index
```
""",
    "start/index": """
```{toctree}
:hidden:
:maxdepth: 1

faq
```
""",
    "learn/index": """
```{toctree}
:hidden:
:maxdepth: 1

why-acorn
families-and-metrics
glossary
```
""",
    "guides/index": """
```{toctree}
:hidden:
:maxdepth: 2

time-bin
sequence
save-and-resume
evaluation
/language_model
datasets/index
add-a-time-bin-dataset
add-a-sequence-dataset
add-a-recipe
architecture
```
""",
    "guides/datasets/index": """
```{toctree}
:hidden:
:maxdepth: 1

dandi
figshare
drive
dryad
```
""",
    "demos/index": """
```{toctree}
:hidden:
:maxdepth: 1

reaching
hippocampus
macaque
handwriting
multi-session
scripts
```
""",
    "api/index": """
```{toctree}
:hidden:
:maxdepth: 1

training
data
recipes
evaluation
language-model
```
""",
}

_API_AUTODOC: dict[str, str] = {
    "api/training": """
```{eval-rst}
.. autofunction:: acorn.runners.dispatch.train_model
.. autoclass:: acorn.train.config.TrainConfig
.. autoclass:: acorn.train.sequence.config.SequenceTrainConfig
.. autoclass:: acorn.train.config.AdvConfig
.. autoclass:: acorn.train.result.TrainResult
.. autofunction:: acorn.train.config.set_seed
```
""",
    "api/data": """
```{eval-rst}
.. autoclass:: acorn.data.registry.DatasetSpec
.. autoclass:: acorn.data.sequence.registry.SequenceDatasetSpec
.. autofunction:: acorn.data.registry.list_datasets
.. autofunction:: acorn.data.registry.get_dataset
.. autofunction:: acorn.data.sequence.registry.get_sequence_dataset
```
""",
    "api/recipes": """
```{eval-rst}
.. autoclass:: acorn.models.registry.RecipeSpec
.. autoclass:: acorn.models.registry.SequenceRecipeSpec
.. autofunction:: acorn.models.registry.list_recipes
.. autofunction:: acorn.models.registry.get_recipe
.. autofunction:: acorn.models.registry.get_sequence_recipe
.. autofunction:: acorn.models.registry.register_recipe
.. autofunction:: acorn.models.registry.register_sequence_recipe
```
""",
    "api/evaluation": """
```{eval-rst}
.. autofunction:: acorn.eval.windowed.evaluate_r2
.. autofunction:: acorn.eval.decoder_probe.evaluate_embedding_decoders
.. autofunction:: acorn.eval.sequence.ctc_probe.evaluate_sequence_sessions
.. autofunction:: acorn.eval.sequence.export.export_all_sessions
```
""",
    "api/language-model": """
```{eval-rst}
.. autofunction:: acorn.lm.runtime.rescore_export
.. autoexception:: acorn.lm.errors.LmPrerequisiteError
```
""",
}


def _inject_sphinx_markup(app, docname, source):
    extra = _SECTION_TOCS.get(docname, "") + _API_AUTODOC.get(docname, "")
    if extra:
        source[0] = source[0] + extra


def _pydantic_field_docs(app, what, name, obj, options, lines):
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


def setup(app):
    app.connect("source-read", _inject_sphinx_markup)
    app.connect("autodoc-process-docstring", _pydantic_field_docs)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
