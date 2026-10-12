"""Parse-only checks for the published NLP21 notebooks."""

from __future__ import annotations

import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_NB = _REPO / "examples" / "notebooks" / "demo_nlp21.ipynb"
_LM = _REPO / "examples" / "notebooks" / "demo_nlp21_lm.ipynb"
_NEURAL_DECODER = "neural" + "Decoder"
_NOTEBOOK_ARGS = "notebook" + "_args"
_COLAB_NGRAM_REFUSE = "n-gram LM is not supported on Colab"
_ANON_CLONE = "git clone https://github.com/alijabbari00/acorn.git"
_COLAB_BADGE = "colab.research.google.com/assets/colab-badge"


def _src(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])


def _assert_ruff_source_lines(path: Path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        src = cell.get("source", [])
        assert src, f"empty cell in {path.name}"
        assert all(line.endswith("\n") for line in src[:-1])
        if cell.get("cell_type") == "code":
            assert not src[-1].endswith("\n")
        else:
            assert src[-1].endswith("\n")


def test_nlp21_notebook_trains_two_fits():
    src = _src(_NB)
    assert src.count("train_model(") == 2
    assert "nlp21" in src
    assert "n_batch=3000" in src
    assert "20000" not in src
    assert "hidden=512" in src
    assert "layers=2" in src
    assert "bidir=False" in src
    assert "lr_end=0.02" in src
    assert "periodic_eval_every=100" in src
    assert "batch_size=16" in src
    assert "AdvConfig(enabled=False)" in src
    assert "n_batch=4" not in src
    assert ".pt" not in src
    assert "output_dir" not in src
    assert "metrics.json" not in src
    assert "result_acorn" in src
    assert "result_base" in src
    assert "result_cebra" not in src
    assert "save_run" not in src
    assert "SAVE_DIR" not in src
    assert "RUN_NGRAM" not in src
    assert "RUN_DIR" not in src
    assert "ACORN_NB_" not in src
    assert "os.environ.get" not in src
    assert "pyproject.toml" not in src
    assert "sys.path.insert" not in src
    assert "CEBRA.load" not in src
    assert _NEURAL_DECODER not in src
    assert _NOTEBOOK_ARGS not in src
    assert "run_line_magic" not in src
    assert "prepare_demo" in src
    assert "plot_nlp21_greedy_reports" in src
    assert "show_nlp21_example_tables" in src
    assert "plot_sequence_train_losses" in src
    assert "plot_grouped_bars" not in src
    assert "plot_nlp21_lm_scores" not in src
    assert "rescore_sequence_result" not in src
    assert "rescore_export" not in src
    assert "demo_nlp21_lm.json" not in src
    assert "demo_nlp21_lm.png" not in src
    assert _COLAB_NGRAM_REFUSE not in src
    assert _ANON_CLONE not in src
    assert _COLAB_BADGE not in src
    nb = json.loads(_NB.read_text(encoding="utf-8"))
    plot_cells = [
        cell
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
        and "plot_nlp21_greedy_reports" in "".join(cell.get("source", []))
    ]
    assert plot_cells
    mime = [key for out in plot_cells[0].get("outputs") or [] for key in (out.get("data") or {})]
    assert "image/png" in mime
    plot_text = "".join(
        "".join(out.get("text") or [])
        if isinstance(out.get("text"), list)
        else (out.get("text") or "")
        for out in plot_cells[0].get("outputs") or []
    )
    assert "ACORN CER:" in plot_text
    assert "WER/CER" not in plot_text
    example_cells = [
        cell
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
        and "show_nlp21_example_tables" in "".join(cell.get("source", []))
    ]
    assert example_cells
    html = [key for out in example_cells[0].get("outputs") or [] for key in (out.get("data") or {})]
    assert "text/html" in html
    html_blob = "".join(
        "".join((out.get("data") or {}).get("text/html") or [])
        if isinstance((out.get("data") or {}).get("text/html"), list)
        else ((out.get("data") or {}).get("text/html") or "")
        for out in example_cells[0].get("outputs") or []
    )
    assert "text-align:left" in html_blob
    assert "|" in html_blob
    assert "width:52%" in html_blob
    assert "width:42%" in html_blob


def test_nlp21_lm_notebook_loads_pretrained_and_rescores():
    src = _src(_LM)
    assert "train_model(" not in src
    assert "RUN_NGRAM" not in src
    assert "RUN_DIR" not in src
    assert "ACORN_NB_" not in src
    assert "os.environ.get" not in src
    assert "pyproject.toml" not in src
    assert "sys.path.insert" not in src
    assert _NEURAL_DECODER not in src
    assert _NOTEBOOK_ARGS not in src
    assert "run_line_magic" not in src
    assert "prepare_demo" in src
    assert "load_pretrained" in src
    assert "nlp21-acorn" in src
    assert "nlp21-acorn-noadv" in src
    assert "infer_and_rescore" in src
    assert "plot_nlp21_rescore_reports" in src
    assert "show_nlp21_lm_example_tables" in src
    assert "plot_nlp21_lm_scores" not in src
    assert "rescore_export" not in src
    assert "demo_nlp21_lm.json" not in src
    assert "demo_nlp21_lm.png" not in src
    assert "TFGPT2LMHeadModel" in src
    assert "Hugging Face" in src
    assert "64 GiB" in src
    assert "GPT-2 XL" in src
    assert "40GB" not in src
    assert "350GB" not in src
    assert "does not ship an n-gram decoder" not in src
    assert _COLAB_NGRAM_REFUSE not in src
    assert _ANON_CLONE not in src
    assert _COLAB_BADGE not in src
    nb = json.loads(_LM.read_text(encoding="utf-8"))
    plot_cells = [
        cell
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
        and "plot_nlp21_rescore_reports" in "".join(cell.get("source", []))
    ]
    assert plot_cells
    mime = [key for out in plot_cells[0].get("outputs") or [] for key in (out.get("data") or {})]
    assert "image/png" in mime
    text = "".join(
        "".join(out.get("text") or [])
        if isinstance(out.get("text"), list)
        else (out.get("text") or "")
        for out in plot_cells[0].get("outputs") or []
    )
    assert "WER/CER:" in text
    example_cells = [
        cell
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
        and "show_nlp21_lm_example_tables" in "".join(cell.get("source", []))
    ]
    assert example_cells
    assert "".join(example_cells[0].get("source") or []) == (
        "from examples.notebooks.nb_lib import show_nlp21_lm_example_tables\n"
        "\n"
        'show_nlp21_lm_example_tables(reports["ACORN"], n=20, n_seen=109)'
    )
    html = [key for out in example_cells[0].get("outputs") or [] for key in (out.get("data") or {})]
    assert "text/html" in html
    html_blob = "".join(
        "".join((out.get("data") or {}).get("text/html") or [])
        if isinstance((out.get("data") or {}).get("text/html"), list)
        else ((out.get("data") or {}).get("text/html") or "")
        for out in example_cells[0].get("outputs") or []
    )
    assert "text-align:left" in html_blob
    assert ">WER</th>" in html_blob
    assert "|" not in html_blob.split("Prediction")[-1]
    assert "width:52%" in html_blob
    assert "width:42%" in html_blob


def test_notebooks_are_nbformat4_ruff_source_lines():
    """Match ``ruff format`` notebook cells: mid-lines end with ``\\n``; last code line does not."""
    _assert_ruff_source_lines(_NB)
    _assert_ruff_source_lines(_LM)
