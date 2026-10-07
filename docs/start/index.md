# Get started

Install Acorn, confirm the test suite, then open one demo. Notebooks are the
tutorial path. Scripts are the how-to path once you know which family you want.

## Install Acorn

This repository is private. Clone it with GitHub access, then from the repo
root:

```bash
uv pip install -e ".[dev]"
pytest -q
```

`pytest -q` needs no datasets and no GPU. `uv.lock` is gitignored;
`uv sync --extra dev` is optional locally.

## Choose a demo

Pick a row from the [Demos](../demos/index.md) table.

- [FAQ](faq.md) — GPU, private repo, metrics, Dryad, own data
- [Demos](../demos/index.md) — notebook table and per-family pages

Next: [FAQ](faq.md)
