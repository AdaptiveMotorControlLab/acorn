# Third-party code

The Apache-2.0 license at the repository root covers first-party ACORN code only
(`acorn/` excluding `acorn/_vendor/`, `tests/`, `docs/`, `examples/`).

Two upstream projects are vendored inside the package, as `acorn._vendor.cebra` and
`acorn._vendor.xds`. They ship in the installable wheel together with their license and
NOTICE files, and they are not separate PyPI dependencies. `import acorn` does not
modify `sys.path`.

| Path | Origin | License in this repo | What ACORN changed |
| --- | --- | --- | --- |
| [`acorn/_vendor/cebra/`](acorn/_vendor/cebra/) | [AdaptiveMotorControlLab/CEBRA](https://github.com/AdaptiveMotorControlLab/CEBRA) (Mackenzie W. Mathis and Steffen Schneider, v0.4.0+) | Apache-2.0 — [`LICENSE.md`](acorn/_vendor/cebra/LICENSE.md), [`NOTICE`](acorn/_vendor/cebra/NOTICE) | Drifted local fork (encoder / multi-session / loaders). `pkg_resources` replaced with `packaging.version`. Imports rewritten to `acorn._vendor.cebra`. Pruned: dataset zoo (`cebra.datasets`), CLI, grid search, DeepLabCut / Plotly / Matplotlib integrations. Not reconciled with a PyPI CEBRA release. |
| [`acorn/_vendor/xds/`](acorn/_vendor/xds/) | [limblab/xds](https://github.com/limblab/xds) | No license published upstream — [`LICENSE.md`](acorn/_vendor/xds/LICENSE.md), [`NOTICE`](acorn/_vendor/xds/NOTICE) | Python only (MATLAB omitted). `trial_start="gocue_time"` loader fix. Imports made relative (no `sys.path` shim). `acorn/_vendor/xds/__init__.py` is an ACORN wrapper and is not part of the upstream snapshot. |

Notes:

- `acorn/_vendor/cebra/` is not the PyPI `cebra` package. CEBRA is © Mackenzie W. Mathis
  and Steffen Schneider and is licensed under Apache-2.0; the full license text is in
  `acorn/_vendor/cebra/LICENSE.md`.
- `acorn/_vendor/xds/` is not covered by ACORN's license. The upstream repository
  publishes no license file, and unlicensed source is not public domain. If you need a
  redistributable license for this tree (for example for a PyPI release), obtain written
  permission from the original authors and record it in `acorn/_vendor/xds/LICENSE.md`.
- `acorn/_vendor/xds/xds_python/` bundles an Intan RHD reader (`load_intan_rhd_format.py`,
  `intanutil/`) by Michael Gibson (2015), modified by Adrian Foy (2018). It comes from the
  upstream XDS snapshot and is not authored by ACORN.

Neither project endorses ACORN. Do not relicense these directories under ACORN's license.
