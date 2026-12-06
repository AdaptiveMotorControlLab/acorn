# Third-party code

The Apache-2.0 license at the repository root covers first-party ACORN code only
(`acorn/` excluding `acorn/_vendor/`, `tests/`, `docs/`, `examples/`).

One upstream project is vendored inside the package, as `acorn._vendor.xds`. It ships in
the installable wheel together with its license and NOTICE files. `import acorn` does not
modify `sys.path`.

[CEBRA](https://github.com/AdaptiveMotorControlLab/CEBRA) (© Mackenzie W. Mathis and
Steffen Schneider, Apache-2.0) is not vendored: it is the `cebra` dependency from PyPI
(`cebra>=0.6.1,<0.7`), and this repository does not redistribute it. Earlier versions of
ACORN shipped a modified copy under `acorn/_vendor/cebra/`. The parts of that copy ACORN
still uses are now subclasses of the released CEBRA API in `acorn/train/cebra_ext.py`: the
signed time-contrastive sampler and the loaders that use it, the L2 adversarial
single-session solver, and the `AcornCEBRA` estimator. That file adapts code from CEBRA
(`cebra.distributions.continuous.TimeContrastive`, `cebra.solver` step logic) under
Apache-2.0.

| Path | Origin | License in this repo | What ACORN changed |
| --- | --- | --- | --- |
| [`acorn/_vendor/xds/`](acorn/_vendor/xds/) | [limblab/xds](https://github.com/limblab/xds) | No license published upstream — [`LICENSE.md`](acorn/_vendor/xds/LICENSE.md), [`NOTICE`](acorn/_vendor/xds/NOTICE) | Python only (MATLAB omitted). `trial_start="gocue_time"` loader fix. Imports made relative (no `sys.path` shim). `acorn/_vendor/xds/__init__.py` is an ACORN wrapper and is not part of the upstream snapshot. |

Notes:

- `acorn/_vendor/xds/` is not covered by ACORN's license. The upstream repository
  publishes no license file, and unlicensed source is not public domain. If you need a
  redistributable license for this tree (for example for a PyPI release), obtain written
  permission from the original authors and record it in `acorn/_vendor/xds/LICENSE.md`.
- `acorn/_vendor/xds/xds_python/` bundles an Intan RHD reader (`load_intan_rhd_format.py`,
  `intanutil/`) by Michael Gibson (2015), modified by Adrian Foy (2018). It comes from the
  upstream XDS snapshot and is not authored by ACORN.

Neither project endorses ACORN. Do not relicense the vendored directory under ACORN's license.
