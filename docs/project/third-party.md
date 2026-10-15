# Third-party code

Two upstream projects are bundled inside the package under `acorn/_vendor/` and ship in the installable wheel. They are not separate dependencies, and they import as `acorn._vendor.cebra` and `acorn._vendor.xds`. `import acorn` does not modify `sys.path`. Neither project endorses ACORN.

| Code | Upstream | License | Notes |
|---|---|---|---|
| `acorn/_vendor/cebra/` | [CEBRA](https://github.com/AdaptiveMotorControlLab/CEBRA) | Apache-2.0 | A locally modified fork (encoder, multi-session code, loaders). The dataset zoo, CLI, grid search and the DeepLabCut, Plotly and Matplotlib integrations were removed. |
| `acorn/_vendor/xds/` | [XDS](https://github.com/limblab/xds) | No license is published upstream | The Python code only (MATLAB omitted), with a loader fix and relative imports. |

The license files and notices travel with each folder (`LICENSE.md`, `NOTICE`). The complete inventory, including the local modifications, is in [`THIRD_PARTY.md`](https://github.com/AdaptiveMotorControlLab/acorn/blob/main/THIRD_PARTY.md) in the repository.

If you use ACORN, please also cite CEBRA; see [Citing](citing.md).
