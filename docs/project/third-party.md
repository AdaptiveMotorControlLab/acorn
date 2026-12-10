# Third-party code

ACORN builds on two upstream projects. [CEBRA](https://github.com/AdaptiveMotorControlLab/CEBRA) (Apache-2.0) is a regular dependency installed from PyPI (`cebra`); it is not redistributed with ACORN, and ACORN's additions to it are subclasses in `acorn/train/cebra_ext.py`. The XDS loader is bundled inside the package under `acorn/_vendor/` and ships in the installable wheel; it imports as `acorn._vendor.xds`. `import acorn` does not modify `sys.path`. Neither project endorses ACORN.

| Code | Upstream | License | Notes |
|---|---|---|---|
| `acorn/_vendor/xds/` | [XDS](https://github.com/limblab/xds) | No license is published upstream | The Python code only (MATLAB omitted), with a loader fix and relative imports. |

The license file and notice travel with the folder (`LICENSE.md`, `NOTICE`). The complete inventory, including the local modifications, is in [`THIRD_PARTY.md`](https://github.com/AdaptiveMotorControlLab/acorn/blob/main/THIRD_PARTY.md) in the repository.

If you use ACORN, please also cite CEBRA; see [Citing](citing.md).
