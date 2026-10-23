# Vendored XDS (Python)

Python loader for `.mat` files stored as XDS / CDS lab recordings.

This directory is a Python-only snapshot of [limblab/xds](https://github.com/limblab/xds),
taken from a maintained fork. MATLAB sources are
omitted. Upstream code is under `xds_python/`. `__init__.py` is an Acorn wrapper so
`from acorn._vendor.xds import lab_data` works (imports inside `xds_python/` are relative).

```
acorn/_vendor/xds/
  __init__.py     Acorn package wrapper (`lab_data`)
  NOTICE          origin, modifications, license status
  LICENSE.md      this tree is not under Acorn's Apache-2.0 license
  README.md       this file
  xds_python/     upstream Python package (no MATLAB)
```

See [NOTICE](NOTICE) and [LICENSE.md](LICENSE.md) for origin and license status.
Upstream Python API notes: [`xds_python/readme.md`](xds_python/readme.md).
