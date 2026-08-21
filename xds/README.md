# Vendored XDS (Python)

Python loader for `.mat` files stored as XDS / CDS lab recordings.

Layout (kept so `acorn.utils.xds_path` can put `xds_python/` on `sys.path`
and `from xds import lab_data` keeps working):

```
xds/
  NOTICE          origin, modifications, license status
  LICENSE.md      this tree is not under Acorn MIT
  README.md       this file
  xds_python/     upstream Python package (no MATLAB)
```

Usage from Acorn is `acorn.utils.xds_path.ensure_xds_on_path()`, then
`from xds import lab_data`. You do not need to clone XDS separately.

Upstream docs for the Python API: [`xds_python/readme.md`](xds_python/readme.md).
