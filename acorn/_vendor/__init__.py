"""Vendored third-party code, shipped inside the ``acorn`` wheel.

CEBRA is no longer vendored: it is the ``cebra`` dependency from PyPI, and ACORN's
additions to it live in :mod:`acorn.train.cebra_ext`.

* ``xds``: a Python-only snapshot of the XDS lab-data loader (https://github.com/limblab/xds),
  exposed as ``from acorn._vendor.xds import lab_data``.

Each subfolder keeps its own LICENSE and NOTICE files. Nothing here modifies ``sys.path``.
"""
