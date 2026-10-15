"""Vendored third-party code, shipped inside the ``acorn`` wheel.

* ``cebra``: a fork of CEBRA (Apache-2.0; https://github.com/AdaptiveMotorControlLab/CEBRA),
  with the dataset zoo, CLI, grid search and the deeplabcut/plotly/matplotlib integrations
  removed, and absolute imports rewritten to ``acorn._vendor.cebra``.
* ``xds``: a Python-only snapshot of the XDS lab-data loader (https://github.com/limblab/xds),
  exposed as ``from acorn._vendor.xds import lab_data``.

Each subfolder keeps its own LICENSE and NOTICE files. Nothing here modifies ``sys.path``.
"""
