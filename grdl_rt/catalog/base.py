"""
Catalog Base - Re-exports ``ArtifactCatalogBase`` from ``grdl.catalog``.

Maintains backward-compatible ``grdl_rt.catalog.base`` imports while
delegating the canonical abstract catalog interface to ``grdl.catalog.base``.

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.
"""

from grdl.catalog.base import ArtifactCatalogBase

__all__ = ["ArtifactCatalogBase"]
