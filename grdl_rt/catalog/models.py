"""
Catalog Models - Re-exports canonical catalog models from ``grdl.catalog``.

Maintains backward-compatible ``grdl_rt.catalog.models`` imports while
delegating the canonical ``Artifact`` (``CatalogArtifact``),
``UpdateResult``, and ``Catalogable`` definitions to ``grdl.catalog.models``.

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.
"""

from grdl.catalog.models import (
    Artifact,
    Catalogable,
    CatalogArtifact,
    UpdateResult,
)

__all__ = [
    "Artifact",
    "CatalogArtifact",
    "Catalogable",
    "UpdateResult",
]
