"""
Catalog Clients - Direct filesystem and remote HTTP catalog backends.

Implements the client side of the ``grdl.catalog`` contracts so
``grdl-runtime`` can transparently read artifacts and blobs either directly
from a mounted filesystem catalog (zero ``grdl-catalog`` or FastAPI
dependency) or from a remote ``grdl-catalog`` HTTP endpoint.

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import quote, urlparse
from urllib.request import url2pathname

import requests

from grdl.catalog.base import ArtifactCatalogBase
from grdl.catalog.models import Artifact
from grdl.catalog.store import (
    DEFAULT_DB_FILENAME,
    DEFAULT_INDEX_FILENAME,
    FileSystemBlobStore,
)
from grdl_rt.catalog.database import SqliteArtifactCatalog
from grdl_rt.catalog.yaml_catalog import YamlArtifactCatalog


class FilesystemArtifactCatalog(ArtifactCatalogBase):
    """Direct filesystem catalog backed by ``grdl.catalog.FileSystemBlobStore``.

    Reads and writes artifact metadata from ``<root>/catalog.yaml`` (or
    ``<root>/catalog.db`` if present without ``catalog.yaml``) and addresses
    packaged blobs directly under ``<root>/blobs/`` with no HTTP server or
    ``grdl-catalog`` package dependency.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)
        yaml_path = self._root / DEFAULT_INDEX_FILENAME
        db_path = self._root / DEFAULT_DB_FILENAME

        if yaml_path.exists() or not db_path.exists():
            self._index: ArtifactCatalogBase = YamlArtifactCatalog(yaml_path)
        else:
            self._index = SqliteArtifactCatalog(db_path)

        self._blob_store = FileSystemBlobStore(self._root)

    @property
    def root_dir(self) -> Path:
        """Root directory of the mounted catalog."""
        return self._root

    @property
    def blob_store(self) -> FileSystemBlobStore:
        """Return the underlying ``FileSystemBlobStore``."""
        return self._blob_store

    # --- Direct blob access ---

    def get_blob_path(self, sha256_hash: str) -> Path | None:
        """Return the local ``Path`` for a blob digest, or ``None``."""
        return self._blob_store.get(sha256_hash)

    def open_blob(self, sha256_hash: str) -> BinaryIO:
        """Open a blob directly from the filesystem in binary read mode."""
        return self._blob_store.open(sha256_hash)

    def has_blob(self, sha256_hash: str) -> bool:
        """Return ``True`` if the blob exists on disk."""
        return self._blob_store.exists(sha256_hash)

    def verify_blob(self, sha256_hash: str) -> bool:
        """Verify a stored blob against its SHA-256 digest."""
        return self._blob_store.verify(sha256_hash)

    def put_blob(self, stream: BinaryIO) -> str:
        """Store a binary artifact blob and return its SHA-256 digest."""
        return self._blob_store.put(stream)

    # --- ArtifactCatalogBase delegation ---

    def add_artifact(self, artifact: Artifact) -> int:
        return self._index.add_artifact(artifact)

    def remove_artifact(self, name: str, version: str) -> bool:
        return self._index.remove_artifact(name, version)

    def get_artifact(self, name: str, version: str) -> Artifact | None:
        return self._index.get_artifact(name, version)

    def list_artifacts(self, artifact_type: str | None = None) -> list[Artifact]:
        return self._index.list_artifacts(artifact_type=artifact_type)

    def search(self, query: str) -> list[Artifact]:
        return self._index.search(query)

    def search_by_tags(self, tags: dict[str, str]) -> list[Artifact]:
        return self._index.search_by_tags(tags)

    def update_remote_version(
        self,
        artifact_id: int,
        source: str,
        latest_version: str,
    ) -> None:
        self._index.update_remote_version(artifact_id, source, latest_version)

    def get_alternatives(self, name: str, version: str) -> list[dict[str, Any]]:
        return self._index.get_alternatives(name, version)

    def set_alternatives(
        self,
        name: str,
        version: str,
        alternatives: list[dict[str, Any]],
    ) -> None:
        self._index.set_alternatives(name, version, alternatives)

    def get_param_schema(
        self,
        name: str,
        version: str | None = None,
    ) -> dict[str, Any] | None:
        return self._index.get_param_schema(name, version=version)

    def close(self) -> None:
        self._index.close()


class RemoteArtifactCatalog(ArtifactCatalogBase):
    """HTTP client implementing ``ArtifactCatalogBase`` against ``grdl-catalog``."""

    def __init__(
        self,
        base_url: str,
        *,
        cert: tuple[str, str] | None = None,
        timeout: float = 30.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_url = f"{self.base_url}/api/v1"
        self.timeout = timeout
        self._session = requests.Session()
        if cert is not None:
            self._session.cert = cert
        if headers:
            self._session.headers.update(headers)

    def add_artifact(self, artifact: Artifact) -> int:
        resp = self._session.post(
            f"{self.api_url}/artifacts",
            json=artifact.to_dict(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return int(data.get("id") or 0)

    def remove_artifact(self, name: str, version: str) -> bool:
        resp = self._session.delete(
            f"{self.api_url}/components/{quote(name, safe='')}",
            params={"version": version},
            timeout=self.timeout,
        )
        if resp.status_code == 404:
            return False
        resp.raise_for_status()
        return True

    def get_artifact(self, name: str, version: str) -> Artifact | None:
        resp = self._session.get(
            f"{self.api_url}/artifacts/{quote(name, safe='')}/{quote(version, safe='')}",
            timeout=self.timeout,
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return Artifact.from_dict(resp.json())

    def list_artifacts(self, artifact_type: str | None = None) -> list[Artifact]:
        params: dict[str, Any] = {}
        if artifact_type is not None:
            params["artifact_type"] = artifact_type
        resp = self._session.get(
            f"{self.api_url}/artifacts",
            params=params,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return [Artifact.from_dict(item) for item in resp.json()]

    def search(self, query: str) -> list[Artifact]:
        resp = self._session.get(
            f"{self.api_url}/artifacts",
            params={"q": query},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return [Artifact.from_dict(item) for item in resp.json()]

    def search_by_tags(self, tags: dict[str, str]) -> list[Artifact]:
        tag_params = [f"{k}:{v}" for k, v in tags.items()]
        resp = self._session.get(
            f"{self.api_url}/artifacts",
            params={"tag": tag_params},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return [Artifact.from_dict(item) for item in resp.json()]

    def update_remote_version(
        self,
        artifact_id: int,
        source: str,
        latest_version: str,
    ) -> None:
        raise NotImplementedError(
            "RemoteArtifactCatalog does not support update_remote_version"
        )

    def download_blob(self, sha256_hash: str, dest_path: str | Path) -> Path:
        """Stream an artifact blob from the remote catalog to ``dest_path``."""
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._session.get(
            f"{self.api_url}/download/{quote(sha256_hash, safe='')}",
            stream=True,
            timeout=self.timeout,
        ) as resp:
            resp.raise_for_status()
            with dest.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        return dest

    def close(self) -> None:
        self._session.close()


def _file_uri_to_path(uri: str) -> Path:
    """Convert a ``file://`` URI to a local ``Path``, handling Windows drives."""
    parsed = urlparse(uri)
    raw_path = url2pathname(parsed.path)
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        return Path(f"//{parsed.netloc}{raw_path}")
    return Path(raw_path)


def open_catalog(endpoint: str | Path, **kwargs: Any) -> ArtifactCatalogBase:
    """Open a catalog transparently from an HTTP URL, ``file://`` URI, or local path.

    - ``http://`` / ``https://`` -> :class:`RemoteArtifactCatalog`
    - ``file://`` or local directory -> :class:`FilesystemArtifactCatalog`
    - ``.yaml`` / ``.yml`` file -> :class:`YamlArtifactCatalog`
    - Any other file path (e.g., ``.db``) -> :class:`SqliteArtifactCatalog`
    """
    if isinstance(endpoint, str):
        lower = endpoint.lower()
        if lower.startswith(("http://", "https://")):
            return RemoteArtifactCatalog(endpoint, **kwargs)
        if lower.startswith("file://"):
            path = _file_uri_to_path(endpoint)
        else:
            path = Path(endpoint)
    else:
        path = Path(endpoint)

    if path.is_dir():
        return FilesystemArtifactCatalog(path)
    if path.suffix.lower() in (".yaml", ".yml"):
        return YamlArtifactCatalog(path)
    return SqliteArtifactCatalog(path)

