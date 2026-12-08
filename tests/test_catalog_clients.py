"""Tests for grdl.catalog re-exports, WorkflowDefinition Catalogable, and catalog clients."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from grdl.catalog import (
    Artifact as CanonicalArtifact,
    ArtifactCatalogBase as CanonicalCatalogBase,
    Catalogable,
    FileSystemBlobStore,
)
from grdl_rt.catalog import (
    Artifact,
    ArtifactCatalogBase,
    FilesystemArtifactCatalog,
    RemoteArtifactCatalog,
    SqliteArtifactCatalog,
    YamlArtifactCatalog,
    open_catalog,
)
from grdl_rt.execution.tags import ImageModality, WorkflowTags
from grdl_rt.execution.workflow import ProcessingStep, WorkflowDefinition


class TestCanonicalReexports:
    """Verify grdl-runtime shares identical contract types with grdl.catalog."""

    def test_identity_with_grdl_catalog(self) -> None:
        assert Artifact is CanonicalArtifact
        assert ArtifactCatalogBase is CanonicalCatalogBase

    def test_yaml_catalog_preserves_distribution_fields(self, tmp_path: Path) -> None:
        yaml_path = tmp_path / "catalog.yaml"
        digest = "b" * 64
        art = Artifact(
            name="SARFilter",
            version="2.1.0",
            artifact_type="grdl_processor",
            description="Speckle filter",
            processor_class="grdl_sar.filters.LeeFilter",
            sha256_hash=digest,
            dependencies=["grdl>=0.8.1"],
            published_at="2026-12-08T10:00:00Z",
            source_catalog="curated-enclave",
            payload={"tier": "gold"},
        )
        with YamlArtifactCatalog(yaml_path) as cat:
            cat.add_artifact(art)

        with YamlArtifactCatalog(yaml_path) as cat2:
            loaded = cat2.get_artifact("SARFilter", "2.1.0")
            assert loaded is not None
            assert loaded.sha256_hash == digest
            assert loaded.dependencies == ["grdl>=0.8.1"]
            assert loaded.published_at == "2026-12-08T10:00:00Z"
            assert loaded.source_catalog == "curated-enclave"
            assert loaded.payload == {"tier": "gold"}


class TestWorkflowCatalogable:
    """Verify WorkflowDefinition satisfies grdl.catalog.Catalogable."""

    def test_workflow_to_catalog_artifact_and_store(self, tmp_path: Path) -> None:
        wf = WorkflowDefinition(
            name="ShipDetection",
            version="1.4.0",
            description="Detect vessels in SAR imagery",
            steps=[ProcessingStep("LeeFilter", "1.0.0", params={"window": 5})],
            tags=WorkflowTags(modalities=[ImageModality.SAR], day_capable=True),
        )
        assert isinstance(wf, Catalogable)

        art = wf.to_catalog_artifact(author="analyst", license="MIT")
        assert art.name == "ShipDetection"
        assert art.version == "1.4.0"
        assert art.artifact_type == "grdk_workflow"
        assert art.yaml_definition is not None
        assert "ShipDetection" in art.yaml_definition
        assert "SAR" in art.tags["modalities"]
        assert art.payload["state"] == "draft"

        with FilesystemArtifactCatalog(tmp_path) as fs_cat:
            art_id = fs_cat.add_catalogable(wf)
            assert art_id >= 1
            fetched = fs_cat.get_artifact("ShipDetection", "1.4.0")
            assert fetched is not None
            assert fetched.artifact_type == "grdk_workflow"


class TestFilesystemAndOpenCatalog:
    """Tests for FilesystemArtifactCatalog and open_catalog dispatch."""

    def test_filesystem_catalog_direct_blobs(self, tmp_path: Path) -> None:
        payload = b"wheel-payload-bytes"
        expected = hashlib.sha256(payload).hexdigest()

        with FilesystemArtifactCatalog(tmp_path) as cat:
            assert isinstance(cat.blob_store, FileSystemBlobStore)
            digest = cat.put_blob(io.BytesIO(payload))
            assert digest == expected
            assert cat.has_blob(digest)
            assert cat.verify_blob(digest)
            blob_path = cat.get_blob_path(digest)
            assert blob_path is not None and blob_path.exists()
            with cat.open_blob(digest) as f:
                assert f.read() == payload

            cat.add_artifact(
                Artifact(
                    name="DirectProc",
                    version="0.2.0",
                    artifact_type="grdl_processor",
                    sha256_hash=digest,
                )
            )

        with open_catalog(tmp_path) as reopened:
            assert isinstance(reopened, FilesystemArtifactCatalog)
            item = reopened.get_artifact("DirectProc", "0.2.0")
            assert item is not None
            assert item.sha256_hash == expected
            assert reopened.verify_blob(expected)

    def test_open_catalog_dispatch(self, tmp_path: Path) -> None:
        dir_path = tmp_path / "fs_root"
        dir_path.mkdir()
        with open_catalog(dir_path) as c_dir:
            assert isinstance(c_dir, FilesystemArtifactCatalog)

        uri = dir_path.resolve().as_uri()
        with open_catalog(uri) as c_uri:
            assert isinstance(c_uri, FilesystemArtifactCatalog)

        yaml_file = tmp_path / "single.yaml"
        with open_catalog(yaml_file) as c_yaml:
            assert isinstance(c_yaml, YamlArtifactCatalog)

        db_file = tmp_path / "local.db"
        with open_catalog(db_file) as c_db:
            assert isinstance(c_db, SqliteArtifactCatalog)

        with open_catalog("https://catalog.example.mil") as c_http:
            assert isinstance(c_http, RemoteArtifactCatalog)

