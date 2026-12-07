# -*- coding: utf-8 -*-
"""Tests for Wave 2 API alignment in grdl-runtime."""

import numpy as np
import pytest

from grdl.coregistration import AffineCoRegistration
from grdl.image_processing import Pipeline
from grdl.image_processing.base import ImageTransform
from grdl.image_processing.filters import GaussianFilter, MeanFilter

from grdl_rt.catalog.database import SqliteArtifactCatalog
from grdl_rt.catalog.models import Artifact
from grdl_rt.catalog.yaml_catalog import YamlArtifactCatalog
from grdl_rt.execution.builder import Workflow
from grdl_rt.execution.dag_executor import DAGExecutor
from grdl_rt.execution.discovery import init_discovery
from grdl_rt.execution.executor import WorkflowExecutor
from grdl_rt.execution.workflow import ProcessingStep, WorkflowDefinition


class _NeedsMetadataTransform(ImageTransform):
    __processor_version__ = "1.0.0"

    def __init__(self, metadata, scale: float = 2.0):
        self._init_meta = metadata
        self.scale = scale

    def apply(self, source: np.ndarray, **kwargs) -> np.ndarray:
        return source * self.scale


def test_sqlite_and_yaml_persist_ports_and_kwarg_inputs(tmp_path):
    art = Artifact(
        name="AlignedOp",
        version="1.0.0",
        artifact_type="grdl_processor",
        processor_class="grdl.coregistration.AffineCoRegistration",
        processor_type="coregistration",
        input_type="raster",
        output_type="raster",
        output_ports={"aligned": "raster"},
        kwarg_inputs={"moving": "raster"},
    )

    db_cat = SqliteArtifactCatalog(tmp_path / "cat.db")
    db_cat.add_artifact(art)
    loaded_db = db_cat.get_artifact("AlignedOp", "1.0.0")
    assert loaded_db is not None
    assert loaded_db.input_type == "raster"
    assert loaded_db.output_type == "raster"
    assert loaded_db.output_ports == {"aligned": "raster"}
    assert loaded_db.kwarg_inputs == {"moving": "raster"}
    db_cat.close()

    yaml_cat = YamlArtifactCatalog(tmp_path / "cat.yaml")
    yaml_cat.add_artifact(art)
    yaml_cat2 = YamlArtifactCatalog(tmp_path / "cat.yaml")
    loaded_y = yaml_cat2.get_artifact("AlignedOp", "1.0.0")
    assert loaded_y is not None
    assert loaded_y.kwarg_inputs == {"moving": "raster"}
    assert loaded_y.output_ports == {"aligned": "raster"}


def test_pipeline_as_workflow_step_reusable_routine(tmp_path):
    # Ensure default catalog is initialized with grdl processors
    db_cat = SqliteArtifactCatalog(tmp_path / "pipe_cat.db")
    db_cat.add_artifact(
        Artifact(
            name="Pipeline",
            version="1.0.0",
            artifact_type="grdl_processor",
            processor_class="grdl.image_processing.pipeline.Pipeline",
            processor_type="transform",
        )
    )
    db_cat.add_artifact(
        Artifact(
            name="GaussianFilter",
            version="1.0.0",
            artifact_type="grdl_processor",
            processor_class="grdl.image_processing.filters.GaussianFilter",
            processor_type="transform",
        )
    )
    db_cat.add_artifact(
        Artifact(
            name="MeanFilter",
            version="1.0.0",
            artifact_type="grdl_processor",
            processor_class="grdl.image_processing.filters.MeanFilter",
            processor_type="transform",
        )
    )
    init_discovery(db_cat)

    # 1. Pipeline passed directly to Workflow builder
    pipe = Pipeline([GaussianFilter(sigma=1.0), MeanFilter(kernel_size=3)])
    arr = np.ones((32, 32), dtype=np.float32) * 3.0
    wf = Workflow("PipeRoutine").step(pipe)
    res_wf = wf.execute(arr)
    assert res_wf.result.shape == (32, 32)

    # 2. Pipeline invoked declaratively via WorkflowDefinition / WorkflowExecutor / DAGExecutor
    wf_def = WorkflowDefinition(
        name="DeclarativePipe",
        steps=[
            ProcessingStep(
                "Pipeline",
                params={"steps": pipe.to_dict()["steps"]},
            )
        ],
    )
    res_seq = WorkflowExecutor(wf_def).execute(arr, enable_memory_check=False)
    assert res_seq.result.shape == (32, 32)
    np.testing.assert_allclose(res_seq.result, res_wf.result, atol=1e-5)

    res_dag = DAGExecutor(wf_def).execute(arr, enable_memory_check=False)
    np.testing.assert_allclose(res_dag.result, res_wf.result, atol=1e-5)
    db_cat.close()


def test_constructor_di_in_executors(tmp_path):
    db_cat = SqliteArtifactCatalog(tmp_path / "di_cat.db")
    db_cat.add_artifact(
        Artifact(
            name="_NeedsMetadataTransform",
            version="1.0.0",
            artifact_type="grdl_processor",
            processor_class=f"{_NeedsMetadataTransform.__module__}._NeedsMetadataTransform",
            processor_type="transform",
        )
    )
    init_discovery(db_cat)

    wf_def = WorkflowDefinition(
        name="DITest",
        steps=[ProcessingStep("_NeedsMetadataTransform", params={"scale": 4.0})],
    )
    arr = np.ones((16, 16), dtype=np.float32) * 2.0
    from grdl.IO.models.base import ImageMetadata
    meta = ImageMetadata(format="SICD", rows=16, cols=16, dtype="float32")
    res = WorkflowExecutor(wf_def).execute(
        arr, metadata=meta, enable_memory_check=False
    )
    np.testing.assert_allclose(res.result, 8.0)

    res2 = DAGExecutor(wf_def).execute(
        arr, metadata=meta, enable_memory_check=False
    )
    np.testing.assert_allclose(res2.result, 8.0)
    db_cat.close()


def test_coregistration_dag_fan_in(tmp_path):
    fixed_pts = np.array([[10.0, 10.0], [10.0, 50.0], [50.0, 30.0]])
    moving_pts = np.array([[10.0, 10.0], [10.0, 50.0], [50.0, 30.0]])

    db_cat = SqliteArtifactCatalog(tmp_path / "coreg_cat.db")
    db_cat.add_artifact(
        Artifact(
            name="GaussianFilter",
            version="1.0.0",
            artifact_type="grdl_processor",
            processor_class="grdl.image_processing.filters.GaussianFilter",
            processor_type="transform",
        )
    )
    db_cat.add_artifact(
        Artifact(
            name="AffineCoRegistration",
            version="1.0.0",
            artifact_type="grdl_processor",
            processor_class="grdl.coregistration.AffineCoRegistration",
            processor_type="coregistration",
            kwarg_inputs={"moving": "raster"},
        )
    )
    init_discovery(db_cat)

    wf_def = WorkflowDefinition(
        name="CoregDAG",
        steps=[
            ProcessingStep("GaussianFilter", id="fixed", params={"sigma": 0.5}),
            ProcessingStep("GaussianFilter", id="moving", params={"sigma": 1.0}),
            ProcessingStep(
                "AffineCoRegistration",
                id="align",
                depends_on=["fixed", "moving"],
                params={
                    "control_points_fixed": fixed_pts,
                    "control_points_moving": moving_pts,
                },
            ),
        ],
    )

    src = np.ones((64, 64), dtype=np.float32) * 5.0
    res = DAGExecutor(wf_def).execute(src, enable_memory_check=False)
    assert res.result.shape == (64, 64)
    assert res.step_results["align"].shape == (64, 64)
    db_cat.close()


def test_metadata_threading_in_workflow_and_dag_executors(tmp_path):
    from grdl.IO.models.base import ImageMetadata

    db_cat = SqliteArtifactCatalog(tmp_path / "meta_cat.db")
    db_cat.add_artifact(
        Artifact(
            name="GaussianFilter",
            version="1.0.0",
            artifact_type="grdl_processor",
            processor_class="grdl.image_processing.filters.GaussianFilter",
            processor_type="transform",
        )
    )
    db_cat.add_artifact(
        Artifact(
            name="MeanFilter",
            version="1.0.0",
            artifact_type="grdl_processor",
            processor_class="grdl.image_processing.filters.MeanFilter",
            processor_type="transform",
        )
    )
    init_discovery(db_cat)

    meta = ImageMetadata(format="SICD", rows=32, cols=32, dtype="float32")
    src = np.ones((32, 32), dtype=np.float32)

    wf_seq = WorkflowDefinition(
        name="MetaSeq",
        steps=[
            ProcessingStep("GaussianFilter", params={"sigma": 0.5}),
            ProcessingStep("MeanFilter", params={"kernel_size": 3}),
        ],
    )
    res_seq = WorkflowExecutor(wf_seq).execute(
        src, metadata=meta, enable_memory_check=False
    )
    assert len(res_seq.metadata_trace) == 2
    assert res_seq.metadata_trace[0]["metadata"].format == "SICD"
    assert res_seq.metadata_trace[1]["metadata"].format == "SICD"

    wf_dag = WorkflowDefinition(
        name="MetaDAG",
        steps=[
            ProcessingStep("GaussianFilter", id="s1", params={"sigma": 0.5}),
            ProcessingStep("MeanFilter", id="s2", depends_on=["s1"], params={"kernel_size": 3}),
        ],
    )
    res_dag = DAGExecutor(wf_dag).execute(
        src, metadata=meta, enable_memory_check=False
    )
    assert len(res_dag.metadata_trace) == 2
    assert res_dag.metadata_trace[0]["metadata"].format == "SICD"
    assert res_dag.metadata_trace[1]["metadata"].format == "SICD"
    db_cat.close()


def test_dag_executor_named_multi_source_roots(tmp_path):
    fixed_pts = np.array([[10.0, 10.0], [10.0, 50.0], [50.0, 30.0]])
    moving_pts = np.array([[10.0, 10.0], [10.0, 50.0], [50.0, 30.0]])

    db_cat = SqliteArtifactCatalog(tmp_path / "root_multi_cat.db")
    db_cat.add_artifact(
        Artifact(
            name="GaussianFilter",
            version="1.0.0",
            artifact_type="grdl_processor",
            processor_class="grdl.image_processing.filters.GaussianFilter",
            processor_type="transform",
        )
    )
    db_cat.add_artifact(
        Artifact(
            name="AffineCoRegistration",
            version="1.0.0",
            artifact_type="grdl_processor",
            processor_class="grdl.coregistration.AffineCoRegistration",
            processor_type="coregistration",
            kwarg_inputs={"moving": "raster"},
        )
    )
    init_discovery(db_cat)

    fixed_img = np.ones((64, 64), dtype=np.float32) * 2.0
    moving_img = np.ones((64, 64), dtype=np.float32) * 7.0

    # 1. Two independent root steps keyed by step id, feeding AffineCoRegistration
    wf_roots = WorkflowDefinition(
        name="NamedRootsDAG",
        steps=[
            ProcessingStep("GaussianFilter", id="ref", params={"sigma": 0.5}),
            ProcessingStep("GaussianFilter", id="tgt", params={"sigma": 0.5}),
            ProcessingStep(
                "AffineCoRegistration",
                id="align",
                depends_on=["ref", "tgt"],
                params={
                    "control_points_fixed": fixed_pts,
                    "control_points_moving": moving_pts,
                },
            ),
        ],
    )
    res1 = DAGExecutor(wf_roots).execute(
        {"ref": fixed_img, "tgt": moving_img}, enable_memory_check=False
    )
    assert res1.result.shape == (64, 64)
    assert np.isclose(res1.result[32, 32], 7.0, atol=0.5)

    # 2. Direct multi-input root step without intermediate nodes
    wf_direct = WorkflowDefinition(
        name="DirectCoregRoot",
        steps=[
            ProcessingStep(
                "AffineCoRegistration",
                id="align_direct",
                params={
                    "control_points_fixed": fixed_pts,
                    "control_points_moving": moving_pts,
                },
            ),
        ],
    )
    res2 = DAGExecutor(wf_direct).execute(
        {"fixed": fixed_img, "moving": moving_img}, enable_memory_check=False
    )
    assert res2.result.shape == (64, 64)
    assert np.isclose(res2.result[32, 32], 7.0, atol=0.5)
    db_cat.close()

