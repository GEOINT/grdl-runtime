"""
Tiled Execution Tests - segment planning, halo tiling and Workflow integration.

Author
------
Jason Fritz
43161141+stryder-vtx@users.noreply.github.com

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.

Created
-------
2026-10-07
"""

from __future__ import annotations

import errno
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("grdl.data_prep.stitcher")

from grdl_sar.decomposition import CovarianceMatrix
from grdl_sar.filters import (
    GaussianFilter,
    IDANFilter,
    LeeSigmaFilter,
    MeanFilter,
    RefinedLeeFilter,
)
from grdl.IO.base import ImageReader
from grdl.IO.models.base import ChannelMetadata, ImageMetadata
from grdl.IO.sar import CollectionValidationError, ReciprocityError

from grdl_rt.execution.builder import Workflow
from grdl_rt.execution.tiled import (
    ArraySource,
    TiledExecutor,
    TilingConfig,
    TilingError,
    _scratch_memmap,
    _StepTiming,
    _TileJob,
    plan_segments,
)

ROWS, COLS = 83, 101
QUAD = ["HH", "HV", "VH", "VV"]


class FakeQuadReader(ImageReader):
    """Deterministic in-memory quad-pol reader (picklable for spawn)."""

    def __init__(self, filepath, pols=None, reciprocal=True, axis_order="CYX"):
        self._pols = list(pols or QUAD)
        self._reciprocal = reciprocal
        self._axis_order = axis_order
        first = filepath[0] if isinstance(filepath, (list, tuple)) else filepath
        self.received = filepath
        super().__init__(first)

    def _load_metadata(self):
        rng = np.random.default_rng(11)
        shape = (len(self._pols), ROWS, COLS)
        cube = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        if len(self._pols) == 4:
            cube[[0, 3]] *= 3.0
            if self._reciprocal:
                cube[2] = cube[1]
        self._cube = cube.astype(np.complex64)
        self.metadata = ImageMetadata(
            format="fake",
            rows=ROWS,
            cols=COLS,
            dtype="complex64",
            bands=len(self._pols),
            axis_order=self._axis_order,
            channel_metadata=[
                ChannelMetadata(index=i, name=p, polarization=p) for i, p in enumerate(self._pols)
            ],
        )

    def read_chip(self, row_start, row_end, col_start, col_end, bands=None):
        return self._cube[:, row_start:row_end, col_start:col_end].copy()

    def get_shape(self):
        return (ROWS, COLS)

    def get_dtype(self):
        return np.dtype("complex64")

    def close(self):
        pass


class _Plain:
    """Callable processor; Workflow.step() needs a callable or ImageProcessor."""

    def __call__(self, source, **kwargs):
        return self.apply(source, **kwargs)


class Scale(_Plain):
    """Pixelwise processor that declares itself tile-safe."""

    tile_halo = 0

    def __init__(self, k):
        self.k = k

    def apply(self, source, **kwargs):
        return source * self.k


def _burn_cpu_tick() -> None:
    """Consume CPU until both thread and process clocks advance at least one tick."""
    t0 = time.thread_time()
    p0 = time.process_time()
    arr = np.linspace(0.0, 1.0, 32768)
    for _ in range(10000):
        _ = float(np.sum(np.sin(arr)))
        if (time.thread_time() - t0) > 0.0 and (time.process_time() - p0) > 0.0:
            break


class GlobalMaxNorm(_Plain):
    """Needs the whole image; declares no halo."""

    def apply(self, source, **kwargs):
        _burn_cpu_tick()
        return source / np.abs(source).max()


class Crop(_Plain):
    """Claims to be tile-safe but changes the spatial size."""

    tile_halo = 0

    def apply(self, source, **kwargs):
        return source[..., 1:, 1:]


class TimedTile(_Plain):
    tile_halo = 0

    def apply(self, source, **kwargs):
        _burn_cpu_tick()
        time.sleep(0.09)
        return source * 2


@pytest.fixture
def image_path(tmp_path):
    p = tmp_path / "scene.bin"
    p.write_bytes(b"x")
    return p


def _workflow(*steps, tiling=None, **reader_kwargs):
    wf = Workflow("tiled-test").reader(FakeQuadReader, **reader_kwargs)
    for step in steps:
        if isinstance(step, tuple):
            wf.step(step[0], **step[1])
        else:
            wf.step(step)
    if tiling is not None:
        wf.tiling(**tiling)
    return wf


THREADS = {"tile_size": 32, "backend": "thread", "workers": 3}


def _ws(fn, name="s", required_bands=None):
    return SimpleNamespace(fn=fn, name=name, required_bands=required_bands)


def test_timing_merge_uses_elapsed_span_not_sum():
    timing = _StepTiming()
    # Out-of-order completions and overlap must not multiply elapsed time.
    for start, end, cpu in [(104, 110, 4), (100, 108, 3), (102, 109, 2)]:
        timing.merge(_StepTiming(start, end, cpu))
    assert timing.wall_time_s == 10
    assert timing.cpu_time_s == 9
    assert (timing.wall_start, timing.wall_end) == (100, 110)


@pytest.mark.parametrize("thread_cpu", [False, True])
def test_tile_job_measures_cpu_independently_of_wall(monkeypatch, thread_cpu):
    from grdl_rt.execution import tiled

    cpu_ticks = iter([10.0, 11.0, 13.0, 16.0])
    wall_ticks = iter([100.0, 150.0])

    def wrong_clock():
        raise AssertionError("Wrong CPU clock for backend")

    monkeypatch.setattr(
        tiled,
        "time",
        SimpleNamespace(
            perf_counter=lambda: next(wall_ticks),
            process_time=wrong_clock if thread_cpu else lambda: next(cpu_ticks),
            thread_time=(lambda: next(cpu_ticks)) if thread_cpu else wrong_clock,
        ),
    )
    region = SimpleNamespace(row_start=0, row_end=2, col_start=0, col_end=3)
    tile = SimpleNamespace(read=region)
    job = _TileJob(
        ArraySource(array=np.ones((2, 3))),
        [_ws(Scale(2))],
        None,
        tile,
        thread_cpu=thread_cpu,
    )
    _, _, result, timings, job_cpu = job(tile)
    np.testing.assert_array_equal(result, np.full((2, 3), 2))
    assert timings[0].wall_time_s == 50
    assert timings[0].cpu_time_s == 2
    assert job_cpu == 6


@pytest.mark.parametrize("backend", ["serial", "thread", "process"])
def test_workflow_tiled_and_global_metrics_use_real_clocks(image_path, backend):
    result = _workflow(
        TimedTile(),
        GlobalMaxNorm(),
        tiling={"tile_size": 45, "backend": backend, "workers": 3},
    ).execute(image_path)
    metrics = result.metrics
    tiled_step, global_step = metrics.step_metrics
    for step in (tiled_step, global_step):
        assert 0 < step.wall_time_s <= metrics.total_wall_time_s
        assert step.wall_time_s == pytest.approx(step.wall_end - step.wall_start)
        assert step.cpu_time_s > 0
    assert tiled_step.cpu_time_s < tiled_step.wall_time_s
    assert metrics.total_cpu_time_s >= tiled_step.cpu_time_s + global_step.cpu_time_s
    assert global_step.wall_start >= tiled_step.wall_end
    report = metrics.to_dict()
    assert report["step_metrics"][1]["cpu_time_s"] > 0


class TestPlanSegments:
    def test_groups_and_sums_halo(self):
        steps = [
            _ws(CovarianceMatrix(window_size=7)),
            _ws(RefinedLeeFilter(kernel_size=5)),
            _ws(GlobalMaxNorm()),
            _ws(Scale(2)),
        ]
        segs = plan_segments(steps)
        assert [(s.kind, len(s.steps)) for s in segs] == [
            ("tiled", 2),
            ("global", 1),
            ("tiled", 1),
        ]
        assert segs[0].halo == (5, 5)
        assert segs[2].halo == (0, 0)

    def test_idan_and_auto_enl_are_global(self):
        segs = plan_segments([_ws(IDANFilter(kernel_size=7, enl=2.0)), _ws(Scale(1))])
        assert [s.kind for s in segs] == ["global", "tiled"]

    def test_required_bands_forces_global(self):
        segs = plan_segments([_ws(Scale(1), required_bands=3)])
        assert segs[0].kind == "global"

    def test_tap_out_is_a_boundary(self):
        tap = SimpleNamespace(name="tap", path="x.npy")
        segs = plan_segments([_ws(Scale(1)), tap, _ws(Scale(2))])
        assert [s.kind for s in segs] == ["tiled", "tap_out", "tiled"]

    def test_consecutive_global_steps_merge(self):
        segs = plan_segments([_ws(GlobalMaxNorm()), _ws(GlobalMaxNorm())])
        assert [(s.kind, len(s.steps)) for s in segs] == [("global", 2)]


@pytest.mark.parametrize("backend", ["serial", "thread"])
@pytest.mark.parametrize("mode", ["reflect", "constant", "nearest", "wrap"])
@pytest.mark.parametrize("multiband", [False, True])
@pytest.mark.parametrize("chained", [False, True])
def test_gaussian_halos_match_full_real_images(backend, mode, multiband, chained):
    shape = (3, ROWS, COLS) if multiband else (ROWS, COLS)
    source = np.random.default_rng(42).normal(size=shape)
    metadata = ImageMetadata(
        format="EO",
        rows=ROWS,
        cols=COLS,
        bands=3 if multiband else 1,
        dtype="float64",
        axis_order="CYX" if multiband else "YX",
    )
    processors = [GaussianFilter(sigma=1.125, truncate=4.0, mode=mode)]
    if chained:
        processors.append(MeanFilter(kernel_size=5, mode=mode))
    steps = [_ws(processor) for processor in processors]
    segments = plan_segments(steps)
    assert len(segments) == 1
    if mode == "wrap":
        assert segments[0].kind == "global"
    else:
        assert segments[0].kind == "tiled"
        assert segments[0].halo == ((7, 7) if chained else (5, 5))
    expected = source
    for processor in processors:
        expected = processor.apply(expected)

    def run_global(step, data, meta, index):
        result, updated = step.fn.execute(meta, data)
        return result, updated, False

    def run_tap_out(step, data):
        raise AssertionError("No tap-out steps are configured")

    result = TiledExecutor(TilingConfig(tile_size=17, backend=backend, workers=2)).run(
        ArraySource(array=source), (ROWS, COLS), steps, metadata, run_global, run_tap_out
    )
    assert result.result.shape == source.shape
    np.testing.assert_allclose(result.result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("wrapped", [False, True])
def test_global_stage_warning_includes_auto_enl_parameters(monkeypatch, wrapped):
    warnings = []
    monkeypatch.setattr(
        "grdl_rt.execution.tiled.logger.warning",
        lambda event, **fields: warnings.append((event, fields)),
    )
    processor = LeeSigmaFilter(kernel_size=5, enl=0)
    if wrapped:
        processor = SimpleNamespace(processor=processor, tile_halo=None)
    steps = [_ws(Scale(2), name="scale"), _ws(processor, name="lee_sigma")]
    segments = plan_segments(steps)
    assert warnings == []
    TiledExecutor(TilingConfig())._log_plan(segments)
    assert len(warnings) == 1
    event, fields = warnings[0]
    assert "tile workers do not parallelize" in event
    assert fields["step_index"] == 1
    assert fields["step_name"] == "lee_sigma"
    assert fields["processor"] == "LeeSigmaFilter"
    assert fields["parameters"]["enl"] == 0
    assert fields["parameters"]["kernel_size"] == 5
    assert "no finite tile halo" in fields["reason"]


def test_global_stage_warnings_cover_periodic_and_band_routing(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        "grdl_rt.execution.tiled.logger.warning",
        lambda event, **fields: warnings.append(fields),
    )
    steps = [
        _ws(GaussianFilter(mode="wrap"), name="gaussian"),
        _ws(Scale(2), name="bands", required_bands=3),
        SimpleNamespace(name="tap", path="out.npy"),
        _ws(LeeSigmaFilter(kernel_size=5, enl=4), name="tiled_lee_sigma"),
    ]
    TiledExecutor(TilingConfig())._log_plan(plan_segments(steps))
    assert len(warnings) == 2
    assert warnings[0]["parameters"]["mode"] == "wrap"
    assert "required_bands=3" in warnings[1]["reason"]


def test_global_stage_warns_once_per_execution_not_per_tile(image_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(
        "grdl_rt.execution.tiled.logger.warning",
        lambda event, **fields: warnings.append(fields),
    )
    workflow = _workflow(GlobalMaxNorm(), Scale(2), tiling=THREADS)
    workflow.execute(image_path)
    assert len(warnings) == 1
    warnings.clear()
    _workflow(GlobalMaxNorm(), Scale(2)).execute(image_path)
    assert warnings == []


class TestTiledEquivalence:
    def test_covariance_and_refined_lee(self, image_path):
        steps = [
            (CovarianceMatrix, {"window_size": 7}),
            (RefinedLeeFilter, {"kernel_size": 7}),
        ]
        full = _workflow(*steps).execute(image_path).result
        tiled = _workflow(*steps, tiling=THREADS).execute(image_path).result
        assert tiled.shape == full.shape == (4, 4, ROWS, COLS) or tiled.shape == full.shape
        np.testing.assert_allclose(tiled, full, rtol=1e-4, atol=1e-4)

    def test_tile_then_global_then_tile(self, image_path):
        steps = [
            (CovarianceMatrix, {"window_size": 5}),
            GlobalMaxNorm(),
            Scale(2.0),
        ]
        full = _workflow(*steps).execute(image_path).result
        res = _workflow(*steps, tiling=THREADS).execute(image_path)
        np.testing.assert_allclose(res.result, full, rtol=1e-5, atol=1e-6)
        assert len(res.metrics.step_metrics) == 3
        assert [m["step_index"] for m in res.metadata_trace] == [0, 1, 2]
        assert res.metadata_trace[0]["step_name"] == "CovarianceMatrix"

    def test_global_step_first(self, image_path):
        steps = [GlobalMaxNorm(), Scale(3.0)]
        full = _workflow(*steps).execute(image_path).result
        tiled = _workflow(*steps, tiling=THREADS).execute(image_path).result
        np.testing.assert_allclose(tiled, full, rtol=1e-5)

    def test_serial_backend(self, image_path):
        steps = [(CovarianceMatrix, {"window_size": 3})]
        full = _workflow(*steps).execute(image_path).result
        tiled = (
            _workflow(
                *steps,
                tiling={"tile_size": 40, "backend": "serial"},
            )
            .execute(image_path)
            .result
        )
        np.testing.assert_allclose(tiled, full, rtol=1e-4, atol=1e-4)

    def test_overlapping_tiles_blend(self, image_path):
        steps = [(CovarianceMatrix, {"window_size": 3})]
        full = _workflow(*steps).execute(image_path).result
        tiled = (
            _workflow(
                *steps,
                tiling={**THREADS, "stride": 16},
            )
            .execute(image_path)
            .result
        )
        np.testing.assert_allclose(tiled, full, rtol=1e-4, atol=1e-4)

    def test_process_backend(self, image_path):
        steps = [(CovarianceMatrix, {"window_size": 3}), Scale(2.0)]
        full = _workflow(*steps).execute(image_path).result
        tiled = (
            _workflow(
                *steps,
                tiling={"tile_size": 48, "backend": "process", "workers": 2},
            )
            .execute(image_path)
            .result
        )
        np.testing.assert_allclose(tiled, full, rtol=1e-4, atol=1e-4)

    def test_process_backend_global_between_tiled(self, image_path):
        steps = [(CovarianceMatrix, {"window_size": 3}), GlobalMaxNorm(), Scale(2.0)]
        full = _workflow(*steps).execute(image_path).result
        tiled = (
            _workflow(
                *steps,
                tiling={"tile_size": 48, "backend": "process", "workers": 2},
            )
            .execute(image_path)
            .result
        )
        assert not isinstance(tiled, np.memmap)
        np.testing.assert_allclose(tiled, full, rtol=1e-4, atol=1e-5)

    def test_progress_reaches_one(self, image_path):
        seen = []
        _workflow(
            (CovarianceMatrix, {"window_size": 3}),
            GlobalMaxNorm(),
            tiling=THREADS,
        ).execute(image_path, progress_callback=seen.append)
        assert seen[-1] == pytest.approx(1.0)
        assert seen == sorted(seen)


class TestScratchOutput:
    def test_nisar_t3_footprint_rejected_on_ten_gib_filesystem(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "grdl_rt.execution.tiled.shutil.disk_usage",
            lambda path: SimpleNamespace(free=10 * 2**30),
        )
        path = tmp_path / "nisar_t3.dat"
        with pytest.raises(TilingError, match=r"21.30 GiB.*10.00 GiB"):
            _scratch_memmap(path, (3, 3, 12160, 26124), np.complex64)
        assert not path.exists()

    def test_insufficient_space_fails_before_mapping(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "grdl_rt.execution.tiled.shutil.disk_usage",
            lambda path: SimpleNamespace(free=100),
        )
        path = tmp_path / "too_large.dat"
        with pytest.raises(TilingError, match="Insufficient scratch space.*scratch_dir"):
            _scratch_memmap(path, (3, 3, 10, 10), np.complex64)
        assert not path.exists()

    def test_reserves_blocks_before_mapping(self, tmp_path, monkeypatch):
        reservations = []
        monkeypatch.setattr(
            "grdl_rt.execution.tiled.os.posix_fallocate",
            lambda fd, offset, length: reservations.append((offset, length)),
            raising=False,
        )
        mm = _scratch_memmap(tmp_path / "reserved.dat", (3, 3, 10, 10), np.complex64)
        assert reservations == [(0, 7200)]
        mm[:] = 1 + 2j
        mm.flush()
        np.testing.assert_array_equal(mm, 1 + 2j)

    def test_reservation_enospc_is_actionable(self, tmp_path, monkeypatch):
        def no_space(fd, offset, length):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr("grdl_rt.execution.tiled.os.posix_fallocate", no_space, raising=False)
        with pytest.raises(TilingError, match="Cannot reserve.*scratch_dir"):
            _scratch_memmap(tmp_path / "quota.dat", (10, 10), np.float32)

    def test_unsupported_reservation_logs_and_uses_capacity_check(
        self, tmp_path, monkeypatch, caplog
    ):
        def unsupported(fd, offset, length):
            raise OSError(errno.EOPNOTSUPP, "Operation not supported")

        monkeypatch.setattr(
            "grdl_rt.execution.tiled.os.posix_fallocate", unsupported, raising=False
        )
        mm = _scratch_memmap(tmp_path / "unreserved.dat", (2, 3), np.float32)
        mm[:] = 7
        assert "scratch_reservation_unsupported" in caplog.text
        np.testing.assert_array_equal(mm, 7)

    def test_scratch_dir_keeps_memmap_output(self, image_path, tmp_path):
        out = tmp_path / "out"
        res = _workflow(
            (CovarianceMatrix, {"window_size": 3}),
            tiling={"tile_size": 40, "backend": "serial", "scratch_dir": out},
        ).execute(image_path)
        assert isinstance(res.result, np.memmap)
        assert list(out.glob("*.dat"))

    def test_default_output_in_memory(self, image_path):
        res = _workflow(
            (CovarianceMatrix, {"window_size": 3}),
            tiling={"tile_size": 40, "backend": "serial"},
        ).execute(image_path)
        assert not isinstance(res.result, np.memmap)


class TestErrors:
    def test_step_changing_size_is_rejected(self, image_path):
        wf = _workflow(Crop(), tiling=THREADS)
        with pytest.raises(TilingError, match="not tile-safe"):
            wf.execute(image_path)

    def test_chip_center_conflict(self, image_path):
        wf = _workflow(Scale(1), tiling=THREADS)
        wf.chip("center", size=10)
        with pytest.raises(ValueError, match="chip"):
            wf.execute(image_path)

    def test_yxc_rejected(self, image_path):
        wf = _workflow(Scale(1), tiling=THREADS, axis_order="YXC")
        with pytest.raises(TilingError, match="CYX"):
            wf.execute(image_path)

    def test_invalid_config(self):
        with pytest.raises(ValueError):
            TilingConfig(backend="gpu")
        with pytest.raises(ValueError):
            TilingConfig(workers=0)

    def test_array_source_rejects_pickling_of_in_memory(self):
        import pickle

        with pytest.raises(TilingError):
            pickle.dumps(ArraySource(array=np.zeros((2, 2))))


class TestCollectionIntegration:
    def test_list_of_paths_reaches_reader(self, image_path, tmp_path):
        other = tmp_path / "b.bin"
        other.write_bytes(b"y")
        seen = {}

        class Spy(FakeQuadReader):
            def __init__(self, filepath, **kw):
                super().__init__(filepath, **kw)
                seen["paths"] = self.received

        wf = Workflow("c").reader(Spy).step(Scale(1.0))
        wf.execute([image_path, other])
        assert seen["paths"] == [image_path, other]

    def test_validation_error_stops_run(self, image_path):
        wf = _workflow(Scale(1.0), pols=["HH", "HH", "VH", "VV"])
        wf.validate_collection()
        with pytest.raises(CollectionValidationError, match="duplicate"):
            wf.execute(image_path)

    def test_non_strict_validation_continues(self, image_path):
        wf = _workflow(Scale(1.0), pols=["HH", "HH", "VH", "VV"])
        wf.validate_collection(strict=False)
        assert wf.execute(image_path).result.shape[-2:] == (ROWS, COLS)

    def test_axis_order_error(self, image_path):
        wf = _workflow(Scale(1.0), axis_order="YX")
        wf.validate_collection()
        with pytest.raises(CollectionValidationError, match="axis_order"):
            wf.execute(image_path)

    def test_reciprocity_strict(self, image_path):
        ok = _workflow(Scale(1.0), reciprocal=True)
        ok.validate_collection(reciprocity="strict")
        ok.execute(image_path)

        bad = _workflow(Scale(1.0), reciprocal=False)
        bad.validate_collection(reciprocity="strict")
        with pytest.raises(ReciprocityError):
            bad.execute(image_path)

    def test_invalid_reciprocity_mode(self):
        with pytest.raises(ValueError):
            Workflow("x").validate_collection(reciprocity="sometimes")
