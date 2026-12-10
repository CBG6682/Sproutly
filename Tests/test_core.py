"""Unit tests for Sproutly.Core (schemas, registry, session store, cache, vector index)."""

from __future__ import annotations

import inspect
import os
import sys
import tempfile
import threading
import types
from pathlib import Path
from unittest.mock import patch

import Sproutly.Core.cache as cache_mod
import Sproutly.Core.hardware as hardware_mod
import Sproutly.Utils.repro as repro_mod
from Sproutly.Core import (
    BloomConfig,
    EmbeddingCache,
    HardwareProfile,
    LabelAssignment,
    LabelMode,
    Registry,
    RoundSummary,
    SampleRecord,
    SessionStore,
    TaskType,
    VectorIndex,
    compute_dataset_hash,
    detect_hardware,
)
from Sproutly.Utils.hf_hub import HFHubManager


def _assert_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised.")


def test_schemas_and_hardware_adaptation() -> None:
    sample = SampleRecord(id="s1", uri_or_text="img1.png", modality="image")
    restored = SampleRecord.from_dict(sample.to_dict())
    assert restored == sample

    assignment = LabelAssignment(
        sample_id="s1",
        labels=["cat"],
        source="human_seed",
        round_idx=0,
        confidence=1.0,
        status="seed",
    )
    assert LabelAssignment.from_dict(assignment.to_dict()) == assignment

    summary = RoundSummary(
        round_idx=1,
        accepted_count=4,
        unknown_count=2,
        review_count=1,
        audit_error_rate=0.05,
        rolled_back=False,
        tau_sim_used=0.78,
        coverage=0.6,
    )
    assert RoundSummary.from_dict(summary.to_dict()) == summary

    _assert_raises(ValueError, SampleRecord, id="", uri_or_text="x", modality="image")
    _assert_raises(
        ValueError,
        LabelAssignment,
        sample_id="s1",
        labels=["cat"],
        source="seed",
        round_idx=0,
        confidence=1.5,
        status="seed",
    )
    _assert_raises(ValueError, BloomConfig, tau_sim=0.95, tau_max=0.90)

    assert TaskType.IMAGE_CLS.value == "image_cls"
    assert LabelMode.MULTI_LABEL.value == "multi_label"


def test_registry_register_lookup_and_duplicates() -> None:
    reg = Registry()

    @reg.register("backbone", "tiny_vit")
    class DummyViT:
        pass

    class DummyText:
        pass

    reg.register("backbone", "tiny_text", DummyText)
    assert reg.has("backbone", "tiny_vit")
    assert reg.get("backbone", "tiny_vit") is DummyViT
    assert reg.get("backbone", "tiny_text") is DummyText
    assert reg.list_names("backbone") == ["tiny_text", "tiny_vit"]
    assert reg.list_names("nonexistent") == []

    # Duplicate name without overwrite must fail.
    _assert_raises(ValueError, reg.register, "backbone", "tiny_vit", DummyText)
    reg.register("backbone", "tiny_vit", DummyText, overwrite=True)
    assert reg.get("backbone", "tiny_vit") is DummyText

    # Missing group or component must raise KeyError.
    _assert_raises(KeyError, reg.get, "missing_group", "x")
    _assert_raises(KeyError, reg.get, "backbone", "missing_name")

    reg.unregister("backbone", "tiny_vit")
    assert not reg.has("backbone", "tiny_vit")


def test_session_store_save_log_and_atomic_rollback(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.sqlite"
    bloom_cfg = BloomConfig()

    with SessionStore(db_path) as store:
        sid = store.create_session(
            task_type=TaskType.IMAGE_CLS,
            label_mode=LabelMode.SINGLE_LABEL,
            config=bloom_cfg,
        )

        # Round 0: human seeds
        seeds = [
            LabelAssignment("s1", ["cat"], "human_seed", 0, 1.0, "seed"),
            LabelAssignment("s2", ["dog"], "human_seed", 0, 1.0, "seed"),
        ]
        assert store.save_assignments(0, seeds) == 2

        # Round 1: auto assignments before rollback
        r1 = [
            LabelAssignment("s3", ["cat"], "bloom_auto", 1, 0.85, "auto"),
            LabelAssignment("s4", ["dog"], "bloom_auto", 1, 0.81, "auto"),
        ]
        store.save_assignments(1, r1)
        store.log_round(
            RoundSummary(
                round_idx=1,
                accepted_count=2,
                unknown_count=0,
                review_count=0,
                audit_error_rate=0.40,
                rolled_back=False,
                tau_sim_used=0.78,
                coverage=1.0,
            )
        )
        assert set(store.get_current_assignments().keys()) == {"s1", "s2", "s3", "s4"}

        # Rollback to round 0: only human seeds must remain.
        remaining = store.rollback_to_round(0)
        assert set(remaining.keys()) == {"s1", "s2"}
        assert remaining["s1"].status == "seed"

        history = store.export_history(session_id=sid)
        assert history["session"]["current_round"] == 0
        assert len(history["rounds"]) == 1
        assert history["rounds"][0]["rolled_back"] is True

        # Re-run round 1 cleanly after tightening threshold, then round 2 and rollback to 1.
        store.save_assignments(1, [LabelAssignment("s3", ["cat"], "bloom_auto", 1, 0.91, "auto")])
        store.log_round(
            RoundSummary(
                round_idx=1,
                accepted_count=1,
                unknown_count=1,
                review_count=0,
                audit_error_rate=0.05,
                rolled_back=False,
                tau_sim_used=0.85,
                coverage=0.75,
            )
        )
        store.save_assignments(2, [LabelAssignment("s4", ["dog"], "bloom_auto", 2, 0.88, "auto")])
        _assert_raises(ValueError, store.rollback_to_round, 5)
        after_r1 = store.rollback_to_round(1)
        assert set(after_r1.keys()) == {"s1", "s2", "s3"}

        # Upsert on (session_id, round_idx) must keep a single updated row for round 1.
        summaries = store.get_round_summaries(session_id=sid)
        assert len(summaries) == 1
        assert summaries[0].round_idx == 1
        assert summaries[0].rolled_back is False
        assert abs(summaries[0].tau_sim_used - 0.85) < 1e-6

        # Verify WAL mode, busy_timeout, and multi-thread safety.
        journal_mode = store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        busy_timeout = store._conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert int(busy_timeout) == 5000

        errors: list[BaseException] = []

        def _worker(worker_idx: int) -> None:
            try:
                store.save_assignments(
                    1,
                    [LabelAssignment(f"mt_{worker_idx}", ["cat"], "bloom_auto", 1, 0.9, "auto")],
                    session_id=sid,
                )
            except BaseException as exc:  # pragma: no cover - failure capture
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert all(f"mt_{i}" in store.get_current_assignments(session_id=sid) for i in range(4))


def test_hashing_and_embedding_cache(tmp_path: Path) -> None:
    samples_a = [
        SampleRecord(id="b", uri_or_text="hello world", modality="text"),
        SampleRecord(id="a", uri_or_text="cat photo", modality="image"),
    ]
    samples_b = [samples_a[1], samples_a[0]]
    samples_c = [
        SampleRecord(id="a", uri_or_text="cat photo", modality="image"),
        SampleRecord(id="b", uri_or_text="changed text", modality="text"),
    ]

    hash_a = compute_dataset_hash(samples_a)
    hash_b = compute_dataset_hash(samples_b)
    hash_c = compute_dataset_hash(samples_c)
    assert hash_a == hash_b
    assert hash_a != hash_c

    env_cache_dir = tmp_path / "env_cache"
    with patch.dict(os.environ, {"SPROUTLY_CACHE_DIR": str(env_cache_dir)}):
        cache = EmbeddingCache()
        assert cache.cache_dir == env_cache_dir
        assert not cache.has("missing_key")
        _assert_raises(FileNotFoundError, cache.load, "missing_key")

        vecs = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
        cache.save("test/key", vecs, sample_ids=["s1", "s2"], metadata={"backbone": "tiny_vit"})
        assert cache.has("test/key")

        # Keys that sanitize identically without a hash prefix must not collide.
        alt_vecs = [[0.0, 0.0, 3.0], [4.0, 0.0, 0.0]]
        cache.save("test:key", alt_vecs, sample_ids=["s3", "s4"], metadata={"backbone": "alt"})
        loaded_a, meta_a = cache.load("test/key")
        loaded_b, meta_b = cache.load("test:key")
        rows_a = loaded_a.tolist() if hasattr(loaded_a, "tolist") else loaded_a
        rows_b = loaded_b.tolist() if hasattr(loaded_b, "tolist") else loaded_b
        assert abs(rows_a[0][0] - 1.0) < 1e-5
        assert abs(rows_b[0][2] - 3.0) < 1e-5
        assert meta_a["sample_ids"] == ["s1", "s2"]
        assert meta_b["sample_ids"] == ["s3", "s4"]

        # Mismatched sample_ids must fail before writing any entry or temp file.
        _assert_raises(ValueError, cache.save, "bad_ids", vecs, sample_ids=["only_one"])
        assert not cache.has("bad_ids")
        leftover_tmps = [p for p in cache.embeddings_dir.iterdir() if p.name.endswith(".tmp")]
        assert leftover_tmps == []

        # Simulated failure during os.replace must preserve existing entry and clean temp files.
        with patch.object(os, "replace", side_effect=OSError("disk full")):
            _assert_raises(OSError, cache.save, "test/key", alt_vecs, sample_ids=["x1", "x2"])
        still_a, still_meta = cache.load("test/key")
        still_rows = still_a.tolist() if hasattr(still_a, "tolist") else still_a
        assert abs(still_rows[0][0] - 1.0) < 1e-5
        assert still_meta["sample_ids"] == ["s1", "s2"]
        leftover_tmps = [p for p in cache.embeddings_dir.iterdir() if p.name.endswith(".tmp")]
        assert leftover_tmps == []


def test_vector_index_cosine_and_edge_cases() -> None:
    index = VectorIndex(use_faiss=False)

    # Empty index search returns empty results without error.
    empty_scores, empty_idx = index.search([[1.0, 0.0, 0.0]], k=5)
    s_rows = empty_scores.tolist() if hasattr(empty_scores, "tolist") else empty_scores
    i_rows = empty_idx.tolist() if hasattr(empty_idx, "tolist") else empty_idx
    assert s_rows == [[]]
    assert i_rows == [[]]

    # Add 3 vectors incrementally across 2 batches (including a zero vector).
    index.add([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]], ids=["x_axis", "y_axis"])
    index.add([[0.0, 0.0, 0.0]], ids=["zero_vec"])
    assert len(index) == 3

    # Query with 1D vector and k > N (k=10 > 3) must clamp to 3.
    scores_1d, ids_1d = index.search_ids([1.0, 0.1, 0.0], k=10)
    assert len(ids_1d[0]) == 3
    assert ids_1d[0][0] == "x_axis"
    s0 = scores_1d[0][0].item() if hasattr(scores_1d[0][0], "item") else scores_1d[0][0]
    assert s0 > 0.99

    # Chunked query search must return exact same order across multiple queries.
    queries = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.2, 0.0], [0.2, 1.0, 0.0]]
    chunked_scores, chunked_indices = index.search(queries, k=2, query_chunk_size=2)
    c_idx_rows = chunked_indices.tolist() if hasattr(chunked_indices, "tolist") else chunked_indices
    assert [row[0] for row in c_idx_rows] == [0, 1, 0, 1]
    _, chunked_ids = index.search_ids(queries, k=2)
    assert [row[0] for row in chunked_ids] == ["x_axis", "y_axis", "x_axis", "y_axis"]

    # Dimension mismatch must raise ValueError.
    _assert_raises(ValueError, index.search, [[1.0, 0.0]], k=1)


def test_vector_index_numpy_backend_with_torch_query() -> None:
    if cache_mod.np is None or cache_mod.torch is None:
        return

    with patch.object(cache_mod, "torch", None):
        np_index = VectorIndex(use_faiss=False)
        assert np_index.backend == "numpy"
        np_index.add([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ids=["x", "y"])
        np_index.add([[0.0, 0.0, 1.0]], ids=["z"])

    q_tensor = cache_mod.torch.tensor([[0.0, 0.95, 0.05], [0.9, 0.1, 0.0]], dtype=cache_mod.torch.float32)
    scores, idx = np_index.search(q_tensor, k=2, query_chunk_size=1)
    assert isinstance(scores, cache_mod.torch.Tensor)
    assert isinstance(idx, cache_mod.torch.Tensor)
    assert idx.tolist()[0][0] == 1
    assert idx.tolist()[1][0] == 0


def test_hardware_presets_autoload_and_repro_cudnn(tmp_path: Path) -> None:
    if hardware_mod.yaml is not None:
        cfg_dir = tmp_path / "Configs"
        cfg_dir.mkdir()
        (cfg_dir / "presets.yaml").write_text(
            "presets:\n  tiny:\n    batch_size: 12\n    num_workers: 0\n    amp_dtype: fp32\n",
            encoding="utf-8",
        )
        old_cwd = Path.cwd()
        try:
            os.chdir(tmp_path)
            with patch.object(hardware_mod, "torch", None):
                hw = detect_hardware()
            assert hw.batch_size == 12
        finally:
            os.chdir(old_cwd)

    fake_cudnn = types.SimpleNamespace(
        is_available=lambda: True,
        deterministic=False,
        benchmark=True,
    )
    fake_torch = types.SimpleNamespace(
        manual_seed=lambda s: None,
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(cudnn=fake_cudnn),
    )
    with patch.object(repro_mod, "torch", fake_torch):
        repro_mod.seed_everything(42)
    assert fake_cudnn.deterministic is True
    assert fake_cudnn.benchmark is False


def test_hf_hub_traversal_guard_and_tmp_cleanup(tmp_path: Path) -> None:
    hub = HFHubManager(repo_id="org/repo", cache_dir=tmp_path, offline=False)
    src_dir = tmp_path / "src_artifacts"
    src_dir.mkdir(parents=True, exist_ok=True)

    for bad_path in ("../escape", "a\\b", "/abs", "..", "foo/../bar"):
        _assert_raises(ValueError, hub.has_remote_path, bad_path)
        _assert_raises(ValueError, hub.download_artifacts, bad_path, tmp_path / "out")
        _assert_raises(ValueError, hub.upload_artifacts, src_dir, path_in_repo=bad_path)

    def _fake_snapshot_download(
        repo_id: str,
        token: str | None,
        allow_patterns: list[str],
        local_dir: str,
        repo_type: str = "dataset",
    ) -> str:
        assert repo_type == "dataset"
        root = Path(local_dir)
        sub = root / "runs" / "valid_run"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "artifact.json").write_text('{"ok": true}', encoding="utf-8")
        return str(root)

    fake_hf_hub = types.ModuleType("huggingface_hub")
    fake_hf_hub.snapshot_download = _fake_snapshot_download  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"huggingface_hub": fake_hf_hub}):
        pulled_dir = hub.download_artifacts("runs/valid_run", tmp_path / "downloaded")

    assert pulled_dir is not None
    assert (pulled_dir / "artifact.json").is_file()
    assert not (tmp_path / "hub_tmp").exists()


def test_vector_index_add_id_mismatch_does_not_corrupt_index() -> None:
    index = VectorIndex(use_faiss=False)
    _assert_raises(ValueError, index.add, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ids=["only_one"])
    assert len(index) == 0
    assert index.dim is None

    index.add([[1.0, 0.0, 0.0]], ids=["first"])
    _assert_raises(ValueError, index.add, [[0.0, 1.0, 0.0]], ids=["a", "b"])
    assert len(index) == 1
    _, found_ids = index.search_ids([0.0, 1.0, 0.0], k=5)
    assert found_ids == [["first"]]


def test_session_store_log_round_updates_current_round_and_rollback_in_tx(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions_sync.sqlite"
    cfg = BloomConfig()
    assert cfg.anchor_seeds is True
    assert BloomConfig.from_dict({"anchor_seeds": False}).anchor_seeds is False

    with SessionStore(db_path) as store:
        store.create_session(
            task_type=TaskType.IMAGE_CLS,
            label_mode=LabelMode.SINGLE_LABEL,
            config=cfg,
        )
        # Round 1 with 0 accepted candidates only calls log_round without save_assignments.
        store.log_round(
            RoundSummary(
                round_idx=1,
                accepted_count=0,
                unknown_count=3,
                review_count=0,
                audit_error_rate=0.0,
                rolled_back=False,
                tau_sim_used=0.78,
                coverage=0.0,
            )
        )
        history = store.export_history()
        assert history["session"]["current_round"] == 1

        # Rollback to 0 must succeed both normally and when already inside a transaction.
        store.rollback_to_round(0)
        assert store.export_history()["session"]["current_round"] == 0

        store.log_round(
            RoundSummary(
                round_idx=1,
                accepted_count=0,
                unknown_count=3,
                review_count=0,
                audit_error_rate=0.0,
                rolled_back=False,
                tau_sim_used=0.78,
                coverage=0.0,
            )
        )
        store._conn.execute("BEGIN;")
        assert store._conn.in_transaction
        store.rollback_to_round(0)
        assert not store._conn.in_transaction
        assert store.export_history()["session"]["current_round"] == 0


def test_resolve_amp_dtype_bf16_fallback_and_visualize_edge_cases(tmp_path: Path) -> None:
    import warnings
    from Sproutly.Core.hardware import resolve_amp_dtype

    bf16_sentinel = hardware_mod.torch.bfloat16 if hardware_mod.torch is not None else "bf16_sentinel"
    fp16_sentinel = hardware_mod.torch.float16 if hardware_mod.torch is not None else "fp16_sentinel"
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: False,
    )
    fake_torch = types.SimpleNamespace(
        cuda=fake_cuda,
        bfloat16=bf16_sentinel,
        float16=fp16_sentinel,
    )
    with patch.object(hardware_mod, "torch", fake_torch):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dtype = resolve_amp_dtype("bf16", "cuda")
        assert dtype == fp16_sentinel
        assert any("bf16" in str(w.message).lower() for w in caught)

    try:
        import torch
        from Sproutly.Utils.visualize import plot_prediction_cases
    except ImportError:
        return

    long_text = "word_" * 80  # > 300 chars without slashes, must not trigger OSError
    bf16_img = torch.rand((3, 16, 16), dtype=torch.bfloat16)
    out_path = tmp_path / "cases.png"
    saved = plot_prediction_cases(
        records=[
            {
                "sample_id": "txt_long",
                "ground_truth": "pos",
                "prediction": "pos",
                "confidence": 0.95,
                "content": long_text,
                "is_correct": True,
            },
            {
                "sample_id": "img_bf16",
                "ground_truth": "cat",
                "prediction": "dog",
                "confidence": 0.61,
                "content": bf16_img,
                "is_correct": False,
            },
        ],
        save_path=out_path,
        top_k=1,
    )
    assert saved.is_file()


def test_detect_hardware_clamps_cuda_num_workers_to_cpu_count() -> None:
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda idx: types.SimpleNamespace(
            name="Tesla T4",
            total_memory=int(15.0 * (1024**3)),
        ),
        is_bf16_supported=lambda: False,
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    with (
        patch.object(hardware_mod, "torch", fake_torch),
        patch.object(hardware_mod.os, "cpu_count", return_value=2),
        patch.object(hardware_mod, "_detect_ram_gb", return_value=12.7),
    ):
        hw = detect_hardware()

    assert hw.device == "cuda"
    assert hw.recommended_preset == "base"
    assert hw.cpu_count == 2
    assert hw.num_workers == 2


def test_resolve_dataloader_kwargs_disables_workers_for_implicit_cpu() -> None:
    try:
        import Sproutly.Tasks.base as tasks_base_mod
        from Sproutly.Tasks.base import TaskPlugin
    except ImportError:
        return

    class _DummyTask(TaskPlugin):
        task_type = TaskType.TEXT_CLS
        name = "dummy"

        def schema_info(self) -> dict[str, object]:
            return {}

        def featurize(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        def adapt(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        def propose(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        def export(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            raise NotImplementedError

    cuda_hw = HardwareProfile(
        device="cuda",
        gpu_name="MockGPU",
        vram_gb=8.0,
        ram_gb=16.0,
        cpu_count=4,
        recommended_preset="small",
        batch_size=8,
        num_workers=2,
        amp_dtype="fp16",
    )
    task_implicit = _DummyTask(hardware=None)
    with patch.object(tasks_base_mod, "detect_hardware", return_value=cuda_hw):
        assert task_implicit._resolve_dataloader_kwargs(None, device="cpu") == {
            "num_workers": 0,
            "pin_memory": False,
        }
        assert task_implicit._resolve_dataloader_kwargs(None, device="cuda") == {
            "num_workers": 2,
            "pin_memory": True,
        }
        assert task_implicit._resolve_dataloader_kwargs(cuda_hw, device="cpu") == {
            "num_workers": 2,
            "pin_memory": False,
        }


def test_bloom_config_extended_fields_and_validation() -> None:
    default_cfg = BloomConfig()
    assert default_cfg.audit_error_mode == "all"
    assert default_cfg.scoring_mode == "max"
    assert default_cfg.centroid_weight == 0.5
    assert default_cfg.cluster_backend == "auto"
    assert default_cfg.hdbscan_max_dim == 64
    assert default_cfg.hdbscan_max_samples == 1000
    assert default_cfg.ensemble_mode == "softmax"
    assert abs(default_cfg.ensemble_temperature - 0.25) < 1e-9
    assert default_cfg.ensemble_weights is None
    assert abs(default_cfg.ensemble_agreement_threshold - 0.75) < 1e-9
    assert default_cfg.adaptive_ensemble_weights is True
    assert abs(default_cfg.ensemble_weight_floor - 0.20) < 1e-9
    assert abs(default_cfg.ensemble_weight_temperature - 0.15) < 1e-9
    assert default_cfg.ensemble_calibrate_confidence is True
    assert abs(default_cfg.zero_shot_prior_weight - 0.35) < 1e-9
    assert default_cfg.adaptive_audit_budget is True
    assert default_cfg.audit_max_total_queries is None
    assert default_cfg.max_probe_train_samples == 4000
    assert abs(default_cfg.cold_start_soft_rollback_max_err - 0.40) < 1e-9
    assert default_cfg.rollback_mode == "cluster_soft"
    assert default_cfg.adaptive_cluster_size is True
    assert default_cfg.high_conf_bypass is True
    assert default_cfg.adaptive_probe_weight is True
    assert abs(default_cfg.probe_weight_max - 0.60) < 1e-9
    assert default_cfg.audit_min_samples == 3

    # Validation guards on new fields.
    _assert_raises(ValueError, BloomConfig, audit_error_mode="invalid")
    _assert_raises(ValueError, BloomConfig, scoring_mode="invalid")
    _assert_raises(ValueError, BloomConfig, centroid_weight=-0.1)
    _assert_raises(ValueError, BloomConfig, centroid_weight=1.1)
    _assert_raises(ValueError, BloomConfig, cluster_backend="dbscan")
    _assert_raises(ValueError, BloomConfig, hdbscan_max_dim=0)
    _assert_raises(ValueError, BloomConfig, hdbscan_max_samples=1)
    _assert_raises(ValueError, BloomConfig, ensemble_mode="average")
    _assert_raises(ValueError, BloomConfig, ensemble_temperature=0.0)
    _assert_raises(ValueError, BloomConfig, ensemble_temperature=-0.1)
    _assert_raises(ValueError, BloomConfig, ensemble_weights=[])
    _assert_raises(ValueError, BloomConfig, ensemble_weights=[0.5, 0.0])
    _assert_raises(ValueError, BloomConfig, ensemble_weights=[0.5, -0.2])
    _assert_raises(ValueError, BloomConfig, ensemble_agreement_threshold=-0.01)
    _assert_raises(ValueError, BloomConfig, ensemble_agreement_threshold=1.01)
    _assert_raises(ValueError, BloomConfig, rollback_mode="hard")
    _assert_raises(ValueError, BloomConfig, probe_weight=0.7, probe_weight_max=0.6)
    _assert_raises(ValueError, BloomConfig, probe_weight=-0.1, probe_weight_max=0.6)
    _assert_raises(ValueError, BloomConfig, probe_weight=0.3, probe_weight_max=1.1)
    _assert_raises(ValueError, BloomConfig, audit_min_samples=-1)
    _assert_raises(ValueError, BloomConfig, ensemble_weight_floor=-0.01)
    _assert_raises(ValueError, BloomConfig, ensemble_weight_floor=1.01)
    _assert_raises(ValueError, BloomConfig, ensemble_weight_temperature=0.0)
    _assert_raises(ValueError, BloomConfig, ensemble_weight_temperature=-0.1)
    _assert_raises(ValueError, BloomConfig, zero_shot_prior_weight=-0.01)
    _assert_raises(ValueError, BloomConfig, zero_shot_prior_weight=1.01)
    _assert_raises(ValueError, BloomConfig, audit_max_total_queries=-1)
    _assert_raises(ValueError, BloomConfig, max_probe_train_samples=9)
    _assert_raises(ValueError, BloomConfig, cold_start_soft_rollback_max_err=-0.01)
    _assert_raises(ValueError, BloomConfig, cold_start_soft_rollback_max_err=1.01)

    weighted_cfg = BloomConfig(
        ensemble_mode="vote",
        ensemble_temperature=0.25,
        ensemble_weights=[1.0, 2.0],
        rollback_mode="round",
        probe_weight=0.2,
        probe_weight_max=0.8,
        audit_min_samples=0,
    )
    assert weighted_cfg.ensemble_mode == "vote"
    assert weighted_cfg.ensemble_weights == [1.0, 2.0]
    assert weighted_cfg.rollback_mode == "round"
    assert weighted_cfg.audit_min_samples == 0

    # Verify updated Configs/bloom.yaml loads cleanly when PyYAML is available.
    repo_root = Path(__file__).resolve().parents[1]
    if getattr(repro_mod, "yaml", None) is not None:
        bloom_yaml = BloomConfig.from_yaml(repo_root / "Configs" / "bloom.yaml")
        assert abs(bloom_yaml.tau_min - 0.15) < 1e-9
        assert abs(bloom_yaml.tau_step_down - 0.05) < 1e-9
        assert abs(bloom_yaml.tau_step_up - 0.03) < 1e-9
        assert abs(bloom_yaml.tau_margin - 0.03) < 1e-9
        assert abs(bloom_yaml.rho - 0.70) < 1e-9
        assert abs(bloom_yaml.calibrate_quantile - 0.70) < 1e-9
        assert bloom_yaml.max_consecutive_rollbacks == 3
        assert bloom_yaml.audit_sample_size == 8
        assert abs(bloom_yaml.audit_ratio - 0.05) < 1e-9
        assert bloom_yaml.audit_min_samples == 3
        assert abs(bloom_yaml.audit_boundary_ratio - 0.25) < 1e-9
        assert bloom_yaml.audit_error_mode == "random_only"
        assert bloom_yaml.scoring_mode == "centroid_max"
        assert abs(bloom_yaml.centroid_weight - 0.5) < 1e-9
        assert bloom_yaml.cluster_backend == "auto"
        assert bloom_yaml.hdbscan_max_dim == 64
        assert bloom_yaml.hdbscan_max_samples == 1000
        assert abs(bloom_yaml.probe_weight - 0.30) < 1e-9
        assert abs(bloom_yaml.probe_weight_max - 0.60) < 1e-9
        assert bloom_yaml.adaptive_probe_weight is True
        assert bloom_yaml.rollback_mode == "cluster_soft"
        assert bloom_yaml.adaptive_cluster_size is True
        assert bloom_yaml.high_conf_bypass is True
        assert bloom_yaml.ensemble_mode == "softmax"
        assert abs(bloom_yaml.ensemble_temperature - 0.25) < 1e-9
        assert bloom_yaml.ensemble_weights is None
        assert abs(bloom_yaml.ensemble_agreement_threshold - 0.75) < 1e-9
        assert bloom_yaml.adaptive_ensemble_weights is True
        assert abs(bloom_yaml.ensemble_weight_floor - 0.20) < 1e-9
        assert abs(bloom_yaml.ensemble_weight_temperature - 0.15) < 1e-9
        assert bloom_yaml.ensemble_calibrate_confidence is True
        assert abs(bloom_yaml.zero_shot_prior_weight - 0.35) < 1e-9
        assert bloom_yaml.adaptive_audit_budget is True
        assert bloom_yaml.audit_max_total_queries is None
        assert bloom_yaml.max_probe_train_samples == 4000
        assert abs(bloom_yaml.cold_start_soft_rollback_max_err - 0.40) < 1e-9

        models_yaml = repro_mod.load_yaml_config(repo_root / "Configs" / "models.yaml")
        assert "openai/clip-vit-base-patch16" in models_yaml["ensemble_defaults"]["vision"]
        base_vision_entries = {e["name"]: e for e in models_yaml["vision"]["base"]}
        assert "openai/clip-vit-base-patch16" in base_vision_entries
        assert base_vision_entries["openai/clip-vit-base-patch16"]["zero_shot"] is True
        assert "vit_base_patch16_clip_224.openai" in base_vision_entries

        bench_yaml = repro_mod.load_yaml_config(repo_root / "Configs" / "benchmark.yaml")
        grid = bench_yaml["ablation_grid"]
        assert grid["ensemble_temperature"] == [0.10, 0.25, 0.40]
        assert grid["adaptive_ensemble_weights"] == [False, True]
        assert grid["zero_shot_prior_weight"] == [0.0, 0.35]


def test_oracle_and_callback_auditor_random_only_rollback_error_mode() -> None:
    import random
    from Sproutly.Engine.oracle import (
        InteractiveCallbackAuditor,
        OracleAuditor,
        _select_audit_batch_split,
    )

    # Lowest-confidence boundary candidates (s0..s2) are wrong; random candidates (s3..s9) are right.
    gt = {f"s{i}": ["dog"] if i < 3 else ["cat"] for i in range(10)}
    candidates = [
        LabelAssignment(
            sample_id=f"s{i}",
            labels=["cat"],
            source="auto",
            round_idx=1,
            confidence=0.50 + 0.04 * i,
            status="auto",
        )
        for i in range(10)
    ]

    boundary_batch, random_batch = _select_audit_batch_split(
        candidates, sample_size=10, boundary_ratio=0.30, rng=random.Random(42)
    )
    assert [c.sample_id for c in boundary_batch] == ["s0", "s1", "s2"]
    assert len(random_batch) == 7
    assert set(c.sample_id for c in boundary_batch).isdisjoint(c.sample_id for c in random_batch)

    _assert_raises(ValueError, OracleAuditor, gt, rollback_error_mode="invalid")
    _assert_raises(ValueError, InteractiveCallbackAuditor, None, rollback_error_mode="invalid")

    all_auditor = OracleAuditor(
        ground_truth=gt,
        sample_size=10,
        boundary_ratio=0.30,
        seed=42,
        rollback_error_mode="all",
    )
    reviewed_all, err_all = all_auditor.audit(candidates, round_idx=1)
    assert len(reviewed_all) == 10
    assert all_auditor.total_human_queries == 10
    assert abs(err_all - 0.30) < 1e-6

    random_auditor = OracleAuditor(
        ground_truth=gt,
        sample_size=10,
        boundary_ratio=0.30,
        seed=42,
        rollback_error_mode="random_only",
    )
    reviewed_rand, err_rand = random_auditor.audit(candidates, round_idx=1)
    assert len(reviewed_rand) == 10
    assert random_auditor.total_human_queries == 10
    assert abs(err_rand - 0.0) < 1e-6
    reviewed_map = {item.sample_id: item for item in reviewed_rand}
    assert reviewed_map["s0"].labels == ["dog"]
    assert reviewed_map["s1"].labels == ["dog"]
    assert reviewed_map["s2"].labels == ["dog"]

    # When boundary_ratio=1.0 (random_batch empty), fall back to all audited candidates.
    boundary_only_auditor = OracleAuditor(
        ground_truth=gt,
        sample_size=3,
        boundary_ratio=1.0,
        seed=42,
        rollback_error_mode="random_only",
    )
    _, err_boundary_only = boundary_only_auditor.audit(candidates, round_idx=1)
    assert abs(err_boundary_only - 1.0) < 1e-6
    assert boundary_only_auditor.total_human_queries == 3

    # InteractiveCallbackAuditor with list return ignores boundary errors in random_only mode.
    def _list_cb(batch: list[LabelAssignment], r_idx: int) -> list[LabelAssignment]:
        return [
            LabelAssignment(
                sample_id=item.sample_id,
                labels=gt[item.sample_id],
                source="interactive",
                round_idx=r_idx,
                confidence=1.0,
                status="reviewed",
            )
            for item in batch
        ]

    cb_list_auditor = InteractiveCallbackAuditor(
        callback=_list_cb,
        sample_size=10,
        boundary_ratio=0.30,
        seed=42,
        rollback_error_mode="random_only",
    )
    cb_reviewed, cb_err = cb_list_auditor.audit(candidates, round_idx=1)
    assert len(cb_reviewed) == 10
    assert cb_list_auditor.total_human_queries == 10
    assert abs(cb_err - 0.0) < 1e-6

    # Tuple return from callback preserves explicit error_rate even in random_only mode.
    cb_tuple_auditor = InteractiveCallbackAuditor(
        callback=lambda batch, r_idx: (_list_cb(batch, r_idx), 0.42),
        sample_size=10,
        boundary_ratio=0.30,
        seed=42,
        rollback_error_mode="random_only",
    )
    _, cb_tuple_err = cb_tuple_auditor.audit(candidates, round_idx=1)
    assert abs(cb_tuple_err - 0.42) < 1e-6
    assert cb_tuple_auditor.total_human_queries == 10


def test_bloom_config_p0_p2_fields_yaml_and_validation() -> None:
    cfg = BloomConfig()
    assert cfg.multilabel_audit_metric == "jaccard"
    assert abs(cfg.multilabel_rho - 0.50) < 1e-9
    assert abs(cfg.multilabel_probe_weight_max - 0.80) < 1e-9
    assert cfg.max_low_yield_rounds == 2
    assert abs(cfg.probe_refit_min_growth - 0.10) < 1e-9
    assert cfg.adaptive_zero_shot_prior is True
    assert abs(cfg.multilabel_cold_start_soft_rollback_max_err - 0.60) < 1e-9

    _assert_raises(ValueError, BloomConfig, multilabel_audit_metric="hamming")
    _assert_raises(ValueError, BloomConfig, multilabel_rho=-0.01)
    _assert_raises(ValueError, BloomConfig, multilabel_rho=1.01)
    _assert_raises(ValueError, BloomConfig, probe_weight=0.4, multilabel_probe_weight_max=0.3)
    _assert_raises(ValueError, BloomConfig, probe_weight=0.3, multilabel_probe_weight_max=1.01)
    _assert_raises(ValueError, BloomConfig, max_low_yield_rounds=-1)
    _assert_raises(ValueError, BloomConfig, probe_refit_min_growth=-0.01)
    _assert_raises(ValueError, BloomConfig, probe_refit_min_growth=1.01)
    _assert_raises(ValueError, BloomConfig, multilabel_cold_start_soft_rollback_max_err=-0.01)
    _assert_raises(ValueError, BloomConfig, multilabel_cold_start_soft_rollback_max_err=1.01)

    valid_custom = BloomConfig(
        multilabel_audit_metric="f1",
        multilabel_rho=0.45,
        probe_weight=0.30,
        multilabel_probe_weight_max=0.90,
        max_low_yield_rounds=0,
        probe_refit_min_growth=0.0,
        adaptive_zero_shot_prior=False,
    )
    assert valid_custom.multilabel_audit_metric == "f1"
    assert abs(valid_custom.multilabel_rho - 0.45) < 1e-9
    assert valid_custom.max_low_yield_rounds == 0
    assert valid_custom.adaptive_zero_shot_prior is False

    repo_root = Path(__file__).resolve().parents[1]
    if getattr(repro_mod, "yaml", None) is not None:
        bloom_yaml = BloomConfig.from_yaml(repo_root / "Configs" / "bloom.yaml")
        assert bloom_yaml.multilabel_audit_metric == "jaccard"
        assert abs(bloom_yaml.multilabel_rho - 0.50) < 1e-9
        assert abs(bloom_yaml.multilabel_probe_weight_max - 0.80) < 1e-9
        assert bloom_yaml.max_low_yield_rounds == 2
        assert abs(bloom_yaml.probe_refit_min_growth - 0.10) < 1e-9
        assert bloom_yaml.adaptive_zero_shot_prior is True
        assert abs(bloom_yaml.multilabel_cold_start_soft_rollback_max_err - 0.60) < 1e-9


def _run_all() -> None:
    tests = [obj for name, obj in globals().items() if name.startswith("test_") and callable(obj)]
    for test_fn in tests:
        sig = inspect.signature(test_fn)
        if "tmp_path" in sig.parameters:
            with tempfile.TemporaryDirectory() as tmp:
                test_fn(Path(tmp))
        else:
            test_fn()
        print(f"PASS: {test_fn.__name__}")
    print(f"All {len(tests)} tests passed.")


if __name__ == "__main__":
    _run_all()
