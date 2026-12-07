"""Unit tests for Sproutly.Core (schemas, registry, session store, cache, vector index)."""

from __future__ import annotations

import inspect
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from Sproutly.Core import (
    AdaptConfig,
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
    compute_adapter_fingerprint,
    compute_dataset_hash,
)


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

    hw = HardwareProfile(
        device="cpu",
        gpu_name=None,
        vram_gb=0.0,
        ram_gb=16.0,
        cpu_count=8,
        recommended_preset="tiny",
        batch_size=8,
        num_workers=0,
        amp_dtype="fp32",
    )
    adapt_cfg = AdaptConfig()
    tuned = adapt_cfg.resolve_with_hardware(hw)
    assert tuned.training.batch_size == 8
    assert tuned.training.amp_dtype == "fp32"
    assert adapt_cfg.training.amp_dtype == "auto"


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
        store.save_assignments(2, [LabelAssignment("s4", ["dog"], "bloom_auto", 2, 0.88, "auto")])
        _assert_raises(ValueError, store.rollback_to_round, 5)
        after_r1 = store.rollback_to_round(1)
        assert set(after_r1.keys()) == {"s1", "s2", "s3"}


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

    cfg1 = AdaptConfig()
    cfg2 = AdaptConfig.from_dict({"lora": {"rank": 16}})
    fp1 = compute_adapter_fingerprint(hash_a, "tiny_vit", cfg1)
    fp1_repeat = compute_adapter_fingerprint(hash_a, "tiny_vit", cfg1)
    fp2 = compute_adapter_fingerprint(hash_a, "tiny_vit", cfg2)
    assert fp1.fingerprint_id == fp1_repeat.fingerprint_id
    assert fp1.fingerprint_id != fp2.fingerprint_id

    env_cache_dir = tmp_path / "env_cache"
    with patch.dict(os.environ, {"SPROUTLY_CACHE_DIR": str(env_cache_dir)}):
        cache = EmbeddingCache()
        assert cache.cache_dir == env_cache_dir
        assert not cache.has("missing_key")
        _assert_raises(FileNotFoundError, cache.load, "missing_key")

        vecs = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
        cache.save("test/key", vecs, sample_ids=["s1", "s2"], metadata={"backbone": "tiny_vit"})
        assert cache.has("test/key")

        loaded, meta = cache.load("test/key")
        loaded_rows = loaded.tolist() if hasattr(loaded, "tolist") else loaded
        assert len(loaded_rows) == 2
        assert abs(loaded_rows[0][0] - 1.0) < 1e-5
        assert abs(loaded_rows[1][1] - 2.0) < 1e-5
        assert meta["sample_ids"] == ["s1", "s2"]
        assert meta["metadata"]["backbone"] == "tiny_vit"

        _assert_raises(ValueError, cache.save, "bad_ids", vecs, sample_ids=["only_one"])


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

    # Dimension mismatch must raise ValueError.
    _assert_raises(ValueError, index.search, [[1.0, 0.0]], k=1)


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
