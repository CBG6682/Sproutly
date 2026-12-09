"""Unit tests for Sproutly Gradio UI controller, callbacks, and edge cases."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import Sproutly.Ui.gradio_app as gradio_mod
from Sproutly.Core.schemas import LabelAssignment, LabelMode
from Sproutly.Engine.bloom_loop import BloomEngine
from Sproutly.Ui import SproutlyUIController, build_gradio_app, launch_app
from Sproutly.cli import run_export_pipeline


class _DummyComponent:
    """Minimal mock Gradio component recording click handlers."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs
        self.clicks: list[dict[str, Any]] = []

    def click(self, fn: Any, inputs: list[Any], outputs: list[Any]) -> None:
        self.clicks.append({"fn": fn, "inputs": inputs, "outputs": outputs})


class _DummyContext:
    """Minimal mock context manager for Blocks, Tab, and Row."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs
        self.launched_with: dict[str, Any] | None = None

    def __enter__(self) -> "_DummyContext":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def launch(self, **kwargs: Any) -> dict[str, Any]:
        self.launched_with = kwargs
        return kwargs


class _DummyGradio:
    """Lightweight mock gradio namespace to test build_gradio_app without opening a server."""

    def __init__(self) -> None:
        self.buttons: list[_DummyComponent] = []
        self.last_blocks: _DummyContext | None = None

    def Blocks(self, *args: Any, **kwargs: Any) -> _DummyContext:
        self.last_blocks = _DummyContext(*args, **kwargs)
        return self.last_blocks

    def Tab(self, *args: Any, **kwargs: Any) -> _DummyContext:
        return _DummyContext(*args, **kwargs)

    def Row(self, *args: Any, **kwargs: Any) -> _DummyContext:
        return _DummyContext(*args, **kwargs)

    def Markdown(self, *args: Any, **kwargs: Any) -> _DummyComponent:
        return _DummyComponent(*args, **kwargs)

    def Textbox(self, *args: Any, **kwargs: Any) -> _DummyComponent:
        return _DummyComponent(*args, **kwargs)

    def Dropdown(self, *args: Any, **kwargs: Any) -> _DummyComponent:
        return _DummyComponent(*args, **kwargs)

    def Number(self, *args: Any, **kwargs: Any) -> _DummyComponent:
        return _DummyComponent(*args, **kwargs)

    def Checkbox(self, *args: Any, **kwargs: Any) -> _DummyComponent:
        return _DummyComponent(*args, **kwargs)

    def Button(self, *args: Any, **kwargs: Any) -> _DummyComponent:
        btn = _DummyComponent(*args, **kwargs)
        self.buttons.append(btn)
        return btn

    def Dataframe(self, *args: Any, **kwargs: Any) -> _DummyComponent:
        return _DummyComponent(*args, **kwargs)

    def Image(self, *args: Any, **kwargs: Any) -> _DummyComponent:
        return _DummyComponent(*args, **kwargs)

    def Gallery(self, *args: Any, **kwargs: Any) -> _DummyComponent:
        return _DummyComponent(*args, **kwargs)

    def State(self, *args: Any, **kwargs: Any) -> _DummyComponent:
        return _DummyComponent(*args, **kwargs)


class TestSproutlyUI(unittest.TestCase):
    """Test UI state transitions, rollback edge cases, and Gradio wiring."""

    def test_empty_session_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = SproutlyUIController(session_dir=tmp)
            hw_text = ctrl.get_hardware_summary()
            self.assertIn("Device:", hw_text)

            for res in [
                ctrl.add_seed("s0", "cat"),
                ctrl.apply_bulk_seeds("s0: cat"),
                ctrl.extract_features(),
                ctrl.re_featurize_ensemble(),
                ctrl.step_bloom_round(),
                ctrl.run_auto_bloom(),
                ctrl.undo_round(),
                ctrl.submit_review("s0", "cat", action="approve"),
                ctrl.render_projection(method="pca"),
                ctrl.export_results(output_dir=tmp, fmt="csv"),
            ]:
                self.assertFalse(res["ok"])
                self.assertIn("empty", res["message"].lower())

    def test_end_to_end_step_bloom_undo_review_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctrl = SproutlyUIController(session_dir=tmp_path)

            # Tab 1: Load synthetic text dataset.
            load_res = ctrl.load_dataset(
                task_name="text_cls",
                label_mode="single_label",
                data_source="synthetic",
                synthetic_count=10,
            )
            self.assertTrue(load_res["ok"], load_res["message"])
            self.assertEqual(load_res["sample_count"], 10)
            self.assertEqual(load_res["seed_count"], 4)

            # Edge case: undo at round 0 should report nothing to undo.
            undo0 = ctrl.undo_round()
            self.assertFalse(undo0["ok"])
            self.assertIn("round 0", undo0["message"].lower())

            # Tab 2: Add single & bulk seeds and extract embeddings.
            add_res = ctrl.add_seed("syn_004", "alpha")
            self.assertTrue(add_res["ok"])
            bad_seed = ctrl.add_seed("missing_id", "alpha")
            self.assertFalse(bad_seed["ok"])

            bulk_res = ctrl.apply_bulk_seeds('{"syn_005": ["beta"]}')
            self.assertTrue(bulk_res["ok"])
            self.assertEqual(bulk_res["seed_count"], 6)

            feat_res = ctrl.extract_features()
            self.assertTrue(feat_res["ok"])
            self.assertEqual(feat_res["embedding_shape"][0], 10)

            # Tab 3: Run 1 incremental Bloom round with queue_for_review audit mode.
            step1 = ctrl.step_bloom_round(
                tau_sim=0.50,
                tau_margin=0.0,
                rho=0.5,
                eps=0.5,
                min_cluster_size=2,
                audit_sample_size=2,
                audit_mode="queue_for_review",
            )
            self.assertTrue(step1["ok"], step1["message"])
            self.assertEqual(ctrl.state.current_round, 1)
            self.assertEqual(len(ctrl.state.round_summaries), 1)

            # Submit review for a queued or unknown sample.
            target_sid = "syn_006"
            rev_res = ctrl.submit_review(target_sid, "alpha", action="relabel")
            self.assertTrue(rev_res["ok"], rev_res["message"])
            self.assertEqual(ctrl.state.assignments[target_sid].status, "reviewed")
            self.assertEqual(ctrl.state.assignments[target_sid].labels, ["alpha"])

            # Undo Round 1 -> back to Round 0 in SessionStore.
            undo1 = ctrl.undo_round()
            self.assertTrue(undo1["ok"], undo1["message"])
            self.assertEqual(ctrl.state.current_round, 0)
            assert ctrl.state.session_store is not None
            summaries = ctrl.state.session_store.get_round_summaries(ctrl.state.session_id)
            self.assertTrue(summaries[-1].rolled_back)

            # High audit error rate triggers automatic round rollback guard.
            def _high_err_audit(cands: list[LabelAssignment], r_idx: int) -> tuple[list[LabelAssignment], float]:
                return list(cands), 0.9

            prev_tau = ctrl.state.tau_sim_current
            step_rb = ctrl.step_bloom_round(
                tau_sim=0.50,
                tau_margin=0.0,
                rho=0.5,
                eps=0.1,
                min_cluster_size=2,
                audit_callback=_high_err_audit,
            )
            self.assertTrue(step_rb["ok"])
            self.assertIn("rolled back", step_rb["message"].lower())
            self.assertEqual(ctrl.state.current_round, 0)
            self.assertGreaterEqual(ctrl.state.tau_sim_current, prev_tau)

            # Run full Auto Bloom via BloomEngine.
            auto_res = ctrl.run_auto_bloom(
                tau_sim=0.55,
                tau_margin=0.0,
                rho=0.5,
                min_cluster_size=2,
                max_rounds=2,
            )
            self.assertTrue(auto_res["ok"], auto_res["message"])
            self.assertGreaterEqual(auto_res["coverage"], 0.5)

            # Tab 4: Generate 2D projection and export CSV.
            proj_res = ctrl.render_projection(method="pca")
            self.assertTrue(proj_res["ok"], proj_res["message"])
            self.assertTrue(Path(proj_res["image_path"]).exists())

            exp_dir = tmp_path / "exported"
            exp_res = ctrl.export_results(output_dir=str(exp_dir), fmt="csv")
            self.assertTrue(exp_res["ok"], exp_res["message"])
            self.assertTrue(Path(exp_res["export_path"]).exists())

    def test_tabular_multilabel_load_and_bloom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "texts.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "text", "label"])
                writer.writerow(["d0", "sunny warm beach day", "nature;outdoor"])
                writer.writerow(["d1", "indoor coding python script", "tech"])
                writer.writerow(["d2", "mountain forest trail hike", ""])
                writer.writerow(["d3", "gpu server neural network", ""])

            ctrl = SproutlyUIController(session_dir=tmp_path)
            res = ctrl.load_dataset(
                task_name="text_cls",
                label_mode=LabelMode.MULTI_LABEL,
                data_source="tabular",
                data_path=str(csv_path),
                text_col="text",
                label_col="label",
                id_col="id",
                delimiter=";",
            )
            self.assertTrue(res["ok"], res["message"])
            self.assertEqual(res["sample_count"], 4)
            self.assertEqual(ctrl.state.seed_labels["d0"], ["nature", "outdoor"])

            step_res = ctrl.step_bloom_round(tau_sim=0.45, tau_margin=0.0, min_cluster_size=2)
            self.assertTrue(step_res["ok"], step_res["message"])

    def test_missing_gradio_raises_helpful_importerror(self) -> None:
        with patch.object(gradio_mod, "HAS_GRADIO", False), patch.object(gradio_mod, "gr", None):
            with self.assertRaises(ImportError) as ctx1:
                build_gradio_app()
            self.assertIn("pip install sproutly[ui]", str(ctx1.exception))

            with self.assertRaises(ImportError) as ctx2:
                launch_app()
            self.assertIn("pip install sproutly[ui]", str(ctx2.exception))

    def test_build_and_launch_with_mocked_gradio(self) -> None:
        dummy_gr = _DummyGradio()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(gradio_mod, "HAS_GRADIO", True), patch.object(gradio_mod, "gr", dummy_gr):
                demo = build_gradio_app(session_dir=tmp)
                self.assertIsNotNone(demo)
                # Verify all 12 action buttons were wired without opening a server.
                self.assertEqual(len(dummy_gr.buttons), 12)
                for btn in dummy_gr.buttons:
                    self.assertEqual(len(btn.clicks), 1)

                # Trigger Load button callback directly with per-session gr.State=None.
                load_btn = dummy_gr.buttons[1]
                load_fn = load_btn.clicks[0]["fn"]
                ctrl_a, status, gallery, preview, assignments, review_rows, round_rows, tau_val = load_fn(
                    None, "image_cls", "single_label", "synthetic", "", "", "text", "label", "", ";", 8
                )
                self.assertIsInstance(ctrl_a, SproutlyUIController)
                self.assertIn("Loaded 8 samples", status)
                self.assertEqual(len(gallery), 8)
                self.assertEqual(len(preview), 8)
                self.assertEqual(len(assignments), 8)
                self.assertEqual(review_rows, [])
                self.assertEqual(round_rows, [])
                self.assertGreater(tau_val, 0.0)

                # A second session with gr.State=None receives an isolated controller instance.
                ctrl_b, *_ = load_fn(
                    None, "text_cls", "single_label", "synthetic", "", "", "text", "label", "", ";", 6
                )
                self.assertIsInstance(ctrl_b, SproutlyUIController)
                self.assertIsNot(ctrl_a, ctrl_b)
                self.assertEqual(ctrl_a.state.task_name, "image_cls")
                self.assertEqual(ctrl_b.state.task_name, "text_cls")
                ctrl_a.close()
                ctrl_b.close()

                # Verify session.db naming aligns with CLI export/eval pipelines.
                self.assertTrue((Path(tmp) / "session.db").exists())
                self.assertFalse((Path(tmp) / "session.sqlite").exists())
                exported = run_export_pipeline(
                    session_db=Path(tmp) / "session.db",
                    output_dir=Path(tmp) / "cli_export",
                    fmt="csv",
                )
                self.assertTrue(exported.exists())

                launch_out = launch_app(session_dir=tmp, server_port=7899, share=False)
                self.assertEqual(launch_out["server_port"], 7899)
                self.assertFalse(launch_out["share"])
                self.assertIn(str(tmp), launch_out["allowed_paths"])

                launch_with_extra = launch_app(session_dir=tmp, allowed_paths=["/extra"])
                self.assertIn(str(tmp), launch_with_extra["allowed_paths"])
                self.assertIn("/extra", launch_with_extra["allowed_paths"])

    def test_step_round_delegates_to_bloom_engine_and_resets_prototype_bank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = SproutlyUIController(session_dir=tmp)
            ctrl.load_dataset(task_name="text_cls", data_source="synthetic", synthetic_count=10)
            first_store = ctrl.state.session_store
            assert first_store is not None

            # Re-loading dataset closes the old SessionStore before opening a new one.
            ctrl.load_dataset(task_name="text_cls", data_source="synthetic", synthetic_count=10)
            self.assertIsNot(ctrl.state.session_store, first_store)

            ctrl.extract_features()
            with patch.object(
                BloomEngine,
                "step_round",
                autospec=True,
                side_effect=BloomEngine.step_round,
            ) as spy_step:
                step1 = ctrl.step_bloom_round(tau_sim=0.55, tau_margin=0.0, min_cluster_size=2)
                self.assertTrue(step1["ok"], step1["message"])
                self.assertEqual(spy_step.call_count, 1)
            self.assertIsNotNone(ctrl.state.prototype_bank)

            # Adding a seed or submitting a review invalidates cached prototype_bank.
            ctrl.add_seed("syn_004", "alpha")
            self.assertIsNone(ctrl.state.prototype_bank)

            ctrl.step_bloom_round(tau_sim=0.55, tau_margin=0.0, min_cluster_size=2)
            self.assertIsNotNone(ctrl.state.prototype_bank)
            ctrl.submit_review("syn_006", "beta", action="relabel")
            self.assertIsNone(ctrl.state.prototype_bank)

            # Re-featurizing ensemble resets both per_backbone_banks, prototype_bank, and undo_stack.
            ctrl.step_bloom_round(tau_sim=0.52, tau_margin=0.0, min_cluster_size=2)
            self.assertGreater(len(ctrl.state.undo_stack), 0)
            refeat_res = ctrl.re_featurize_ensemble(ensemble_mode="softmax", ensemble_temperature=0.10)
            self.assertTrue(refeat_res["ok"], refeat_res["message"])
            self.assertIsNone(ctrl.state.prototype_bank)
            self.assertEqual(ctrl.state.per_backbone_banks, [])
            self.assertEqual(ctrl.state.undo_stack, [])
            ctrl.close()

    def test_ui_real_backbone_defaults_zero_candidate_undo_and_auto_bloom_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = SproutlyUIController(session_dir=tmp)
            img_task = ctrl._build_task("image_cls", LabelMode.SINGLE_LABEL, "vit_small_patch14_dinov2.lvd142m", None)
            txt_task = ctrl._build_task("text_cls", LabelMode.SINGLE_LABEL, "xlm-roberta-base", None)
            self.assertEqual(img_task.image_size, (224, 224))
            self.assertEqual(txt_task.max_length, 256)

            ctrl.load_dataset(task_name="text_cls", data_source="synthetic", synthetic_count=10)
            ctrl.extract_features()
            assert ctrl.state.session_store is not None

            # Zero-candidate round followed by undo_round must not crash with ValueError.
            zero_step = ctrl.step_bloom_round(tau_sim=0.9999, tau_margin=0.9, min_cluster_size=2)
            self.assertTrue(zero_step["ok"], zero_step["message"])
            undo_zero = ctrl.undo_round()
            self.assertTrue(undo_zero["ok"], undo_zero["message"])
            self.assertEqual(ctrl.state.current_round, 0)

            # Even if controller current_round drifts ahead of SQLite current_round, undo_round syncs safely.
            ctrl.state.current_round = 1
            undo_desync = ctrl.undo_round()
            self.assertFalse(undo_desync["ok"])
            self.assertEqual(ctrl.state.current_round, 0)

            # First Auto Bloom run populates multiple rounds; second Auto Bloom clears stale higher rounds.
            first_auto = ctrl.run_auto_bloom(
                tau_sim=0.45,
                tau_margin=0.0,
                rho=0.5,
                min_cluster_size=2,
                max_rounds=3,
            )
            self.assertTrue(first_auto["ok"], first_auto["message"])
            first_assignments = ctrl.state.session_store.get_current_assignments(ctrl.state.session_id)
            self.assertGreater(
                sum(1 for a in first_assignments.values() if a.round_idx > 0 and a.status in ("auto", "reviewed")),
                0,
            )

            second_auto = ctrl.run_auto_bloom(
                tau_sim=0.9999,
                tau_margin=0.9,
                rho=0.5,
                min_cluster_size=2,
                max_rounds=1,
            )
            self.assertTrue(second_auto["ok"], second_auto["message"])
            second_assignments = ctrl.state.session_store.get_current_assignments(ctrl.state.session_id)
            self.assertEqual(
                sum(1 for a in second_assignments.values() if a.round_idx > 0 and a.status in ("auto", "reviewed")),
                0,
            )
            ctrl.close()

    def test_bloom_config_auto_calibrate_and_bank_auditor_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = SproutlyUIController(session_dir=tmp)
            default_cfg = gradio_mod._load_default_bloom_config()

            # Default _build_bloom_config() preserves auto_calibrate_tau from Configs/bloom.yaml.
            cfg_default = ctrl._build_bloom_config()
            self.assertEqual(cfg_default.auto_calibrate_tau, default_cfg.auto_calibrate_tau)

            # Explicit tau_sim / tau_margin disables auto_calibrate_tau unless explicitly requested.
            cfg_explicit = ctrl._build_bloom_config(tau_sim=0.9999, tau_margin=0.9)
            self.assertFalse(cfg_explicit.auto_calibrate_tau)
            self.assertAlmostEqual(cfg_explicit.tau_sim, 0.9999, places=6)
            self.assertAlmostEqual(cfg_explicit.tau_margin, 0.9, places=6)
            self.assertGreaterEqual(cfg_explicit.tau_max, 0.9999)

            cfg_forced_cal = ctrl._build_bloom_config(tau_sim=0.9999, auto_calibrate_tau=True)
            self.assertTrue(cfg_forced_cal.auto_calibrate_tau)

            ctrl.load_dataset(task_name="text_cls", data_source="synthetic", synthetic_count=10)
            ctrl.extract_features()

            # _ensure_prototype_bank propagates anchor_seeds, scoring_mode, and centroid_weight.
            bank = ctrl._ensure_prototype_bank(cfg_explicit)
            self.assertEqual(bank.anchor_seeds, cfg_explicit.anchor_seeds)
            self.assertEqual(bank.scoring_mode, cfg_explicit.scoring_mode)
            self.assertAlmostEqual(bank.centroid_weight, cfg_explicit.centroid_weight, places=6)

            # _build_auditor propagates rollback_error_mode.
            auditor = ctrl._build_auditor(
                audit_mode="auto_approve",
                sample_size=cfg_explicit.audit_sample_size,
                boundary_ratio=cfg_explicit.audit_boundary_ratio,
                seed=cfg_explicit.seed,
                rollback_error_mode=cfg_explicit.audit_error_mode,
            )
            self.assertEqual(auditor.rollback_error_mode, cfg_explicit.audit_error_mode)

            # run_auto_bloom with explicit tau_sim/tau_margin does not call calibrate_tau_thresholds.
            with patch(
                "Sproutly.Engine.bloom_loop.calibrate_tau_thresholds",
                side_effect=AssertionError("calibrate_tau_thresholds should not be called"),
            ) as spy_cal:
                auto_res = ctrl.run_auto_bloom(
                    tau_sim=0.9999,
                    tau_margin=0.9,
                    rho=0.5,
                    min_cluster_size=2,
                    max_rounds=1,
                )
            self.assertTrue(auto_res["ok"], auto_res["message"])
            self.assertEqual(spy_cal.call_count, 0)
            self.assertAlmostEqual(ctrl.state.tau_sim_current, 0.9999, places=6)
            if ctrl.state.round_summaries:
                self.assertAlmostEqual(ctrl.state.round_summaries[0].tau_sim_used, 0.9999, places=6)
            ctrl.close()

    def test_multi_backbone_ensemble_step_auto_and_undo(self) -> None:
        import torch
        import torch.nn.functional as F
        from Sproutly.Tasks import TextClassificationTask

        with tempfile.TemporaryDirectory() as tmp:
            ctrl = SproutlyUIController(session_dir=tmp)
            load_res = ctrl.load_dataset(
                task_name="text_cls",
                label_mode="single_label",
                data_source="synthetic",
                backbone_name="TinySyntheticTextEncoder",
                synthetic_count=10,
                extra_backbones="TfidfSvdTextBackbone",
                ensemble_mode="softmax",
                ensemble_temperature=0.10,
            )
            self.assertTrue(load_res["ok"], load_res["message"])
            self.assertEqual(ctrl.state.backbone_names, ["TinySyntheticTextEncoder", "TfidfSvdTextBackbone"])
            self.assertEqual(ctrl.state.ensemble_mode, "softmax")

            sample_ids = [s.id for s in ctrl.state.samples]
            gen = torch.Generator().manual_seed(123)
            emb1 = torch.randn(len(sample_ids), 32, generator=gen)
            emb2 = torch.randn(len(sample_ids), 48, generator=gen)
            for idx in range(len(sample_ids)):
                sign = 1.0 if idx % 2 == 0 else -1.0
                emb1[idx, :4] = sign * 3.0
                emb2[idx, :4] = sign * 3.0
            emb1 = F.normalize(emb1, p=2, dim=-1)
            emb2 = F.normalize(emb2, p=2, dim=-1)

            with patch.object(
                TextClassificationTask,
                "featurize_ensemble",
                return_value=([emb1, emb2], sample_ids),
            ) as spy_feat:
                feat_res = ctrl.re_featurize_ensemble(
                    extra_backbones="TfidfSvdTextBackbone",
                    ensemble_mode="softmax",
                    ensemble_temperature=0.10,
                )
            self.assertTrue(feat_res["ok"], feat_res["message"])
            self.assertEqual(spy_feat.call_count, 1)
            self.assertEqual(feat_res["n_backbones"], 2)
            self.assertEqual(feat_res["per_backbone_shapes"], [[10, 32], [10, 48]])
            self.assertIsNotNone(ctrl.state.per_backbone_embeddings)
            assert ctrl.state.per_backbone_embeddings is not None
            self.assertEqual(len(ctrl.state.per_backbone_embeddings), 2)

            # Step Bloom round in softmax ensemble mode.
            step_softmax = ctrl.step_bloom_round(
                tau_sim=0.45,
                tau_margin=0.0,
                rho=0.5,
                eps=0.5,
                min_cluster_size=2,
                ensemble_mode="softmax",
                ensemble_temperature=0.10,
            )
            self.assertTrue(step_softmax["ok"], step_softmax["message"])
            self.assertEqual(ctrl.state.current_round, 1)
            self.assertEqual(len(ctrl.state.per_backbone_banks), 2)

            # Undo restores both per-backbone PrototypeBanks.
            undo_res = ctrl.undo_round()
            self.assertTrue(undo_res["ok"], undo_res["message"])
            self.assertEqual(ctrl.state.current_round, 0)
            self.assertEqual(len(ctrl.state.per_backbone_banks), 2)

            # Step Bloom round in vote ensemble mode.
            step_vote = ctrl.step_bloom_round(
                tau_sim=0.45,
                tau_margin=0.0,
                rho=0.5,
                eps=0.5,
                min_cluster_size=2,
                ensemble_mode="vote",
                ensemble_temperature=0.10,
            )
            self.assertTrue(step_vote["ok"], step_vote["message"])
            self.assertEqual(ctrl.state.ensemble_mode, "vote")
            self.assertEqual(len(ctrl.state.per_backbone_banks), 2)

            # Full Auto Bloom in multi-backbone softmax mode.
            auto_res = ctrl.run_auto_bloom(
                tau_sim=0.45,
                tau_margin=0.0,
                rho=0.5,
                min_cluster_size=2,
                max_rounds=2,
                ensemble_mode="softmax",
                ensemble_temperature=0.10,
            )
            self.assertTrue(auto_res["ok"], auto_res["message"])
            self.assertEqual(auto_res["n_backbones"], 2)
            self.assertEqual(auto_res["ensemble_mode"], "softmax")
            self.assertGreaterEqual(auto_res["coverage"], 0.5)
            ctrl.close()


if __name__ == "__main__":
    unittest.main()
