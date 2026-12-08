"""End-to-end smoke tests for Sproutly CLI, Scripts, and Vision/NLP pipelines."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch

import Sproutly
from Scripts.eval import main as eval_main
from Scripts.infer import main as infer_main
from Scripts.train import main as train_main
from Sproutly.Core.schemas import BloomConfig, LabelAssignment, LabelMode, SampleRecord
from Sproutly.Models.vision_backbone import TinySyntheticViT
from Sproutly.Tasks.image_cls import ImageClassificationTask
from Sproutly.cli import (
    HAS_TYPER,
    _HF_DATASET_DEFAULTS,
    _create_task_plugin,
    _load_dataset_for_task,
    _load_label_mapping,
    _parse_configs,
    _resolve_default_backbone,
    app,
    load_assignments_from_file,
    load_inference_state,
    run_export_pipeline,
    run_hub_push_dataset_pipeline,
    run_hub_push_pipeline,
    run_infer_pipeline,
    run_train_pipeline,
    save_inference_state,
)


class TestEndToEndSmoke(unittest.TestCase):
    """Verify full Vision and NLP workflows offline on CPU."""

    def test_top_level_package_exports(self) -> None:
        self.assertEqual(Sproutly.__version__, "0.1.0")
        self.assertTrue(hasattr(Sproutly, "ImageClassificationTask"))
        self.assertTrue(hasattr(Sproutly, "TextClassificationTask"))
        self.assertTrue(hasattr(Sproutly, "BloomEngine"))

    def test_vision_train_eval_infer_smoke_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_dir = root / "train_out"
            eval_dir = root / "eval_out"
            infer_dir = root / "infer_out"
            assets_dir = root / "assets"

            train_res = train_main(
                [
                    "--smoke-test",
                    "--task",
                    "image_cls",
                    "--output-dir",
                    str(out_dir),
                    "--assets-dir",
                    str(assets_dir),
                    "--visualize",
                ]
            )
            self.assertEqual(train_res["task"], "image_cls")
            self.assertEqual(train_res["device"], "cpu")
            self.assertEqual(train_res["embeddings_shape"], (12, 64))
            self.assertEqual(train_res["embeddings_dtype"], "torch.float32")
            self.assertTrue(train_res["adapt_result"]["checkpoint_verified"])
            final_loss = train_res["adapt_result"]["train_result"]["final_loss"]
            self.assertTrue(math.isfinite(final_loss))

            self.assertTrue((out_dir / "session.db").exists())
            self.assertTrue((out_dir / "infer_state.pt").exists())
            self.assertTrue((out_dir / "infer_meta.json").exists())
            self.assertTrue(Path(train_res["exported_path"]).exists())
            self.assertTrue((assets_dir / "training_curves.png").exists())
            self.assertTrue((assets_dir / "embedding_projection.png").exists())
            self.assertTrue((assets_dir / "prediction_cases.png").exists())

            eval_res = eval_main(
                [
                    "--smoke-test",
                    "--output-dir",
                    str(eval_dir),
                    "--assets-dir",
                    str(assets_dir),
                    "--visualize",
                ]
            )
            self.assertTrue(Path(eval_res["metrics_file"]).exists())
            self.assertGreaterEqual(eval_res["metrics"]["coverage"], 0.0)

            # Test batch inference on newly created unlabeled PNG files using saved state
            img_folder = root / "new_images" / "unlabeled"
            img_folder.mkdir(parents=True, exist_ok=True)
            for i in range(4):
                color = (230, 230, 230) if i < 2 else (20, 20, 20)
                Image.new("RGB", (32, 32), color=color).save(img_folder / f"sample_{i}.png")

            infer_res = infer_main(
                [
                    "--state-path",
                    str(out_dir / "infer_state.pt"),
                    "--data",
                    str(root / "new_images"),
                    "--output-dir",
                    str(infer_dir),
                    "--assets-dir",
                    str(assets_dir),
                    "--visualize",
                ]
            )
            self.assertEqual(infer_res["num_samples"], 4)
            self.assertTrue(Path(infer_res["exported_path"]).exists())
            self.assertTrue((assets_dir / "infer_projection.png").exists())

    def test_nlp_train_eval_infer_smoke_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_dir = root / "nlp_train"
            eval_dir = root / "nlp_eval"
            infer_dir = root / "nlp_infer"
            assets_dir = root / "nlp_assets"

            cfg_json = root / "smoke_cfg.json"
            cfg_json.write_text(
                json.dumps({"bloom": {"max_rounds": 3, "min_cluster_size": 3}}),
                encoding="utf-8",
            )

            train_res = train_main(
                [
                    "--config",
                    str(cfg_json),
                    "--smoke-test",
                    "--task",
                    "text_cls",
                    "--output-dir",
                    str(out_dir),
                    "--assets-dir",
                    str(assets_dir),
                    "--export-format",
                    "jsonl",
                    "--visualize",
                ]
            )
            self.assertEqual(train_res["task"], "text_cls")
            self.assertEqual(train_res["embeddings_shape"], (12, 64))
            self.assertTrue(train_res["adapt_result"]["checkpoint_verified"])
            self.assertTrue(Path(train_res["exported_path"]).exists())

            # Build ground truth JSON matching smoke dataset and evaluate saved session.db
            gt = {f"txt_{i:03d}": ["class_a" if i < 6 else "class_b"] for i in range(12)}
            gt_path = root / "gt.json"
            gt_path.write_text(json.dumps(gt), encoding="utf-8")

            eval_res = eval_main(
                [
                    "--session-db",
                    str(out_dir / "session.db"),
                    "--ground-truth",
                    str(gt_path),
                    "--output-dir",
                    str(eval_dir),
                    "--assets-dir",
                    str(assets_dir),
                    "--visualize",
                ]
            )
            self.assertEqual(eval_res["num_evaluated"], 12)
            self.assertGreater(eval_res["metrics"]["accuracy"], 0.0)

            # Run batch inference on new CSV text rows using saved state
            csv_path = root / "new_texts.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "text"])
                writer.writerow(["q0", "alpha sprout vision token pattern"])
                writer.writerow(["q1", "omega forest label cluster signal"])

            infer_res = infer_main(
                [
                    "--state-path",
                    str(out_dir / "infer_state.pt"),
                    "--data",
                    str(csv_path),
                    "--output-dir",
                    str(infer_dir),
                    "--export-format",
                    "jsonl",
                ]
            )
            self.assertEqual(infer_res["num_samples"], 2)
            self.assertTrue(Path(infer_res["exported_path"]).exists())

    def test_nlp_multilabel_and_infer_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            res = train_main(
                [
                    "--smoke-test",
                    "--task",
                    "text_cls",
                    "--label-mode",
                    "multi_label",
                    "--output-dir",
                    str(root / "ml_out"),
                ]
            )
            self.assertIn("assignments", res["bloom_result"])

            infer_res = infer_main(
                [
                    "--smoke-test",
                    "--task",
                    "text_cls",
                    "--label-mode",
                    "multi_label",
                    "--output-dir",
                    str(root / "ml_infer"),
                ]
            )
            self.assertEqual(infer_res["label_mode"], "multi_label")
            self.assertEqual(infer_res["num_samples"], 12)

    def test_cli_commands_and_subprocess_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            init_ws = root / "ws"
            bloom_out = root / "cli_bloom"
            export_out = root / "cli_export"

            if HAS_TYPER:
                from typer.testing import CliRunner

                runner = CliRunner()
                r_init = runner.invoke(app, ["init", "--workspace", str(init_ws)])
                self.assertEqual(r_init.exit_code, 0)
                r_bloom = runner.invoke(
                    app,
                    ["bloom", "--smoke-test", "--task", "image_cls", "--output-dir", str(bloom_out)],
                )
                self.assertEqual(r_bloom.exit_code, 0)
                r_export = runner.invoke(
                    app,
                    [
                        "export",
                        "--session-db",
                        str(bloom_out / "session.db"),
                        "--output-dir",
                        str(export_out),
                        "--fmt",
                        "jsonl",
                    ],
                )
                self.assertEqual(r_export.exit_code, 0)
            else:
                app(["init", "--workspace", str(init_ws)])
                app(["bloom", "--smoke-test", "--task", "image_cls", "--output-dir", str(bloom_out)])
                app(
                    [
                        "export",
                        "--session-db",
                        str(bloom_out / "session.db"),
                        "--output-dir",
                        str(export_out),
                        "--fmt",
                        "jsonl",
                    ]
                )

            self.assertTrue((init_ws / "Assets").is_dir())
            self.assertTrue((bloom_out / "session.db").exists())
            self.assertTrue((export_out / "predictions.jsonl").exists())

            # Verify direct script execution from repo root
            repo_root = Path(__file__).resolve().parent.parent
            proc = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "Scripts" / "train.py"),
                    "--smoke-test",
                    "--task",
                    "text_cls",
                    "--output-dir",
                    str(root / "subproc_out"),
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("[train] task=text_cls", proc.stdout)

    def test_dataset_seed_sampling_and_peft_warning_and_config_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            img_dir = root / "img_data"
            for cls_name in ("cat", "dog"):
                cdir = img_dir / cls_name
                cdir.mkdir(parents=True, exist_ok=True)
                for idx in range(4):
                    color = (220, 30, 30) if cls_name == "cat" else (30, 30, 220)
                    Image.new("RGB", (32, 32), color=color).save(cdir / f"{cls_name}_{idx}.png")

            # Without --seeds or --seeds-per-class, 100% file labels must NOT become seed_labels.
            samples, seeds_none, gt_all = _load_dataset_for_task("image_cls", img_dir)
            self.assertEqual(len(samples), 8)
            self.assertEqual(len(gt_all), 8)
            self.assertEqual(seeds_none, {})

            # With seeds_per_class=1, only 1 seed per class is selected while ground_truth retains all 8.
            _, seeds_k1, gt_k1 = _load_dataset_for_task("image_cls", img_dir, seeds_per_class=1, seed=7)
            self.assertEqual(len(seeds_k1), 2)
            self.assertEqual(len(gt_k1), 8)

            # Separate Bloom and Adapt config parsing auto-fills missing sections cleanly.
            bloom_cfg, adapt_cfg = _parse_configs(
                {"bloom": {"max_rounds": 4}},
                adapt_config_dict={"training": {"epochs": 2}},
                seed=11,
            )
            self.assertEqual(bloom_cfg.max_rounds, 4)
            self.assertEqual(bloom_cfg.seed, 11)
            self.assertEqual(adapt_cfg.training.epochs, 2)
            self.assertEqual(adapt_cfg.training.seed, 11)

            # Requesting --adapt + LoRA when peft is missing emits a clear UserWarning.
            with patch("Sproutly.cli._has_package", return_value=False):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    run_train_pipeline(
                        task_name="image_cls",
                        adapt=True,
                        use_lora=True,
                        run_bloom=True,
                        output_dir=root / "warn_out",
                        db_name="custom_session.db",
                        smoke_test=True,
                    )
                self.assertTrue(
                    any("peft" in str(w.message).lower() for w in caught),
                    "Expected UserWarning when --adapt/--use-lora is enabled without peft.",
                )
            self.assertTrue((root / "warn_out" / "custom_session.db").exists())

            # Eval and export can resolve --db-name inside a directory path.
            gt_path = root / "gt.json"
            gt_path.write_text(
                json.dumps({f"img_{i:03d}": ["class_a" if i < 6 else "class_b"] for i in range(12)}),
                encoding="utf-8",
            )
            eval_res = eval_main(
                [
                    "--session-db",
                    str(root / "warn_out"),
                    "--db-name",
                    "custom_session.db",
                    "--ground-truth",
                    str(gt_path),
                    "--output-dir",
                    str(root / "warn_eval"),
                ]
            )
            self.assertIn("cost_curve_auc", eval_res["metrics"])
            exported = run_export_pipeline(
                session_db=root / "warn_out",
                db_name="custom_session.db",
                output_dir=root / "warn_export",
                fmt="csv",
            )
            self.assertTrue(exported.exists())

    def test_peft_lora_save_and_infer_pipeline_and_key_mismatch(self) -> None:
        class _MockPeftModel(torch.nn.Module):
            def __init__(self, base: torch.nn.Module, delta: float = 2.5) -> None:
                super().__init__()
                self.base_model = base
                self.peft_config = {"default": {"r": 4}}
                self.delta = delta

            def state_dict(self, *args: object, **kwargs: object) -> dict[str, torch.Tensor]:
                raw = self.base_model.state_dict()
                out = {f"base_model.model.{k}": v for k, v in raw.items()}
                out["base_model.model.proj.lora_A.weight"] = torch.ones((4, 4))
                return out

            def merge_and_unload(self) -> torch.nn.Module:
                with torch.no_grad():
                    for param in self.base_model.parameters():
                        param.add_(self.delta)
                return self.base_model

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.base_model(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            base = TinySyntheticViT(image_size=32)
            orig_first_param = next(base.parameters()).detach().clone()
            mock_peft = _MockPeftModel(base, delta=1.5)

            sample = SampleRecord(id="s0", uri_or_text=str(root / "s0.png"), modality="image", split="train")
            img_path = root / "s0.png"
            Image.new("RGB", (32, 32), color=(120, 40, 200)).save(img_path)
            infer_csv = root / "infer.csv"
            with infer_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "text"])
                writer.writerow(["q0", str(img_path)])

            # Compute reference embedding from a merged copy of mock_peft so inference must match merged LoRA weights.
            import copy as _copy

            merged_ref = _copy.deepcopy(mock_peft).merge_and_unload()
            ref_task = ImageClassificationTask(
                backbone=merged_ref,  # type: ignore[arg-type]
                backbone_name="TinySyntheticViT",
                image_size=(32, 32),
                device="cpu",
                amp_dtype="fp32",
            )
            emb, _ = ref_task.featurize([sample], use_cache=False)
            assigns = {
                "s0": LabelAssignment(
                    sample_id="s0",
                    labels=["cls_a"],
                    source="seed",
                    round_idx=0,
                    confidence=1.0,
                    status="seed",
                )
            }

            state_dir = root / "merged_state"
            state_file, meta_file = save_inference_state(
                state_dir,
                task_name="image_cls",
                backbone_name="TinySyntheticViT",
                label_mode=LabelMode.SINGLE_LABEL,
                embeddings=emb,
                sample_ids=["s0"],
                assignments=assigns,
                bloom_cfg=BloomConfig(tau_sim=0.95, tau_min=0.4, tau_max=0.98, tau_margin=0.0),
                backbone=mock_peft,
            )
            # Original mock PeftModel base weights must remain untouched.
            self.assertTrue(torch.allclose(next(base.parameters()), orig_first_param))
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.assertTrue(meta["adapter_merged"])

            # Verify run_infer_pipeline loads the merged weights and reaches cosine sim >= 0.95.
            res = run_infer_pipeline(
                state_path=state_file,
                data_path=infer_csv,
                output_dir=root / "infer_out",
                device="cpu",
            )
            self.assertEqual(res["num_samples"], 1)
            self.assertEqual(res["accepted_count"], 1)

            # Verify adapter_dir fallback via LoRAManager.save_adapter/load_adapter when merge_and_unload is absent.
            class _AdapterOnlyPeft(torch.nn.Module):
                def __init__(self, inner: torch.nn.Module) -> None:
                    super().__init__()
                    self.inner = inner
                    self.peft_config = {"default": {"r": 4}}

                def get_base_model(self) -> torch.nn.Module:
                    return self.inner

                def save_pretrained(self, save_dir: str) -> None:
                    Path(save_dir).mkdir(parents=True, exist_ok=True)
                    (Path(save_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")

            adapter_only = _AdapterOnlyPeft(TinySyntheticViT(image_size=32))
            adapter_state_dir = root / "adapter_state"
            _, adapter_meta_file = save_inference_state(
                adapter_state_dir,
                task_name="image_cls",
                backbone_name="TinySyntheticViT",
                label_mode=LabelMode.SINGLE_LABEL,
                embeddings=emb,
                sample_ids=["s0"],
                assignments=assigns,
                bloom_cfg=BloomConfig(tau_sim=0.6, tau_min=0.4, tau_margin=0.0),
                backbone=adapter_only,
            )
            adapter_meta = json.loads(adapter_meta_file.read_text(encoding="utf-8"))
            self.assertEqual(adapter_meta["adapter_dir"], "adapter")
            self.assertTrue((adapter_state_dir / "adapter" / "adapter_config.json").exists())

            with patch("Sproutly.cli.LoRAManager.load_adapter", side_effect=lambda m, d: m) as spy_load:
                run_infer_pipeline(
                    state_path=adapter_state_dir,
                    data_path=infer_csv,
                    output_dir=root / "infer_adapter_out",
                    device="cpu",
                )
                self.assertEqual(spy_load.call_count, 1)

            # Verify unmerged incompatible backbone state raises RuntimeError instead of silent zero-key load.
            bad_dir = root / "bad_state"
            bad_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "proto::cls_a": emb[0],
                    "backbone::base_model.model.patch_embed.weight": torch.ones((1,)),
                },
                bad_dir / "infer_state.pt",
            )
            (bad_dir / "infer_meta.json").write_text(
                json.dumps(
                    {
                        "task": "image_cls",
                        "backbone_name": "TinySyntheticViT",
                        "label_mode": "single_label",
                        "tau_sim": 0.5,
                        "tau_margin": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                run_infer_pipeline(
                    state_path=bad_dir,
                    data_path=infer_csv,
                    output_dir=root / "infer_bad_out",
                    device="cpu",
                )

    def test_load_assignments_clamp_and_cli_defaults_and_partial_gt(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            raw_pred_csv = root / "exported_preds.csv"
            with raw_pred_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sample_id", "labels", "source", "round_idx", "confidence", "status"])
                writer.writerow(["row_0", "pos", "seed", "0", "1.5", "seed"])
                writer.writerow(["row_1", "", "unassigned", "-1", "-0.25", "unknown"])

            loaded = load_assignments_from_file(raw_pred_csv)
            self.assertEqual(loaded["row_0"].confidence, 1.0)
            self.assertEqual(loaded["row_1"].round_idx, 0)
            self.assertEqual(loaded["row_1"].confidence, 0.0)
            self.assertEqual(loaded["row_1"].status, "unknown")

            # Partial tabular labels without --seeds must not become ground_truth.
            partial_csv = root / "partial.csv"
            with partial_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["text", "label"])
                writer.writerow(["alpha sample", "pos"])
                writer.writerow(["unlabeled sample", ""])
            _, partial_seeds, partial_gt = _load_dataset_for_task("text_cls", partial_csv)
            self.assertEqual(partial_seeds, {"row_0": ["pos"]})
            self.assertEqual(partial_gt, {})

            # _load_label_mapping uses row_{idx} aligned with import_tabular.
            lbl_map = _load_label_mapping(partial_csv)
            self.assertEqual(lbl_map, {"row_0": ["pos"]})

            # Real model task creation defaults to (224, 224) / max_length=256 and non-synthetic backbones.
            real_img_task = _create_task_plugin(
                "image_cls",
                label_mode="single_label",
                backbone_name="vit_small_patch14_dinov2.lvd142m",
                device="cpu",
                amp_dtype="fp32",
                batch_size=8,
            )
            self.assertEqual(real_img_task.image_size, (224, 224))
            real_txt_task = _create_task_plugin(
                "text_cls",
                label_mode="single_label",
                backbone_name="intfloat/multilingual-e5-small",
                device="cpu",
                amp_dtype="fp32",
                batch_size=8,
            )
            self.assertEqual(real_txt_task.max_length, 256)
            self.assertNotIn("TinySynthetic", _resolve_default_backbone("image_cls", smoke_test=False))
            self.assertNotIn("TinySynthetic", _resolve_default_backbone("text_cls", smoke_test=False))

            # run_train_pipeline forwards seed_labels into task.adapt().
            captured_seeds: list[object] = []
            from Sproutly.Tasks.image_cls import ImageClassificationTask

            orig_adapt = ImageClassificationTask.adapt

            def _spy_adapt(self_task: ImageClassificationTask, *args: object, **kwargs: object) -> dict[str, object]:
                captured_seeds.append(kwargs.get("seed_labels"))
                return orig_adapt(self_task, *args, **kwargs)  # type: ignore[arg-type]

            with patch.object(ImageClassificationTask, "adapt", _spy_adapt):
                run_train_pipeline(
                    task_name="image_cls",
                    adapt=True,
                    use_lora=False,
                    run_bloom=False,
                    output_dir=root / "adapt_seed_check",
                    smoke_test=True,
                )
            self.assertEqual(len(captured_seeds), 1)
            self.assertIsInstance(captured_seeds[0], dict)
            self.assertGreater(len(captured_seeds[0]), 0)  # type: ignore[arg-type]

    def test_train_and_infer_hyperparameter_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_out = root / "train_override"
            infer_out = root / "infer_override"

            captured_adapt_cfg: list[object] = []
            captured_train_bs: list[int] = []
            orig_adapt = ImageClassificationTask.adapt

            def _spy_adapt(self_task: ImageClassificationTask, *args: object, **kwargs: object) -> dict[str, object]:
                captured_adapt_cfg.append(kwargs.get("adapt_cfg"))
                captured_train_bs.append(int(self_task.batch_size))
                return orig_adapt(self_task, *args, **kwargs)  # type: ignore[arg-type]

            with patch.object(ImageClassificationTask, "adapt", _spy_adapt):
                train_res = train_main(
                    [
                        "--task",
                        "image_cls",
                        "--smoke-test",
                        "--output-dir",
                        str(train_out),
                        "--batch-size",
                        "4",
                        "--image-size",
                        "32",
                        "--adapt-epochs",
                        "1",
                        "--lora-rank",
                        "4",
                        "--lora-alpha",
                        "8",
                        "--lr",
                        "0.0002",
                    ]
                )

            self.assertEqual(train_res["task"], "image_cls")
            self.assertEqual(captured_train_bs, [4])
            adapt_cfg = captured_adapt_cfg[0]
            self.assertEqual(adapt_cfg.training.batch_size, 4)  # type: ignore[attr-defined]
            self.assertEqual(adapt_cfg.training.epochs, 1)  # type: ignore[attr-defined]
            self.assertEqual(adapt_cfg.lora.rank, 4)  # type: ignore[attr-defined]
            self.assertEqual(adapt_cfg.lora.alpha, 8)  # type: ignore[attr-defined]
            self.assertAlmostEqual(adapt_cfg.training.lr, 0.0002)  # type: ignore[attr-defined]

            infer_res = infer_main(
                [
                    "--task",
                    "image_cls",
                    "--smoke-test",
                    "--output-dir",
                    str(infer_out),
                    "--batch-size",
                    "4",
                    "--image-size",
                    "32",
                    "--amp-dtype",
                    "fp32",
                ]
            )
            self.assertEqual(infer_res["task"], "image_cls")
            self.assertGreater(infer_res["num_samples"], 0)

    def test_hf_uri_dataset_load_and_ground_truth_saved(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            img_paths: list[Path] = []
            for idx in range(4):
                p = root / f"img_{idx}.png"
                Image.new("RGB", (32, 32), color=(idx * 40, 20, 60)).save(p)
                img_paths.append(p)

            fake_samples = [
                SampleRecord(id=f"hf_{i}", uri_or_text=str(img_paths[i]), modality="image")
                for i in range(4)
            ]
            fake_labels = {
                "hf_0": ["cat"],
                "hf_1": ["cat"],
                "hf_2": ["dog"],
                "hf_3": ["dog"],
            }

            with patch("Sproutly.cli.import_hf_dataset", return_value=(fake_samples, fake_labels)) as mock_imp:
                res = train_main(
                    [
                        "--task",
                        "image_cls",
                        "--data",
                        "hf://uoft-cs/cifar10",
                        "--backbone",
                        "TinySyntheticViT",
                        "--seeds-per-class",
                        "1",
                        "--no-adapt",
                        "--sample-fraction",
                        "0.5",
                        "--batch-size",
                        "2",
                        "--output-dir",
                        str(root / "hf_out"),
                    ]
                )

            self.assertEqual(res["num_samples"], 4)
            mock_imp.assert_called_once()
            _, imp_kwargs = mock_imp.call_args
            self.assertEqual(mock_imp.call_args.args[0], "uoft-cs/cifar10")
            self.assertEqual(imp_kwargs["image_col"], "img")
            self.assertEqual(imp_kwargs["sample_fraction"], 0.5)
            gt_file = root / "hf_out" / "ground_truth.json"
            self.assertTrue(gt_file.exists())
            saved_gt = json.loads(gt_file.read_text(encoding="utf-8"))
            self.assertEqual(saved_gt, fake_labels)

    def test_run_hub_push_pipeline_forwards_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src_dir = Path(tmpdir) / "weights_out"
            src_dir.mkdir(parents=True, exist_ok=True)
            captured: dict[str, object] = {}

            class _FakeHub:
                def __init__(
                    self,
                    repo_id: str | None = None,
                    token: str | None = None,
                    cache_dir: object = None,
                    offline: bool = False,
                    secret_name: str = "HF_TOKEN",
                    repo_type: str = "model",
                ) -> None:
                    captured["init"] = {
                        "repo_id": repo_id,
                        "token": token,
                        "secret_name": secret_name,
                        "repo_type": repo_type,
                    }

                def upload_artifacts(self, source_dir: object, **kwargs: object) -> dict[str, object]:
                    captured["source_dir"] = Path(str(source_dir))
                    captured["upload_kwargs"] = kwargs
                    return {"pushed_remote": True, "repo_id": "user/repo", "path_in_repo": kwargs.get("path_in_repo")}

            with patch("Sproutly.cli.AdapterHub", _FakeHub):
                out = run_hub_push_pipeline(
                    source_dir=src_dir,
                    repo_id="user/repo",
                    path_in_repo="runs/demo",
                    secret_name="MY_SECRET",
                    private=True,
                    commit_message="Upload test",
                    include_checkpoints=False,
                )

            self.assertTrue(out["pushed_remote"])
            self.assertEqual(captured["init"], {
                "repo_id": "user/repo",
                "token": None,
                "secret_name": "MY_SECRET",
                "repo_type": "model",
            })
            self.assertEqual(captured["source_dir"], src_dir)
            self.assertEqual(captured["upload_kwargs"]["path_in_repo"], "runs/demo")  # type: ignore[index]
            self.assertTrue(captured["upload_kwargs"]["private"])  # type: ignore[index]
            self.assertEqual(captured["upload_kwargs"]["commit_message"], "Upload test")  # type: ignore[index]
            self.assertIn("checkpoints/*", captured["upload_kwargs"]["ignore_patterns"])  # type: ignore[index]

    def test_save_inference_state_always_persists_adapter_and_handles_unpicklable_tokenizer(self) -> None:
        class _UnpicklableTokenizer:
            def __deepcopy__(self, memo: object) -> object:
                raise TypeError("cannot pickle Rust fast tokenizer")

        class _PeftWithMergeAndSave(torch.nn.Module):
            def __init__(self, base: torch.nn.Module) -> None:
                super().__init__()
                self.base_model = base
                self.peft_config = {"default": {"r": 4}}

            def get_base_model(self) -> torch.nn.Module:
                return self.base_model

            def merge_and_unload(self) -> torch.nn.Module:
                return self.base_model

            def save_pretrained(self, save_dir: str) -> None:
                out = Path(save_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / "adapter_config.json").write_text('{"r": 4}', encoding="utf-8")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.base_model(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            base = TinySyntheticViT(image_size=32)
            tok_sentinel = _UnpicklableTokenizer()
            seg_sentinel = _UnpicklableTokenizer()
            base.tokenizer = tok_sentinel  # type: ignore[attr-defined]
            base.word_segmenter = seg_sentinel  # type: ignore[attr-defined]
            peft_mod = _PeftWithMergeAndSave(base)

            emb = torch.nn.functional.normalize(torch.randn(1, 64), dim=-1)
            assigns = {
                "s0": LabelAssignment(
                    sample_id="s0",
                    labels=["cls_a"],
                    source="seed",
                    round_idx=0,
                    confidence=1.0,
                    status="seed",
                )
            }
            state_dir = root / "merged_and_saved"
            _, meta_file = save_inference_state(
                state_dir,
                task_name="image_cls",
                backbone_name="TinySyntheticViT",
                label_mode=LabelMode.SINGLE_LABEL,
                embeddings=emb,
                sample_ids=["s0"],
                assignments=assigns,
                bloom_cfg=BloomConfig(),
                backbone=peft_mod,
            )
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.assertTrue(meta["adapter_merged"])
            self.assertEqual(meta["adapter_dir"], "adapter")
            self.assertTrue((state_dir / "adapter" / "adapter_config.json").is_file())
            self.assertIs(base.tokenizer, tok_sentinel)  # type: ignore[attr-defined]
            self.assertIs(base.word_segmenter, seg_sentinel)  # type: ignore[attr-defined]

    def test_pretrained_lora_reuse_and_fallback_and_filtered_dataset_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            img_dir = root / "raw_imgs"
            for cls_name in ("cat", "dog"):
                cdir = img_dir / cls_name
                cdir.mkdir(parents=True, exist_ok=True)
                for idx in range(3):
                    color = (220, 40, 40) if cls_name == "cat" else (40, 40, 220)
                    Image.new("RGB", (32, 32), color=color).save(cdir / f"{cls_name}_{idx}.png")

            # 1) Pretrained LoRA exists on HF Hub -> loads adapter, skips task.adapt(), exports filtered_dataset.
            class _FakePretrainedHub:
                def __init__(self, *args: object, **kwargs: object) -> None:
                    self.repo_type = kwargs.get("repo_type", "model")

                def has_remote_path(self, path_in_repo: str, *, required_files: tuple[str, ...] = ()) -> bool:
                    return path_in_repo == "runs/demo/adapter" and "adapter_config.json" in required_files

                def download_artifacts(
                    self,
                    path_in_repo: str,
                    target_dir: str | Path,
                    *,
                    required_files: tuple[str, ...] = (),
                    missing_ok: bool = False,
                ) -> Path:
                    out = Path(target_dir)
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "adapter_config.json").write_text('{"r": 4}', encoding="utf-8")
                    return out

            with (
                patch("Sproutly.cli._has_package", return_value=True),
                patch("Sproutly.cli.AdapterHub", _FakePretrainedHub),
                patch("Sproutly.cli.LoRAManager.load_adapter", side_effect=lambda m, d: m) as mock_load,
                patch.object(ImageClassificationTask, "adapt", side_effect=AssertionError("adapt must be skipped")),
            ):
                res = train_main(
                    [
                        "--task",
                        "image_cls",
                        "--data",
                        str(img_dir),
                        "--backbone",
                        "TinySyntheticViT",
                        "--seeds-per-class",
                        "1",
                        "--adapt",
                        "--use-pretrained-lora",
                        "--hf-repo-id",
                        "user/model-repo",
                        "--hf-path-in-repo",
                        "runs/demo",
                        "--amp-dtype",
                        "fp32",
                        "--filtered-min-confidence",
                        "0.1",
                        "--output-dir",
                        str(root / "reused_out"),
                    ]
                )
            self.assertEqual(mock_load.call_count, 1)
            self.assertTrue(res["adapt_result"]["reused_pretrained"])
            self.assertTrue(res["adapt_result"]["adapted"])
            filtered_info = res["filtered_dataset"]
            self.assertIsNotNone(filtered_info)
            self.assertTrue(Path(filtered_info["jsonl_path"]).is_file())
            self.assertGreater(filtered_info["filtered_count"], 0)

            # 2) Pretrained LoRA missing on HF Hub -> warns and falls back to task.adapt() without redundant featurize().
            class _MissingHub:
                def __init__(self, *args: object, **kwargs: object) -> None:
                    pass

                def has_remote_path(self, *args: object, **kwargs: object) -> bool:
                    return False

            featurize_calls = 0
            orig_featurize = ImageClassificationTask.featurize

            def _counting_featurize(
                self_task: ImageClassificationTask, *args: object, **kwargs: object
            ) -> tuple[torch.Tensor, list[str]]:
                nonlocal featurize_calls
                featurize_calls += 1
                return orig_featurize(self_task, *args, **kwargs)  # type: ignore[arg-type]

            with (
                patch("Sproutly.cli._has_package", return_value=True),
                patch("Sproutly.cli.AdapterHub", _MissingHub),
                patch("Sproutly.Models.lora_adapter.LoRAManager.apply_lora", side_effect=lambda m, **kw: m),
                patch.object(ImageClassificationTask, "featurize", _counting_featurize),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                fb_res = run_train_pipeline(
                    task_name="image_cls",
                    data_path=img_dir,
                    backbone_name="TinySyntheticViT",
                    seeds_per_class=1,
                    adapt=True,
                    use_lora=True,
                    use_pretrained_lora=True,
                    hf_repo_id="user/model-repo",
                    hf_path_in_repo="runs/missing",
                    amp_dtype="fp32",
                    output_dir=root / "fallback_out",
                )
            self.assertTrue(any("pretrained lora" in str(w.message).lower() for w in caught))
            self.assertFalse(fb_res["adapt_result"].get("reused_pretrained", False))
            # featurize is called inside adapt() (before/after), NOT a redundant extra time in cli.py.
            self.assertEqual(featurize_calls, 2)

            # 3) use_filtered_dataset=True loads from HF dataset repo without sample_fraction, and falls back when absent.
            filtered_samples = [
                SampleRecord(id="flt_0", uri_or_text="alpha positive text", modality="text"),
                SampleRecord(id="flt_1", uri_or_text="alpha second text", modality="text"),
                SampleRecord(id="flt_2", uri_or_text="omega negative text", modality="text"),
                SampleRecord(id="flt_3", uri_or_text="omega fourth text", modality="text"),
            ]
            filtered_labels = {
                "flt_0": ["pos"],
                "flt_1": ["pos"],
                "flt_2": ["neg"],
                "flt_3": ["neg"],
            }

            class _FilteredDatasetHub:
                def __init__(self, *args: object, **kwargs: object) -> None:
                    self.repo_type = kwargs.get("repo_type")

                def has_filtered_dataset(self, subset: str = "default", split: str = "train") -> bool:
                    return self.repo_type == "dataset" and subset == "text_cls" and split == "train"

            with (
                patch("Sproutly.cli.AdapterHub", _FilteredDatasetHub),
                patch("Sproutly.cli.import_hf_dataset", return_value=(filtered_samples, filtered_labels)) as mock_imp,
                patch("Sproutly.cli.get_hf_token", return_value="hf_test_secret"),
            ):
                ds_res = train_main(
                    [
                        "--task",
                        "text_cls",
                        "--backbone",
                        "TinySyntheticTextEncoder",
                        "--seeds-per-class",
                        "1",
                        "--no-adapt",
                        "--use-filtered-dataset",
                        "--hf-dataset-repo-id",
                        "user/ds-repo",
                        "--hf-dataset-subset",
                        "text_cls",
                        "--hf-dataset-split",
                        "train",
                        "--sample-fraction",
                        "0.25",
                        "--output-dir",
                        str(root / "filtered_ds_out"),
                    ]
                )
            self.assertEqual(ds_res["num_samples"], 4)
            self.assertIsNone(mock_imp.call_args.kwargs["sample_fraction"])
            self.assertEqual(mock_imp.call_args.kwargs["token"], "hf_test_secret")
            self.assertEqual(mock_imp.call_args.kwargs["subset"], "text_cls")

            # Fallback to --data when filtered dataset is missing on HF Hub.
            local_csv = root / "fallback_texts.csv"
            with local_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "text", "label"])
                writer.writerow(["t0", "alpha one", "pos"])
                writer.writerow(["t1", "alpha two", "pos"])
                writer.writerow(["t2", "omega one", "neg"])
                writer.writerow(["t3", "omega two", "neg"])

            class _MissingDatasetHub:
                def __init__(self, *args: object, **kwargs: object) -> None:
                    pass

                def has_filtered_dataset(self, subset: str = "default", split: str = "train") -> bool:
                    return False

            with (
                patch("Sproutly.cli.AdapterHub", _MissingDatasetHub),
                warnings.catch_warnings(record=True) as ds_warn,
            ):
                warnings.simplefilter("always")
                fb_ds_res = run_train_pipeline(
                    task_name="text_cls",
                    data_path=local_csv,
                    backbone_name="TinySyntheticTextEncoder",
                    seeds_per_class=1,
                    adapt=False,
                    use_filtered_dataset=True,
                    hf_dataset_repo_id="user/ds-repo",
                    output_dir=root / "filtered_fb_out",
                )
            self.assertTrue(any("filtered dataset" in str(w.message).lower() for w in ds_warn))
            self.assertEqual(fb_ds_res["num_samples"], 4)

    def test_hub_push_dataset_pipeline_and_eval_export_restore_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_out = root / "train_text"
            eval_out = root / "eval_text"
            export_out = root / "export_text"
            assets_dir = root / "assets"

            local_csv = root / "texts.csv"
            with local_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "text", "label"])
                writer.writerow(["doc_0", "sproutly real alpha content", "pos"])
                writer.writerow(["doc_1", "sproutly real alpha signal", "pos"])
                writer.writerow(["doc_2", "sproutly real omega content", "neg"])
                writer.writerow(["doc_3", "sproutly real omega signal", "neg"])

            run_train_pipeline(
                task_name="text_cls",
                data_path=local_csv,
                backbone_name="TinySyntheticTextEncoder",
                seeds_per_class=1,
                adapt=False,
                output_dir=train_out,
                assets_dir=assets_dir,
            )

            # run_export_pipeline without --data restores real uri_or_text from train_out/predictions.csv.
            exported_csv = run_export_pipeline(
                session_db=train_out / "session.db",
                output_dir=export_out,
                task_name="text_cls",
                fmt="csv",
            )
            exported_text = exported_csv.read_text(encoding="utf-8")
            self.assertIn("sproutly real alpha content", exported_text)

            # run_eval_pipeline passes real content (not just sample_id) to plot_prediction_cases.
            captured_records: list[list[dict[str, object]]] = []
            with patch(
                "Sproutly.cli.plot_prediction_cases",
                side_effect=lambda recs, path: (captured_records.append(list(recs)), Path(path))[1],
            ):
                eval_main(
                    [
                        "--session-db",
                        str(train_out / "session.db"),
                        "--ground-truth",
                        str(train_out / "ground_truth.json"),
                        "--output-dir",
                        str(eval_out),
                        "--assets-dir",
                        str(assets_dir),
                        "--visualize",
                    ]
                )
            self.assertEqual(len(captured_records), 1)
            contents = {r["sample_id"]: r["content"] for r in captured_records[0]}
            self.assertEqual(contents["doc_0"], "sproutly real alpha content")

            # run_hub_push_dataset_pipeline forwards args to AdapterHub(repo_type="dataset").push_filtered_dataset.
            captured_push: dict[str, object] = {}

            class _FakeDatasetHub:
                def __init__(self, **kwargs: object) -> None:
                    captured_push["init"] = kwargs

                def push_filtered_dataset(self, source_dir: object, **kwargs: object) -> dict[str, object]:
                    captured_push["source_dir"] = Path(str(source_dir))
                    captured_push["push_kwargs"] = kwargs
                    return {
                        "pushed_remote": True,
                        "repo_id": "user/ds-repo",
                        "subset": kwargs.get("subset"),
                        "split": kwargs.get("split"),
                        "num_rows": 4,
                    }

            with patch("Sproutly.cli.AdapterHub", _FakeDatasetHub):
                push_res = run_hub_push_dataset_pipeline(
                    source_dir=train_out / "filtered_dataset",
                    repo_id="user/ds-repo",
                    subset="text_cls",
                    split="train",
                    secret_name="MY_HF_SECRET",
                    private=True,
                    commit_message="Push filtered text",
                )
            self.assertTrue(push_res["pushed_remote"])
            self.assertEqual(captured_push["init"]["repo_type"], "dataset")  # type: ignore[index]
            self.assertEqual(captured_push["init"]["secret_name"], "MY_HF_SECRET")  # type: ignore[index]
            self.assertEqual(captured_push["source_dir"], train_out / "filtered_dataset")
            self.assertEqual(captured_push["push_kwargs"]["subset"], "text_cls")  # type: ignore[index]
            self.assertTrue(captured_push["push_kwargs"]["private"])  # type: ignore[index]

            # Verify CLI command `hub-push-dataset` routes to run_hub_push_dataset_pipeline.
            with patch("Sproutly.cli.AdapterHub", _FakeDatasetHub):
                cli_args = [
                    "hub-push-dataset",
                    "--source-dir",
                    str(train_out / "filtered_dataset"),
                    "--repo-id",
                    "user/ds-repo",
                    "--subset",
                    "text_cls",
                    "--split",
                    "train",
                ]
                if HAS_TYPER:
                    from typer.testing import CliRunner

                    r_ds_push = CliRunner().invoke(app, cli_args)
                    self.assertEqual(r_ds_push.exit_code, 0, msg=r_ds_push.output)
                else:
                    app(cli_args)

    def test_inference_state_center_and_calibrated_tau_round_trip_and_hf_defaults(self) -> None:
        for key in ("eurosat", "mteb/banking77", "banking77", "dtd"):
            self.assertIn(key, _HF_DATASET_DEFAULTS)
        self.assertEqual(_HF_DATASET_DEFAULTS["eurosat"]["repo_id"], "blanchon/EuroSAT_RGB")
        self.assertEqual(_HF_DATASET_DEFAULTS["eurosat"]["split"], "test")
        self.assertEqual(_HF_DATASET_DEFAULTS["mteb/banking77"]["label_col"], "label_text")
        self.assertEqual(_HF_DATASET_DEFAULTS["banking77"]["label_col"], "label_text")
        self.assertEqual(_HF_DATASET_DEFAULTS["dtd"]["repo_id"], "tanganke/dtd")

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # Construct anisotropic embeddings with a large shared offset so raw cosine fails without centering.
            offset = torch.tensor([10.0, 10.0, 0.0, 0.0], dtype=torch.float32)
            raw_train = torch.stack(
                [
                    offset + torch.tensor([0.0, 0.0, 1.0, 0.0]),
                    offset + torch.tensor([0.0, 0.0, 0.9, 0.2]),
                    offset + torch.tensor([0.0, 0.0, -1.0, 0.0]),
                    offset + torch.tensor([0.0, 0.0, -0.9, -0.2]),
                ],
                dim=0,
            )
            train_ids = ["s0", "s1", "s2", "s3"]
            assigns = {
                "s0": LabelAssignment("s0", ["pos"], "seed", 0, 1.0, "seed"),
                "s1": LabelAssignment("s1", ["pos"], "auto", 1, 0.95, "auto"),
                "s2": LabelAssignment("s2", ["neg"], "seed", 0, 1.0, "seed"),
                "s3": LabelAssignment("s3", ["neg"], "auto", 1, 0.95, "auto"),
            }
            cfg = BloomConfig(
                tau_sim=0.50,
                tau_min=0.20,
                tau_max=0.95,
                tau_margin=0.05,
                center_embeddings=True,
                scoring_mode="centroid_max",
                centroid_weight=0.5,
            )
            state_dir = root / "centered_state"
            state_file, meta_file = save_inference_state(
                state_dir,
                task_name="text_cls",
                backbone_name="TinySyntheticTextEncoder",
                label_mode=LabelMode.SINGLE_LABEL,
                embeddings=raw_train,
                sample_ids=train_ids,
                assignments=assigns,
                bloom_cfg=cfg,
                calibrated_tau_sim=0.42,
                calibrated_tau_margin=0.11,
            )

            raw_pt = torch.load(state_file, map_location="cpu", weights_only=True)
            self.assertIn("meta::embedding_center", raw_pt)
            self.assertEqual(tuple(raw_pt["meta::embedding_center"].shape), (1, 4))
            self.assertEqual(raw_pt["meta::embedding_center"].dtype, torch.float32)

            prototypes, _, loaded_meta = load_inference_state(state_dir)
            self.assertNotIn("meta::embedding_center", prototypes)
            self.assertEqual(set(prototypes.keys()), {"neg", "pos"})
            self.assertIn("_embedding_center", loaded_meta)
            self.assertEqual(tuple(loaded_meta["_embedding_center"].shape), (1, 4))
            self.assertAlmostEqual(float(loaded_meta["tau_sim"]), 0.42, places=6)
            self.assertAlmostEqual(float(loaded_meta["tau_margin"]), 0.11, places=6)
            self.assertTrue(loaded_meta["center_embeddings"])
            self.assertEqual(loaded_meta["scoring_mode"], "centroid_max")
            self.assertAlmostEqual(float(loaded_meta["centroid_weight"]), 0.5, places=6)

            meta_json = json.loads(meta_file.read_text(encoding="utf-8"))
            self.assertAlmostEqual(float(meta_json["tau_sim"]), 0.42, places=6)
            self.assertAlmostEqual(float(meta_json["tau_margin"]), 0.11, places=6)
            self.assertTrue(meta_json["center_embeddings"])

            infer_csv = root / "infer_inputs.csv"
            with infer_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "text"])
                writer.writerow(["q0", "pos sample"])
                writer.writerow(["q1", "neg sample"])

            query_embs = torch.stack(
                [
                    offset + torch.tensor([0.0, 0.0, 1.0, 0.05]),
                    offset + torch.tensor([0.0, 0.0, -1.0, -0.05]),
                ],
                dim=0,
            )

            class _FakeCenterTask:
                def __init__(self) -> None:
                    self.backbone = None
                    self.backbone_name = "TinySyntheticTextEncoder"
                    self.image_size = (224, 224)
                    self.max_length = 256

                def featurize(self, samples: list[SampleRecord], use_cache: bool = False) -> tuple[torch.Tensor, list[str]]:
                    return query_embs, [s.id for s in samples]

            infer_out = root / "infer_centered_out"
            with patch("Sproutly.cli._create_task_plugin", return_value=_FakeCenterTask()):
                infer_res = run_infer_pipeline(
                    state_path=state_dir,
                    data_path=infer_csv,
                    output_dir=infer_out,
                    device="cpu",
                )
            self.assertEqual(infer_res["accepted_count"], 2)
            preds = load_assignments_from_file(infer_res["exported_path"])
            self.assertEqual(preds["q0"].labels, ["pos"])
            self.assertEqual(preds["q1"].labels, ["neg"])


if __name__ == "__main__":
    unittest.main()
