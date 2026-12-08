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
    _create_task_plugin,
    _load_dataset_for_task,
    _load_label_mapping,
    _parse_configs,
    _resolve_default_backbone,
    app,
    load_assignments_from_file,
    run_export_pipeline,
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


if __name__ == "__main__":
    unittest.main()
