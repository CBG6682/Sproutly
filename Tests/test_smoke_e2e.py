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
from Sproutly.Engine.bloom_loop import SecondaryLinearProbe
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
            self.assertTrue((out_dir / "bloom_history.json").exists())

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
            self.assertTrue((out_dir / "bloom_history.json").exists())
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

    def test_dataset_seed_sampling_and_config_parsing(self) -> None:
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

            # BloomConfig parsing auto-fills missing sections and applies overrides cleanly.
            bloom_cfg = _parse_configs(
                {"bloom": {"max_rounds": 4}},
                seed=11,
                ensemble_mode="vote",
                ensemble_temperature=0.25,
            )
            self.assertEqual(bloom_cfg.max_rounds, 4)
            self.assertEqual(bloom_cfg.seed, 11)
            self.assertEqual(bloom_cfg.ensemble_mode, "vote")
            self.assertAlmostEqual(bloom_cfg.ensemble_temperature, 0.25)

            run_train_pipeline(
                task_name="image_cls",
                run_bloom=True,
                output_dir=root / "warn_out",
                db_name="custom_session.db",
                smoke_test=True,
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

    def test_multi_backbone_ensemble_train_eval_infer_export_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for mode in ("softmax", "vote", "concat"):
                out_dir = root / f"vis_{mode}"
                infer_dir = root / f"vis_infer_{mode}"
                export_dir = root / f"vis_export_{mode}"
                train_res = train_main(
                    [
                        "--smoke-test",
                        "--task",
                        "image_cls",
                        "--backbones",
                        "TinySyntheticViT,TinySyntheticViT",
                        "--ensemble-mode",
                        mode,
                        "--ensemble-temperature",
                        "0.12",
                        "--output-dir",
                        str(out_dir),
                    ]
                )
                self.assertEqual(train_res["n_backbones"], 2)
                self.assertEqual(train_res["ensemble_mode"], mode)
                self.assertEqual(train_res["embeddings_shape"], (12, 144))

                meta = json.loads((out_dir / "infer_meta.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["n_backbones"], 2)
                self.assertEqual(meta["ensemble_mode"], mode)
                self.assertEqual(meta["per_backbone_dims"], [64, 80])

                img_folder = root / f"new_imgs_{mode}" / "unlabeled"
                img_folder.mkdir(parents=True, exist_ok=True)
                for i in range(4):
                    color = (230, 230, 230) if i < 2 else (20, 20, 20)
                    Image.new("RGB", (32, 32), color=color).save(img_folder / f"s_{i}.png")

                infer_res = infer_main(
                    [
                        "--state-path",
                        str(out_dir / "infer_state.pt"),
                        "--data",
                        str(root / f"new_imgs_{mode}"),
                        "--output-dir",
                        str(infer_dir),
                    ]
                )
                self.assertEqual(infer_res["num_samples"], 4)
                self.assertTrue(Path(infer_res["exported_path"]).exists())

                exported = run_export_pipeline(
                    session_db=out_dir / "session.db",
                    output_dir=export_dir,
                    task_name="image_cls",
                    fmt="jsonl",
                )
                self.assertTrue(exported.exists())

            # Text multi-backbone ensemble E2E with vote mode.
            txt_out = root / "txt_vote"
            txt_res = train_main(
                [
                    "--smoke-test",
                    "--task",
                    "text_cls",
                    "--backbones",
                    "TinySyntheticTextEncoder,TinySyntheticTextEncoder",
                    "--ensemble-mode",
                    "vote",
                    "--output-dir",
                    str(txt_out),
                ]
            )
            self.assertEqual(txt_res["n_backbones"], 2)
            self.assertEqual(txt_res["ensemble_mode"], "vote")
            self.assertEqual(txt_res["embeddings_shape"], (12, 144))

            # Incompatible backbone state raises RuntimeError during single-backbone infer.
            bad_dir = root / "bad_state"
            bad_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"proto::cat": torch.ones((1, 64)), "backbone::unexpected.only": torch.ones((2, 2))},
                bad_dir / "infer_state.pt",
            )
            (bad_dir / "infer_meta.json").write_text(
                json.dumps(
                    {
                        "task": "image_cls",
                        "backbone_name": "TinySyntheticViT",
                        "backbone_names": ["TinySyntheticViT"],
                        "n_backbones": 1,
                        "label_mode": "single_label",
                        "classes": ["cat"],
                        "tau_sim": 0.5,
                        "tau_margin": 0.05,
                    }
                ),
                encoding="utf-8",
            )
            bad_csv = root / "bad_infer.csv"
            img_path = root / "bad_s0.png"
            Image.new("RGB", (32, 32), color=(10, 20, 30)).save(img_path)
            with bad_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "text"])
                writer.writerow(["s0", str(img_path)])
            with self.assertRaises(RuntimeError):
                run_infer_pipeline(
                    state_path=bad_dir / "infer_state.pt",
                    data_path=bad_csv,
                    output_dir=root / "bad_out",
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

    def test_train_and_infer_hyperparameter_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_out = root / "train_override"
            infer_out = root / "infer_override"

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
                    "--max-rounds",
                    "3",
                    "--ensemble-mode",
                    "vote",
                    "--ensemble-temperature",
                    "0.20",
                ]
            )

            self.assertEqual(train_res["task"], "image_cls")
            self.assertEqual(train_res["ensemble_mode"], "vote")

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

            with patch("Sproutly.cli.HFHubManager", _FakeHub):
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

    def test_filtered_dataset_load_and_fallback_with_hf_hub_manager(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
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
                patch("Sproutly.cli.HFHubManager", _FilteredDatasetHub),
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
                patch("Sproutly.cli.HFHubManager", _MissingDatasetHub),
                warnings.catch_warnings(record=True) as ds_warn,
            ):
                warnings.simplefilter("always")
                fb_ds_res = run_train_pipeline(
                    task_name="text_cls",
                    data_path=local_csv,
                    backbone_name="TinySyntheticTextEncoder",
                    seeds_per_class=1,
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

            # run_hub_push_dataset_pipeline forwards args to HFHubManager(repo_type="dataset").push_filtered_dataset.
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

            with patch("Sproutly.cli.HFHubManager", _FakeDatasetHub):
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
            with patch("Sproutly.cli.HFHubManager", _FakeDatasetHub):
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
            self.assertAlmostEqual(float(infer_res["coverage"]), 1.0, places=6)
            preds = load_assignments_from_file(infer_res["exported_path"])
            self.assertEqual(preds["q0"].labels, ["pos"])
            self.assertEqual(preds["q1"].labels, ["neg"])

    def test_inference_state_probe_weights_and_infer_coverage_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # Prototype vectors along dim 0; query has moderate prototype cosine (~0.57 < tau_sim=0.68)
            # while the linear probe separates along dim 1 to lift blended score above tau_sim.
            train_embs = torch.tensor(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.8, 0.6, 0.0, 0.0],
                    [-1.0, 0.0, 0.0, 0.0],
                    [-0.8, -0.6, 0.0, 0.0],
                ],
                dtype=torch.float32,
            )
            train_ids = ["s0", "s1", "s2", "s3"]
            assigns = {
                "s0": LabelAssignment("s0", ["alpha"], "seed", 0, 1.0, "seed"),
                "s1": LabelAssignment("s1", ["alpha"], "auto", 1, 0.95, "auto"),
                "s2": LabelAssignment("s2", ["beta"], "seed", 0, 1.0, "seed"),
                "s3": LabelAssignment("s3", ["beta"], "auto", 1, 0.95, "auto"),
            }
            probe_w = torch.tensor([[0.0, 6.0, 0.0, 0.0], [0.0, -6.0, 0.0, 0.0]], dtype=torch.float32)
            probe_b = torch.tensor([0.0, 0.0], dtype=torch.float32)
            probe = SecondaryLinearProbe.from_linear_params(
                probe_w,
                probe_b,
                classes=["alpha", "beta"],
                label_mode=LabelMode.SINGLE_LABEL,
            )
            cfg = BloomConfig(
                tau_sim=0.68,
                tau_min=0.40,
                tau_max=0.95,
                tau_margin=0.05,
                probe_weight=0.55,
                probe_mode="calibrated_blend",
                ensemble_calibrate_confidence=True,
            )
            state_dir = root / "probe_state"
            state_file, meta_file = save_inference_state(
                state_dir,
                task_name="text_cls",
                backbone_name="TinySyntheticTextEncoder",
                label_mode=LabelMode.SINGLE_LABEL,
                embeddings=train_embs,
                sample_ids=train_ids,
                assignments=assigns,
                bloom_cfg=cfg,
                calibrated_tau_sim=0.68,
                calibrated_tau_margin=0.05,
                per_backbone_probes=[probe],
                per_backbone_probe_weights=[0.55],
                learned_ensemble_weights=[1.0],
            )

            raw_pt = torch.load(state_file, map_location="cpu", weights_only=True)
            self.assertIn("probe_weight_b0", raw_pt)
            self.assertIn("probe_bias_b0", raw_pt)
            self.assertEqual(tuple(raw_pt["probe_weight_b0"].shape), (2, 4))
            self.assertEqual(tuple(raw_pt["probe_bias_b0"].shape), (2,))
            self.assertEqual(raw_pt["probe_weight_b0"].dtype, torch.float32)

            _, _, loaded_meta = load_inference_state(state_dir)
            self.assertEqual(loaded_meta["probe_mode"], "calibrated_blend")
            self.assertEqual(loaded_meta["per_backbone_probe_weights"], [0.55])
            self.assertEqual(loaded_meta["ensemble_weights"], [1.0])
            self.assertTrue(loaded_meta["ensemble_calibrate_confidence"])
            self.assertIsNotNone(loaded_meta["_per_backbone_probe_params"][0])

            meta_json = json.loads(meta_file.read_text(encoding="utf-8"))
            self.assertEqual(meta_json["probe_mode"], "calibrated_blend")

            infer_csv = root / "probe_infer.csv"
            with infer_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "text"])
                writer.writerow(["q0", "alpha sample"])
                writer.writerow(["q1", "beta sample"])

            # Normalized query vectors have cosine ~0.45 with prototypes (< 0.68) but strong dim-1 probe signal.
            query_embs = torch.tensor(
                [
                    [0.45, 0.89, 0.0, 0.0],
                    [-0.45, -0.89, 0.0, 0.0],
                ],
                dtype=torch.float32,
            )

            class _FakeProbeTask:
                def __init__(self) -> None:
                    self.backbone = None
                    self.backbone_name = "TinySyntheticTextEncoder"
                    self.image_size = (224, 224)
                    self.max_length = 256

                def featurize(
                    self, samples: list[SampleRecord], use_cache: bool = False
                ) -> tuple[torch.Tensor, list[str]]:
                    return query_embs, [s.id for s in samples]

            infer_out = root / "infer_probe_out"
            with patch("Sproutly.cli._create_task_plugin", return_value=_FakeProbeTask()):
                infer_res = run_infer_pipeline(
                    state_path=state_dir,
                    data_path=infer_csv,
                    output_dir=infer_out,
                    device="cpu",
                )
            self.assertEqual(infer_res["accepted_count"], 2)
            self.assertAlmostEqual(float(infer_res["coverage"]), 1.0, places=6)
            preds = load_assignments_from_file(infer_res["exported_path"])
            self.assertEqual(preds["q0"].labels, ["alpha"])
            self.assertEqual(preds["q1"].labels, ["beta"])

            # Verify CLI infer script smoke test reports coverage.
            smoke_res = infer_main(["--smoke-test", "--output-dir", str(root / "cli_infer_smoke")])
            self.assertIn("coverage", smoke_res)
            self.assertGreaterEqual(float(smoke_res["coverage"]), 0.0)
            self.assertLessEqual(float(smoke_res["coverage"]), 1.0)


if __name__ == "__main__":
    unittest.main()
