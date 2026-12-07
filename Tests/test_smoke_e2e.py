"""End-to-end smoke tests for Sproutly CLI, Scripts, and Vision/NLP pipelines."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import Sproutly
from Scripts.eval import main as eval_main
from Scripts.infer import main as infer_main
from Scripts.train import main as train_main
from Sproutly.cli import HAS_TYPER, app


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


if __name__ == "__main__":
    unittest.main()
