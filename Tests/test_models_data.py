from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from Sproutly.Core import LabelAssignment, LabelMode, REGISTRY, SampleRecord
from Sproutly.Data import (
    ImageClassificationDataset,
    MLMCollator,
    SimMIMCollator,
    TextClassificationDataset,
    TextCollator,
    VisionCollator,
    export_predictions,
    import_hf_dataset,
    import_image_folder,
    import_tabular,
)
from Sproutly.Models import (
    LoRAManager,
    TextAdaptWrapper,
    TinySyntheticTextEncoder,
    TinySyntheticViT,
    VisionAdaptWrapper,
)

HAS_PEFT = importlib.util.find_spec("peft") is not None


def _assert_finite_trainable_grads(test_case: unittest.TestCase, module: torch.nn.Module) -> None:
    """Assert that every trainable parameter has a finite, non-None gradient."""
    trainable_count = 0
    for name, param in module.named_parameters():
        if param.requires_grad:
            trainable_count += 1
            test_case.assertIsNotNone(param.grad, f"Missing gradient for {name}")
            test_case.assertTrue(
                torch.isfinite(param.grad).all().item(),
                f"Non-finite gradient for {name}",
            )
    test_case.assertGreater(trainable_count, 0, "Expected at least one trainable parameter.")


class TestModelsAndAdaptWrappers(unittest.TestCase):
    """Tests for Sproutly/Models (T4) shapes, edge cases, and gradient flow."""

    def test_tiny_synthetic_vit_shapes_and_batch_one(self) -> None:
        vit = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64, depth=2, num_heads=4)
        for batch_size in (1, 3):
            x = torch.randn(batch_size, 3, 32, 32)
            emb = vit(x)
            cls_tok, patch_toks = vit.forward_features(x)
            self.assertEqual(emb.shape, (batch_size, 64))
            self.assertEqual(cls_tok.shape, (batch_size, 64))
            self.assertEqual(patch_toks.shape, (batch_size, 16, 64))
            self.assertTrue(torch.isfinite(emb).all().item())

    def test_tiny_synthetic_text_encoder_edge_cases(self) -> None:
        enc = TinySyntheticTextEncoder(vocab_size=256, embed_dim=64, depth=2, num_heads=4)
        # B=1, T=1, all-zero attention mask
        ids = torch.zeros((1, 1), dtype=torch.long)
        mask = torch.zeros((1, 1), dtype=torch.long)
        emb = enc(ids, mask)
        toks = enc.forward_tokens(ids, mask)
        self.assertEqual(emb.shape, (1, 64))
        self.assertEqual(toks.shape, (1, 1, 64))
        self.assertTrue(torch.isfinite(emb).all().item())

    def test_vision_adapt_wrapper_simmim_and_mae_gradients(self) -> None:
        for objective in ("simmim", "mae"):
            with self.subTest(objective=objective):
                vit = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
                wrapper = VisionAdaptWrapper(vit, objective=objective)
                wrapper.zero_grad()
                pixels = torch.randn(2, 3, 32, 32)
                out = wrapper(pixels, progress=0.5)
                self.assertEqual(out["loss"].dtype, torch.float32)
                self.assertEqual(out["embeddings"].shape, (2, 64))
                self.assertTrue(torch.isfinite(out["loss"]).item())
                out["loss"].backward()
                _assert_finite_trainable_grads(self, wrapper)

    def test_text_adapt_wrapper_mlm_simcse_tsdae_gradients(self) -> None:
        # MLM
        enc_mlm = TinySyntheticTextEncoder(vocab_size=256, embed_dim=64)
        mlm_wrap = TextAdaptWrapper(enc_mlm, objective="mlm", vocab_size=256)
        ids = torch.randint(8, 256, (2, 10))
        mask = torch.ones((2, 10), dtype=torch.long)
        labels = torch.full_like(ids, -100)
        labels[:, :3] = ids[:, :3]
        out_mlm = mlm_wrap(ids, mask, labels=labels)
        self.assertEqual(out_mlm["loss"].dtype, torch.float32)
        self.assertEqual(out_mlm["embeddings"].shape, (2, 64))
        out_mlm["loss"].backward()
        _assert_finite_trainable_grads(self, mlm_wrap)

        # SimCSE (including B=1 edge case returning 0.0 without NaN)
        enc_sim = TinySyntheticTextEncoder(vocab_size=256, embed_dim=64)
        sim_wrap = TextAdaptWrapper(enc_sim, objective="simcse", vocab_size=256)
        out_b1 = sim_wrap(ids[:1], mask[:1])
        self.assertTrue(torch.isfinite(out_b1["loss"]).item())
        out_sim = sim_wrap(ids, mask)
        self.assertTrue(torch.isfinite(out_sim["loss"]).item())
        out_sim["loss"].backward()
        _assert_finite_trainable_grads(self, sim_wrap)

        # TSDAE
        enc_tsd = TinySyntheticTextEncoder(vocab_size=256, embed_dim=64)
        tsd_wrap = TextAdaptWrapper(enc_tsd, objective="tsdae", vocab_size=256)
        out_tsd = tsd_wrap(
            ids,
            mask,
            noisy_input_ids=ids.clone(),
            noisy_attention_mask=mask.clone(),
        )
        self.assertTrue(torch.isfinite(out_tsd["loss"]).item())
        out_tsd["loss"].backward()
        _assert_finite_trainable_grads(self, tsd_wrap)

    def test_lora_cnn_guard(self) -> None:
        class DummyCNN(torch.nn.Module):
            supports_lora = False

            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 8, kernel_size=3)

        with self.assertRaises(ValueError):
            LoRAManager.apply_lora(DummyCNN())

    @unittest.skipUnless(HAS_PEFT, "peft is not installed")
    def test_lora_manager_apply_save_load_and_grad(self) -> None:
        vit = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
        lora_vit = LoRAManager.apply_lora(vit, rank=4, alpha=8)
        wrapper = VisionAdaptWrapper(lora_vit, objective="simmim")
        out = wrapper(torch.randn(2, 3, 32, 32))
        out["loss"].backward()

        lora_grads = [
            p.grad
            for n, p in lora_vit.named_parameters()
            if p.requires_grad and "lora_" in n
        ]
        self.assertTrue(len(lora_grads) > 0)
        for grad in lora_grads:
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all().item())

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = LoRAManager.save_adapter(lora_vit, Path(tmpdir) / "adapter")
            reloaded = LoRAManager.load_adapter(
                TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64),
                save_dir,
            )
            reloaded.eval()
            probe = torch.randn(1, 3, 32, 32)
            lora_vit.eval()
            with torch.inference_mode():
                self.assertTrue(torch.allclose(lora_vit(probe), reloaded(probe), atol=1e-5))


class TestDataImportersDatasetsCollatorsExporters(unittest.TestCase):
    """Tests for Sproutly/Data (T5) importers, datasets, collators, and exporters."""

    def test_import_image_folder_and_grayscale_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "cats").mkdir()
            (root / "dogs").mkdir()
            (root / "unknown").mkdir()

            # 1-channel grayscale image edge case
            Image.new("L", (24, 24), color=128).save(root / "cats" / "c1.png")
            Image.new("RGBA", (16, 16), color=(10, 20, 30, 255)).save(root / "dogs" / "d1.png")
            Image.new("L", (12, 12), color=50).save(root / "unknown" / "u1.png")

            samples, labels = import_image_folder(root)
            self.assertEqual(len(samples), 3)
            self.assertEqual(labels["cats/c1.png"], ["cats"])
            self.assertEqual(labels["dogs/d1.png"], ["dogs"])
            self.assertNotIn("unknown/u1.png", labels)

            ds = ImageClassificationDataset(samples, labels, image_size=32)
            self.assertEqual(ds.class_names, ["cats", "dogs"])
            item_gray = ds[0]
            self.assertEqual(item_gray["pixel_values"].shape, (3, 32, 32))
            self.assertEqual(item_gray["pixel_values"].dtype, torch.float32)
            self.assertTrue(item_gray["is_labeled"])

            unknown_idx = next(i for i, s in enumerate(samples) if s.id == "unknown/u1.png")
            item_unknown = ds[unknown_idx]
            self.assertFalse(item_unknown["is_labeled"])
            self.assertEqual(item_unknown["targets"].item(), -1)

    def test_import_tabular_csv_jsonl_and_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "data.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "text", "label"])
                writer.writeheader()
                writer.writerow({"id": "s1", "text": "apple pie", "label": "food; sweet; food"})
                writer.writerow({"id": "s2", "text": "", "label": ""})
                writer.writerow({"id": "s3", "text": "mystery", "label": "unknown"})

            samples, labels = import_tabular(
                csv_path,
                text_col="text",
                label_col="label",
                id_col="id",
                label_mode=LabelMode.MULTI_LABEL,
            )
            self.assertEqual(len(samples), 3)
            self.assertEqual(labels["s1"], ["food", "sweet"])
            self.assertNotIn("s2", labels)
            self.assertNotIn("s3", labels)
            self.assertEqual(samples[1].uri_or_text, "")

            ds = TextClassificationDataset(samples, labels, label_mode=LabelMode.MULTI_LABEL)
            self.assertEqual(ds[0]["targets"].shape, (2,))
            self.assertTrue(torch.equal(ds[0]["targets"], torch.tensor([1.0, 1.0])))
            self.assertFalse(ds[1]["is_labeled"])
            self.assertTrue(torch.equal(ds[1]["targets"], torch.tensor([0.0, 0.0])))

            # JSONL check
            jsonl_path = tmp / "data.jsonl"
            with jsonl_path.open("w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "j1", "text": "hello", "label": ["a", "b"]}) + "\n")
                f.write(json.dumps({"id": "j2", "text": "world", "label": []}) + "\n")

            j_samples, j_labels = import_tabular(
                jsonl_path, label_col="label", id_col="id", label_mode="multi_label"
            )
            self.assertEqual(len(j_samples), 2)
            self.assertEqual(j_labels["j1"], ["a", "b"])
            self.assertNotIn("j2", j_labels)

    def test_import_hf_dataset_in_memory(self) -> None:
        class FakeLabelFeature:
            names = ["neg", "pos"]

        class FakeHFDataset(list):
            features = {"label": FakeLabelFeature()}

        fake = FakeHFDataset(
            [
                {"text": "great movie", "label": 1},
                {"text": "bad movie", "label": 0},
                {"text": "unlabeled item", "label": -1},
            ]
        )
        samples, labels = import_hf_dataset(fake, text_col="text", label_col="label")
        self.assertEqual(len(samples), 3)
        self.assertEqual(labels["hf_0"], ["pos"])
        self.assertEqual(labels["hf_1"], ["neg"])
        self.assertNotIn("hf_2", labels)

    def test_collators_and_adapt_pipeline_end_to_end(self) -> None:
        # Vision + SimMIM collator -> VisionAdaptWrapper
        v_samples = [
            SampleRecord(id=f"v{i}", uri_or_text=f"synthetic://v{i}", modality="image")
            for i in range(3)
        ]
        v_labels = {"v0": ["cat"], "v1": ["dog"]}
        v_ds = ImageClassificationDataset(
            v_samples, v_labels, image_size=32, allow_synthetic_fallback=True
        )

        # B=1 edge case
        v_loader_b1 = DataLoader(v_ds, batch_size=1, collate_fn=VisionCollator())
        b1 = next(iter(v_loader_b1))
        self.assertEqual(b1["pixel_values"].shape, (1, 3, 32, 32))

        sim_batch = SimMIMCollator(patch_size=8, mask_ratio=0.5, seed=7)(
            [v_ds[0], v_ds[1], v_ds[2]]
        )
        self.assertEqual(sim_batch["pixel_values"].shape, (3, 3, 32, 32))
        self.assertEqual(sim_batch["patch_mask"].shape, (3, 4, 4))
        self.assertEqual(sim_batch["patch_mask"].dtype, torch.bool)

        vit = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
        v_wrap = VisionAdaptWrapper(vit, objective="simmim")
        v_out = v_wrap(sim_batch["pixel_values"])
        v_out["loss"].backward()
        _assert_finite_trainable_grads(self, v_wrap)

        # Text + MLM collator -> TextAdaptWrapper (including empty text and B=1)
        t_samples = [
            SampleRecord(id="t0", uri_or_text="sproutly labels fast", modality="text"),
            SampleRecord(id="t1", uri_or_text="", modality="text"),
        ]
        t_ds = TextClassificationDataset(t_samples, {"t0": ["alpha"]})

        text_batch = TextCollator(max_length=32)([t_ds[0], t_ds[1]])
        self.assertEqual(text_batch["input_ids"].shape[0], 2)
        self.assertGreaterEqual(text_batch["input_ids"].shape[1], 1)
        self.assertTrue(torch.equal(text_batch["attention_mask"][1], torch.zeros_like(text_batch["attention_mask"][1])))

        mlm_collator = MLMCollator(max_length=32, vocab_size=256, mlm_probability=0.5, seed=11)
        mlm_batch = mlm_collator([t_ds[0], t_ds[1]])
        self.assertEqual(mlm_batch["labels"].dtype, torch.long)
        # Empty sample t1 must have all -100 labels
        self.assertTrue((mlm_batch["labels"][1] == -100).all().item())

        # B=1, N_p=1 SimMIM edge case
        sim_single_patch = SimMIMCollator(patch_size=16, mask_ratio=0.5, image_size=16)([v_ds[0]])
        self.assertEqual(sim_single_patch["patch_mask"].shape, (1, 1, 1))
        self.assertTrue(sim_single_patch["patch_mask"].all().item())

        # B=1, T=1 MLM edge case
        t_one = TextClassificationDataset([SampleRecord(id="t_one", uri_or_text="a", modality="text")])
        mlm_t1 = mlm_collator([t_one[0]])
        self.assertEqual(mlm_t1["input_ids"].shape, (1, 1))
        self.assertEqual(mlm_t1["labels"].shape, (1, 1))

        # B=1 empty text MLM edge case -> all -100 labels, finite forward
        mlm_empty_b1 = mlm_collator([t_ds[1]])
        self.assertEqual(mlm_empty_b1["input_ids"].shape, (1, 1))
        self.assertTrue((mlm_empty_b1["labels"] == -100).all().item())

        txt_enc = TinySyntheticTextEncoder(vocab_size=256, embed_dim=64)
        txt_wrap = TextAdaptWrapper(txt_enc, objective="mlm", vocab_size=256)
        t_out = txt_wrap(
            mlm_batch["input_ids"],
            mlm_batch["attention_mask"],
            labels=mlm_batch["labels"],
        )
        self.assertTrue(torch.isfinite(t_out["loss"]).item())
        if (mlm_batch["labels"] != -100).any().item():
            t_out["loss"].backward()
            _assert_finite_trainable_grads(self, txt_wrap)

    def test_export_predictions_csv_jsonl_folder_and_registry(self) -> None:
        self.assertTrue(REGISTRY.has("importer", "tabular"))
        self.assertTrue(REGISTRY.has("exporter", "csv"))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "sample.png"
            Image.new("RGB", (16, 16), color=(255, 0, 0)).save(img_path)

            samples = [
                SampleRecord(id="img_1", uri_or_text=str(img_path), modality="image", split="labeled"),
                SampleRecord(id="txt_1", uri_or_text="hello world", modality="text", split="unlabeled"),
                SampleRecord(id="txt_2", uri_or_text="unassigned", modality="text", split="unlabeled"),
            ]
            assignments = {
                "img_1": LabelAssignment(
                    sample_id="img_1",
                    labels=["cat", "pet"],
                    source="bloom_round_1",
                    round_idx=1,
                    confidence=0.92,
                    status="auto",
                ),
                "txt_1": LabelAssignment(
                    sample_id="txt_1",
                    labels=[],
                    source="bloom_round_1",
                    round_idx=1,
                    confidence=0.12,
                    status="unknown",
                ),
            }

            csv_out = export_predictions(samples, assignments, tmp / "out_csv", fmt="csv")
            self.assertTrue(csv_out.is_file())
            with csv_out.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["labels"], "cat;pet")
            self.assertEqual(rows[0]["source"], "bloom_round_1")
            self.assertEqual(rows[0]["round_idx"], "1")
            self.assertAlmostEqual(float(rows[0]["confidence"]), 0.92, places=4)
            self.assertEqual(rows[2]["status"], "unknown")

            jsonl_out = export_predictions(samples, assignments, tmp / "out_jsonl", fmt="jsonl")
            lines = jsonl_out.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 3)
            rec0 = json.loads(lines[0])
            self.assertEqual(rec0["labels"], ["cat", "pet"])

            folder_out = export_predictions(samples, assignments, tmp / "out_folder", fmt="folder")
            self.assertTrue((folder_out / "cat" / "img_1_sample.png").is_file())
            self.assertTrue((folder_out / "pet" / "img_1_sample.png").is_file())
            self.assertTrue((folder_out / "unknown" / "txt_1.txt").is_file())
            self.assertTrue((folder_out / "unknown" / "txt_2.txt").is_file())
            self.assertTrue((folder_out / "manifest.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
