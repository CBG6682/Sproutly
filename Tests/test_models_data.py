from __future__ import annotations

import csv
import json
import os
import pickle
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch.utils.data import DataLoader

from Sproutly.Core import LabelAssignment, LabelMode, REGISTRY, SampleRecord
from Sproutly.Data import (
    ImageClassificationDataset,
    TextClassificationDataset,
    TextCollator,
    VisionCollator,
    export_predictions,
    import_hf_dataset,
    import_image_folder,
    import_tabular,
)
from Sproutly.Models import (
    HFClipVisionBackbone,
    HFTextBackbone,
    TfidfSvdTextBackbone,
    TimmVisionBackbone,
    TinySyntheticTextEncoder,
    TinySyntheticViT,
)
from Sproutly.Models.text_backbone import _resolve_word_segmenter, _underthesea_segmenter


class TestModelsAndBackbones(unittest.TestCase):
    """Tests for Sproutly/Models shapes, edge cases, and backbone interfaces."""

    def test_tiny_synthetic_vit_shapes_multi_dim_and_batch_one(self) -> None:
        for embed_dim, num_heads in ((32, 4), (64, 4), (96, 6)):
            with self.subTest(embed_dim=embed_dim):
                vit = TinySyntheticViT(
                    image_size=32,
                    patch_size=8,
                    embed_dim=embed_dim,
                    depth=2,
                    num_heads=num_heads,
                )
                for batch_size, hw in ((1, 32), (3, 48)):
                    x = torch.randn(batch_size, 3, hw, hw)
                    emb = vit(x)
                    cls_tok, patch_toks = vit.forward_features(x)
                    expected_patches = (hw // 8) ** 2
                    self.assertEqual(emb.shape, (batch_size, embed_dim))
                    self.assertEqual(cls_tok.shape, (batch_size, embed_dim))
                    self.assertEqual(patch_toks.shape, (batch_size, expected_patches, embed_dim))
                    self.assertTrue(torch.isfinite(emb).all().item())

    def test_tiny_synthetic_text_encoder_multi_dim_and_edge_cases(self) -> None:
        for embed_dim, num_heads in ((32, 4), (64, 4), (96, 6)):
            with self.subTest(embed_dim=embed_dim):
                enc = TinySyntheticTextEncoder(
                    vocab_size=256,
                    embed_dim=embed_dim,
                    depth=2,
                    num_heads=num_heads,
                )
                # B=1, T=1, all-zero attention mask
                ids = torch.zeros((1, 1), dtype=torch.long)
                mask = torch.zeros((1, 1), dtype=torch.long)
                emb = enc(ids, mask)
                toks = enc.forward_tokens(ids, mask)
                self.assertEqual(emb.shape, (1, embed_dim))
                self.assertEqual(toks.shape, (1, 1, embed_dim))
                self.assertTrue(torch.isfinite(emb).all().item())

                # Normal batch
                ids_b = torch.randint(0, 256, (2, 8), dtype=torch.long)
                mask_b = torch.ones((2, 8), dtype=torch.long)
                emb_b = enc(ids_b, mask_b)
                self.assertEqual(emb_b.shape, (2, embed_dim))
                self.assertTrue(torch.isfinite(emb_b).all().item())

    def test_tfidf_svd_text_backbone_fit_encode_and_edge_cases(self) -> None:
        bb = TfidfSvdTextBackbone(max_features=128, n_components=8)
        with self.assertRaises(RuntimeError):
            bb.encode(["hello world"])
        with self.assertRaises(ValueError):
            bb.fit([])

        corpus = [
            "apple banana orange fruit",
            "car truck bus vehicle",
            "python pytorch machine learning",
            "dog cat pet animal",
            "coffee tea water drink",
        ]
        bb.fit(corpus)
        embs = bb(corpus[:3])
        self.assertEqual(embs.shape, (3, bb.embed_dim))
        self.assertEqual(embs.dtype, torch.float32)
        self.assertTrue(torch.isfinite(embs).all().item())

        empty_embs = bb.encode([])
        self.assertEqual(empty_embs.shape, (0, bb.embed_dim))
        self.assertEqual(empty_embs.dtype, torch.float32)

    def test_timm_vision_backbone_dynamic_size_and_in_chans(self) -> None:
        class DummyPatchEmbed(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.patch_size = (16, 16)
                self.proj = torch.nn.Conv2d(3, 64, kernel_size=16, stride=16)

        class DummyTimmModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_features = 64
                self.patch_embed = DummyPatchEmbed()
                self.default_cfg = {"input_size": (3, 224, 224)}

        create_calls: list[dict[str, object]] = []

        def fake_create_model(name: str, **kwargs: object) -> DummyTimmModel:
            create_calls.append({"name": name, **kwargs})
            if "swin" in name and "dynamic_img_size" in kwargs:
                raise TypeError("dynamic_img_size not supported")
            return DummyTimmModel()

        fake_timm = types.SimpleNamespace(create_model=fake_create_model)
        with patch.dict(sys.modules, {"timm": fake_timm}):
            vit_bb = TimmVisionBackbone("vit_base_patch16_224", pretrained=False)
            swin_bb = TimmVisionBackbone("swin_tiny_patch4_window7_224", pretrained=False)

        self.assertEqual(vit_bb.in_chans, 3)
        self.assertEqual(vit_bb.embed_dim, 64)
        self.assertTrue(create_calls[0].get("dynamic_img_size"))
        self.assertEqual(swin_bb.in_chans, 3)
        self.assertEqual(swin_bb.embed_dim, 64)

    def test_hf_text_backbone_tokenizer_phobert_hook_and_weight_tying(self) -> None:
        class DummyHFModel(torch.nn.Module):
            def __init__(self, vocab_size: int = 100, hidden_size: int = 16) -> None:
                super().__init__()
                self.config = types.SimpleNamespace(
                    hidden_size=hidden_size, vocab_size=vocab_size
                )
                self.word_emb = torch.nn.Embedding(vocab_size, hidden_size)

            def get_input_embeddings(self) -> torch.nn.Embedding:
                return self.word_emb

            def forward(
                self, input_ids: torch.Tensor, attention_mask: torch.Tensor
            ) -> types.SimpleNamespace:
                hidden = self.word_emb(input_ids) * attention_mask.unsqueeze(-1).float()
                return types.SimpleNamespace(last_hidden_state=hidden)

        fake_transformers = types.SimpleNamespace(
            AutoModel=types.SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: DummyHFModel()
            ),
            AutoTokenizer=types.SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: types.SimpleNamespace(
                    pad_token_id=1, all_special_ids=[0, 1, 2]
                )
            ),
        )
        with patch.dict(
            sys.modules,
            {"transformers": fake_transformers, "pyvi": None, "underthesea": None},
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                phobert_bb = HFTextBackbone("vinai/phobert-base-v2", normalize=True)
            self.assertTrue(any("PhoBERT" in str(w.message) for w in caught))
            self.assertIsNotNone(phobert_bb.tokenizer)
            self.assertTrue(callable(phobert_bb.word_segmenter))
            self.assertEqual(phobert_bb.word_segmenter("xin   chào  bạn"), "xin chào bạn")
            weight = phobert_bb.get_input_embedding_weight()
            self.assertIsNotNone(weight)
            self.assertEqual(tuple(weight.shape), (100, 16))

            ids = torch.tensor([[3, 4, 5]], dtype=torch.long)
            mask = torch.tensor([[1, 1, 1]], dtype=torch.long)
            emb = phobert_bb(ids, mask)
            self.assertAlmostEqual(float(emb.norm(dim=-1).item()), 1.0, places=4)

            no_tok_bb = HFTextBackbone(
                "sentence-transformers/all-MiniLM-L6-v2",
                load_tokenizer=False,
                word_segmenter=lambda s: s.upper(),
            )
            self.assertIsNone(no_tok_bb.tokenizer)
            self.assertEqual(no_tok_bb.word_segmenter("abc"), "ABC")

    def test_timm_vision_backbone_nhwc_and_nchw_4d_features(self) -> None:
        raw_nhwc = torch.arange(2 * 7 * 7 * 64, dtype=torch.float32).reshape(2, 7, 7, 64)
        raw_nchw = raw_nhwc.permute(0, 3, 1, 2).contiguous()

        class DummySwinModel(torch.nn.Module):
            def __init__(self, set_output_fmt: bool) -> None:
                super().__init__()
                self.num_features = 64
                if set_output_fmt:
                    self.output_fmt = "NHWC"

            def forward_features(self, x: torch.Tensor) -> torch.Tensor:
                return raw_nhwc[: x.shape[0]]

        class DummyCNNModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_features = 64

            def forward_features(self, x: torch.Tensor) -> torch.Tensor:
                return raw_nchw[: x.shape[0]]

        def fake_create_model(name: str, **kwargs: object) -> torch.nn.Module:
            if "swin_fmt" in name:
                return DummySwinModel(set_output_fmt=True)
            if "swin" in name:
                return DummySwinModel(set_output_fmt=False)
            return DummyCNNModel()

        fake_timm = types.SimpleNamespace(create_model=fake_create_model)
        x = torch.randn(2, 3, 224, 224)
        with patch.dict(sys.modules, {"timm": fake_timm}):
            swin_fmt = TimmVisionBackbone("swin_fmt_tiny", pretrained=False)
            swin_infer = TimmVisionBackbone("swin_tiny", pretrained=False)
            cnn_bb = TimmVisionBackbone("resnet18", pretrained=False)

        for swin_bb in (swin_fmt, swin_infer):
            pooled, patch_tokens = swin_bb.forward_features(x)
            self.assertEqual(pooled.shape, (2, 64))
            self.assertEqual(patch_tokens.shape, (2, 49, 64))
            self.assertTrue(torch.allclose(pooled, raw_nhwc.mean(dim=(1, 2))))
            self.assertTrue(torch.allclose(patch_tokens, raw_nhwc.reshape(2, 49, 64)))

        cnn_pooled, cnn_tokens = cnn_bb.forward_features(x)
        self.assertEqual(cnn_pooled.shape, (2, 64))
        self.assertEqual(cnn_tokens.shape, (2, 49, 64))
        self.assertTrue(torch.allclose(cnn_pooled, raw_nchw.mean(dim=(-2, -1))))

    def test_underthesea_segmenter_is_picklable(self) -> None:
        fake_underthesea = types.SimpleNamespace(
            word_tokenize=lambda txt, format="text": "_".join((txt or "").split())
        )
        with patch.dict(
            sys.modules,
            {"pyvi": None, "underthesea": fake_underthesea},
        ):
            seg = _resolve_word_segmenter("vinai/phobert-base-v2", None)
            self.assertIs(seg, _underthesea_segmenter)
            reloaded = pickle.loads(pickle.dumps(seg))
            self.assertEqual(reloaded("hoc sinh di hoc"), "hoc_sinh_di_hoc")

    def test_hf_clip_vision_backbone_offline_and_edge_cases(self) -> None:
        class DummyClipVisionModel(torch.nn.Module):
            def __init__(self, hidden_size: int = 24, num_patches: int = 4) -> None:
                super().__init__()
                self.hidden_size = hidden_size
                self.num_patches = num_patches
                self.conv = torch.nn.Conv2d(3, hidden_size, kernel_size=16, stride=16)

            def forward(self, pixel_values: torch.Tensor) -> types.SimpleNamespace:
                bsz = pixel_values.shape[0]
                feat = self.conv(pixel_values).flatten(2).transpose(1, 2)
                if self.num_patches == 0:
                    cls_tok = feat.mean(dim=1, keepdim=True)
                    return types.SimpleNamespace(
                        last_hidden_state=cls_tok,
                        pooler_output=cls_tok.squeeze(1),
                    )
                cls_tok = feat.mean(dim=1, keepdim=True)
                last_hidden = torch.cat([cls_tok, feat[:, : self.num_patches, :]], dim=1)
                return types.SimpleNamespace(
                    last_hidden_state=last_hidden,
                    pooler_output=cls_tok.squeeze(1),
                )

        class DummyClipModel(torch.nn.Module):
            def __init__(
                self,
                hidden_size: int = 24,
                proj_dim: int = 16,
                num_patches: int = 4,
            ) -> None:
                super().__init__()
                self.config = types.SimpleNamespace(
                    projection_dim=proj_dim,
                    vision_config=types.SimpleNamespace(
                        hidden_size=hidden_size,
                        patch_size=16,
                        num_channels=3,
                    ),
                )
                self.vision_model = DummyClipVisionModel(
                    hidden_size=hidden_size, num_patches=num_patches
                )
                self.visual_projection = torch.nn.Linear(hidden_size, proj_dim, bias=False)
                self.text_emb = torch.nn.Embedding(128, proj_dim)

            def get_text_features(
                self, input_ids: torch.Tensor, attention_mask: torch.Tensor
            ) -> torch.Tensor:
                mask_f = attention_mask.float().unsqueeze(-1)
                return (self.text_emb(input_ids) * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)

        def dummy_tokenizer(
            texts: list[str],
            padding: bool = True,
            truncation: bool = True,
            return_tensors: str = "pt",
        ) -> dict[str, torch.Tensor]:
            max_len = max(len(t.split()) for t in texts) if texts else 1
            ids = torch.zeros((len(texts), max_len), dtype=torch.long)
            mask = torch.zeros((len(texts), max_len), dtype=torch.long)
            for row, txt in enumerate(texts):
                tokens = txt.split()
                for col, tok in enumerate(tokens):
                    ids[row, col] = (sum(ord(ch) for ch in tok) % 127) + 1
                    mask[row, col] = 1
            return {"input_ids": ids, "attention_mask": mask}

        self.assertIs(REGISTRY.get("vision_backbone", "HFClipVisionBackbone"), HFClipVisionBackbone)

        dummy_model = DummyClipModel(hidden_size=24, proj_dim=16, num_patches=4)
        bb = HFClipVisionBackbone(
            "openai/clip-vit-base-patch16",
            pretrained=False,
            clip_model=dummy_model,
            tokenizer=dummy_tokenizer,
        )
        self.assertEqual(bb.embed_dim, 16)
        self.assertEqual(bb.patch_size, 16)
        self.assertEqual(bb.in_chans, 3)
        self.assertNotIn("clip_mean", bb.state_dict())
        self.assertNotIn("clip_std", bb.state_dict())

        # B=1 and B=3 in FP32
        for bsz in (1, 3):
            px = torch.rand((bsz, 3, 32, 32), dtype=torch.float32)
            emb = bb(px)
            pooled, patches = bb.forward_features(px)
            self.assertEqual(emb.shape, (bsz, 16))
            self.assertEqual(pooled.shape, (bsz, 16))
            self.assertEqual(patches.shape, (bsz, 4, 16))
            self.assertEqual(emb.dtype, torch.float32)
            self.assertTrue(torch.isfinite(emb).all().item())

        # FP16 dtype preservation across normalization
        bb_fp16 = HFClipVisionBackbone(
            "openai/clip-vit-base-patch16",
            pretrained=False,
            clip_model=DummyClipModel(hidden_size=24, proj_dim=16, num_patches=4).half(),
            tokenizer=dummy_tokenizer,
        )
        px_fp16 = torch.rand((1, 3, 32, 32), dtype=torch.float16)
        emb_fp16 = bb_fp16(px_fp16)
        self.assertEqual(emb_fp16.shape, (1, 16))
        self.assertEqual(emb_fp16.dtype, torch.float16)
        self.assertTrue(torch.isfinite(emb_fp16).all().item())

        # last_hidden_state.shape[1] == 1 edge case
        bb_no_patch = HFClipVisionBackbone(
            "openai/clip-vit-base-patch16",
            pretrained=False,
            clip_model=DummyClipModel(hidden_size=24, proj_dim=16, num_patches=0),
            tokenizer=dummy_tokenizer,
        )
        pooled_np, patches_np = bb_no_patch.forward_features(torch.rand((1, 3, 32, 32)))
        self.assertEqual(pooled_np.shape, (1, 16))
        self.assertEqual(patches_np.shape, (1, 1, 16))

        # encode_text batching & empty input
        empty_txt = bb.encode_text([])
        self.assertEqual(empty_txt.shape, (0, 16))
        self.assertEqual(empty_txt.dtype, torch.float32)

        txt_embs = bb.encode_text(["cat", "dog", "bird", "car", "ship"], batch_size=2)
        self.assertEqual(txt_embs.shape, (5, 16))
        self.assertEqual(txt_embs.dtype, torch.float32)
        self.assertTrue(torch.allclose(txt_embs.norm(dim=-1), torch.ones(5), atol=1e-5))

        # encode_class_prompts (default 4 templates, custom templates, empty classes)
        empty_cls = bb.encode_class_prompts([])
        self.assertEqual(empty_cls.shape, (0, 16))
        self.assertEqual(empty_cls.dtype, torch.float32)

        cls_embs = bb.encode_class_prompts(["fire_truck", "airplane", "cat"])
        self.assertEqual(cls_embs.shape, (3, 16))
        self.assertEqual(cls_embs.dtype, torch.float32)
        self.assertTrue(torch.allclose(cls_embs.norm(dim=-1), torch.ones(3), atol=1e-5))

        # Lazy transformers import path
        fake_transformers = types.SimpleNamespace(
            CLIPConfig=lambda: types.SimpleNamespace(),
            CLIPModel=types.SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: DummyClipModel(),
            ),
            AutoTokenizer=types.SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: dummy_tokenizer,
            ),
        )
        with patch.dict(sys.modules, {"transformers": fake_transformers}):
            lazy_bb = HFClipVisionBackbone("openai/clip-vit-base-patch16", pretrained=True)
            self.assertEqual(lazy_bb.embed_dim, 16)
            self.assertEqual(lazy_bb.encode_class_prompts(["cat", "dog"]).shape, (2, 16))

        # Verify TOKENIZERS_PARALLELISM=false is set before AutoTokenizer.from_pretrained
        seen_env_values: list[str | None] = []

        def fake_from_pretrained(*args, **kwargs):
            seen_env_values.append(os.environ.get("TOKENIZERS_PARALLELISM"))
            return dummy_tokenizer

        fake_transformers_env = types.SimpleNamespace(
            CLIPConfig=lambda: types.SimpleNamespace(),
            CLIPModel=types.SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: DummyClipModel(),
            ),
            AutoTokenizer=types.SimpleNamespace(
                from_pretrained=fake_from_pretrained,
            ),
        )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
            with patch.dict(sys.modules, {"transformers": fake_transformers_env}):
                HFClipVisionBackbone("openai/clip-vit-base-patch16", pretrained=True)
            self.assertEqual(seen_env_values, ["false"])
            self.assertEqual(os.environ.get("TOKENIZERS_PARALLELISM"), "false")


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

    def test_import_hf_dataset_list_class_label_multilabel(self) -> None:
        class FakeClassLabel:
            names = ["forest", "water", "road"]

        class FakeListFeatureDataset(list):
            features = {"labels": [FakeClassLabel()]}

        fake = FakeListFeatureDataset(
            [
                {"text": "river in woods", "labels": [0, 1]},
                {"text": "highway", "labels": [2]},
                {"text": "empty", "labels": []},
            ]
        )
        samples, labels = import_hf_dataset(
            fake,
            text_col="text",
            label_col="labels",
            label_mode="multi_label",
        )
        self.assertEqual(len(samples), 3)
        self.assertEqual(labels["hf_0"], ["forest", "water"])
        self.assertEqual(labels["hf_1"], ["road"])
        self.assertNotIn("hf_2", labels)

        # Edge cases: empty list feature or None feature without .names should not fail
        class FakeEmptyFeatureDataset(list):
            features = {"labels": []}

        empty_fake = FakeEmptyFeatureDataset([{"text": "a", "labels": ["x"]}])
        _, empty_labels = import_hf_dataset(
            empty_fake,
            text_col="text",
            label_col="labels",
            label_mode="multi_label",
        )
        self.assertEqual(empty_labels["hf_0"], ["x"])

        class FakeNoneFeatureDataset(list):
            features = {"labels": None}

        none_fake = FakeNoneFeatureDataset([{"text": "b", "labels": ["y"]}])
        _, none_labels = import_hf_dataset(
            none_fake,
            text_col="text",
            label_col="labels",
            label_mode="multi_label",
        )
        self.assertEqual(none_labels["hf_0"], ["y"])

    def test_vision_and_text_collators_end_to_end(self) -> None:
        v_samples = [
            SampleRecord(id=f"v{i}", uri_or_text=f"synthetic://v{i}", modality="image")
            for i in range(3)
        ]
        v_labels = {"v0": ["cat"], "v1": ["dog"]}
        v_ds = ImageClassificationDataset(
            v_samples, v_labels, image_size=32, allow_synthetic_fallback=True
        )

        # B=1 edge case & resize check
        v_loader_b1 = DataLoader(v_ds, batch_size=1, collate_fn=VisionCollator(image_size=(24, 24)))
        b1 = next(iter(v_loader_b1))
        self.assertEqual(b1["pixel_values"].shape, (1, 3, 24, 24))
        self.assertEqual(b1["pixel_values"].dtype, torch.float32)
        self.assertEqual(b1["is_labeled"].tolist(), [True])

        # Multi-sample VisionCollator
        v_batch = VisionCollator()([v_ds[0], v_ds[1], v_ds[2]])
        self.assertEqual(v_batch["pixel_values"].shape, (3, 3, 32, 32))
        self.assertEqual(v_batch["sample_ids"], ["v0", "v1", "v2"])
        self.assertEqual(v_batch["is_labeled"].tolist(), [True, True, False])

        # TextCollator (including empty text and B=1)
        t_samples = [
            SampleRecord(id="t0", uri_or_text="sproutly labels fast", modality="text"),
            SampleRecord(id="t1", uri_or_text="", modality="text"),
        ]
        t_ds = TextClassificationDataset(t_samples, {"t0": ["alpha"]})

        text_batch = TextCollator(max_length=32)([t_ds[0], t_ds[1]])
        self.assertEqual(text_batch["input_ids"].shape[0], 2)
        self.assertGreaterEqual(text_batch["input_ids"].shape[1], 1)
        self.assertTrue(
            torch.equal(
                text_batch["attention_mask"][1],
                torch.zeros_like(text_batch["attention_mask"][1]),
            )
        )
        self.assertEqual(text_batch["is_labeled"].tolist(), [True, False])

        text_b1 = TextCollator(max_length=16)([t_ds[1]])
        self.assertEqual(text_b1["input_ids"].shape, (1, 1))
        self.assertEqual(text_b1["attention_mask"].sum().item(), 0)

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

    def test_text_collator_with_tokenizer_and_word_segmenter(self) -> None:
        class MockHFTokenizer:
            pad_token_id = 0

            def __call__(
                self,
                texts: list[str],
                padding: bool = True,
                truncation: bool = True,
                max_length: int = 256,
                return_tensors: str = "pt",
            ) -> dict[str, torch.Tensor]:
                seqs = []
                for txt in texts:
                    toks = [101] + [10 + (abs(hash(w)) % 200) for w in txt.split()[: max_length - 2]] + [102]
                    seqs.append(toks)
                max_len = max(len(s) for s in seqs)
                ids = torch.zeros((len(seqs), max_len), dtype=torch.long)
                mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
                for i, s in enumerate(seqs):
                    ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                    mask[i, : len(s)] = 1
                return {"input_ids": ids, "attention_mask": mask}

        tok = MockHFTokenizer()
        tok_collator = TextCollator(
            tokenizer=tok,
            max_length=32,
            word_segmenter=lambda s: s.replace("-", "_"),
        )
        batch = tok_collator(
            [
                {"sample_id": "s1", "text": "hoc-sinh di hoc"},
                {"sample_id": "s2", "text": "mot"},
            ]
        )
        self.assertEqual(batch["input_ids"].dtype, torch.long)
        self.assertEqual(batch["attention_mask"].dtype, torch.long)
        self.assertEqual(batch["input_ids"].shape, (2, 5))

        txt_collator = TextCollator(max_length=32, word_segmenter=lambda s: "x_" + s)
        txt_out = txt_collator([{"sample_id": "t1", "text": "a"}])
        self.assertEqual(txt_out["input_ids"].shape[1], 3)

    def test_image_dataset_corrupted_file_and_imagenet_norm(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            good_path = root / "white.png"
            bad_path = root / "corrupt.jpg"
            Image.new("RGB", (16, 16), color=(255, 255, 255)).save(good_path)
            bad_path.write_bytes(b"not-a-valid-jpeg-file")

            samples = [
                SampleRecord(id="good_1", uri_or_text=str(good_path), modality="image"),
                SampleRecord(id="bad_1", uri_or_text=str(bad_path), modality="image"),
            ]
            ds_norm = ImageClassificationDataset(
                samples,
                image_size=16,
                imagenet_norm=True,
            )
            good_tensor = ds_norm[0]["pixel_values"]
            self.assertEqual(good_tensor.shape, (3, 16, 16))
            expected_ch0 = (1.0 - 0.485) / 0.229
            expected_ch1 = (1.0 - 0.456) / 0.224
            expected_ch2 = (1.0 - 0.406) / 0.225
            self.assertAlmostEqual(float(good_tensor[0, 0, 0].item()), expected_ch0, places=4)
            self.assertAlmostEqual(float(good_tensor[1, 0, 0].item()), expected_ch1, places=4)
            self.assertAlmostEqual(float(good_tensor[2, 0, 0].item()), expected_ch2, places=4)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                bad_tensor = ds_norm[1]["pixel_values"]
            self.assertEqual(bad_tensor.shape, (3, 16, 16))
            self.assertEqual(bad_tensor.dtype, torch.float32)
            self.assertTrue(torch.isfinite(bad_tensor).all().item())
            self.assertTrue(any("bad_1" in str(w.message) for w in caught))


if __name__ == "__main__":
    unittest.main()
