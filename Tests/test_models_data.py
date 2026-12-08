from __future__ import annotations

import csv
import importlib.util
import json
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
from Sproutly.Data.collators import TSDAECollator
from Sproutly.Models import (
    HFTextBackbone,
    LoRAManager,
    TextAdaptWrapper,
    TimmVisionBackbone,
    TinySyntheticTextEncoder,
    TinySyntheticViT,
    VisionAdaptWrapper,
)
from Sproutly.Models.lora_adapter import _ensure_peft_torchao_compat, _infer_target_modules
from Sproutly.Models.text_backbone import _resolve_word_segmenter, _underthesea_segmenter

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
        base_state = {k: v.detach().clone() for k, v in vit.state_dict().items()}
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

        with torch.no_grad():
            for n, p in lora_vit.named_parameters():
                if "lora_B" in n:
                    p.add_(0.05)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = LoRAManager.save_adapter(lora_vit, Path(tmpdir) / "adapter")
            fresh_vit = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
            fresh_vit.load_state_dict(base_state)
            fresh_vit.eval()
            probe = torch.randn(1, 3, 32, 32)
            with torch.inference_mode():
                base_out = fresh_vit(probe)

            reloaded = LoRAManager.load_adapter(fresh_vit, save_dir)
            reloaded.eval()
            lora_vit.eval()
            with torch.inference_mode():
                reloaded_out = reloaded(probe)
                self.assertTrue(torch.allclose(lora_vit(probe), reloaded_out, atol=1e-5))
                self.assertFalse(torch.allclose(base_out, reloaded_out, atol=1e-5))

    def test_lora_manager_handles_incompatible_torchao_in_peft(self) -> None:
        torchao_err = (
            "Found an incompatible version of torchao. Found version 0.10.0, "
            "but only versions above 0.16.0 are supported"
        )

        def raising_torchao_available() -> bool:
            raise ImportError(torchao_err)

        def raising_unrelated_import() -> bool:
            raise ImportError("missing unrelated optional package")

        if HAS_PEFT:
            import peft.import_utils as peft_import_utils

            try:
                importlib.import_module("peft.tuners.lora.torchao")
            except ImportError:
                pass

            peft_modules = [
                mod
                for mod in list(sys.modules.values())
                if mod is not None
                and (
                    getattr(mod, "__name__", "") == "peft"
                    or getattr(mod, "__name__", "").startswith("peft.")
                )
                and hasattr(mod, "is_torchao_available")
            ]
            if peft_import_utils not in peft_modules:
                peft_modules.append(peft_import_utils)

            saved_attrs = [(mod, getattr(mod, "is_torchao_available")) for mod in peft_modules]
            try:
                for mod in peft_modules:
                    setattr(mod, "is_torchao_available", raising_torchao_available)

                vit = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
                with warnings.catch_warnings(record=True) as apply_warnings:
                    warnings.simplefilter("always")
                    lora_vit = LoRAManager.apply_lora(vit, rank=4, alpha=8)
                self.assertTrue(
                    any(
                        issubclass(w.category, UserWarning) and "torchao" in str(w.message).lower()
                        for w in apply_warnings
                    )
                )

                with tempfile.TemporaryDirectory() as tmpdir:
                    save_dir = LoRAManager.save_adapter(lora_vit, Path(tmpdir) / "adapter")
                    for mod in peft_modules:
                        setattr(mod, "is_torchao_available", raising_torchao_available)
                    fresh_vit = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
                    with warnings.catch_warnings(record=True) as load_warnings:
                        warnings.simplefilter("always")
                        reloaded = LoRAManager.load_adapter(fresh_vit, save_dir)
                    self.assertIsNotNone(reloaded)
                    self.assertTrue(
                        any(
                            issubclass(w.category, UserWarning)
                            and "torchao" in str(w.message).lower()
                            for w in load_warnings
                        )
                    )

                setattr(peft_import_utils, "is_torchao_available", raising_unrelated_import)
                with self.assertRaises(ImportError):
                    _ensure_peft_torchao_compat()
            finally:
                for mod, orig_fn in saved_attrs:
                    setattr(mod, "is_torchao_available", orig_fn)
            return

        fake_import_utils = types.ModuleType("peft.import_utils")
        fake_import_utils.is_torchao_available = raising_torchao_available  # type: ignore[attr-defined]

        fake_torchao = types.ModuleType("peft.tuners.lora.torchao")
        fake_torchao.is_torchao_available = raising_torchao_available  # type: ignore[attr-defined]

        class FakeLoraConfig:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        class FakePeftModel:
            @staticmethod
            def from_pretrained(base_model: torch.nn.Module, src_dir: str) -> torch.nn.Module:
                if fake_torchao.is_torchao_available():
                    raise AssertionError("Expected torchao dispatch to be disabled.")
                return base_model

        def fake_get_peft_model(model: torch.nn.Module, cfg: FakeLoraConfig) -> torch.nn.Module:
            if fake_torchao.is_torchao_available():
                raise AssertionError("Expected torchao dispatch to be disabled.")
            return model

        fake_peft = types.ModuleType("peft")
        fake_peft.LoraConfig = FakeLoraConfig  # type: ignore[attr-defined]
        fake_peft.get_peft_model = fake_get_peft_model  # type: ignore[attr-defined]
        fake_peft.PeftModel = FakePeftModel  # type: ignore[attr-defined]

        patched_modules = {
            "peft": fake_peft,
            "peft.import_utils": fake_import_utils,
            "peft.tuners.lora.torchao": fake_torchao,
        }
        with patch.dict(sys.modules, patched_modules):
            vit = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
            with warnings.catch_warnings(record=True) as apply_warnings:
                warnings.simplefilter("always")
                adapted = LoRAManager.apply_lora(vit, rank=4, alpha=8)
            self.assertIs(adapted, vit)
            self.assertTrue(
                any(
                    issubclass(w.category, UserWarning) and "torchao" in str(w.message).lower()
                    for w in apply_warnings
                )
            )
            self.assertFalse(fake_import_utils.is_torchao_available())
            self.assertFalse(fake_torchao.is_torchao_available())

            fake_import_utils.is_torchao_available = raising_torchao_available  # type: ignore[attr-defined]
            fake_torchao.is_torchao_available = raising_torchao_available  # type: ignore[attr-defined]

            with tempfile.TemporaryDirectory() as tmpdir:
                adapter_dir = Path(tmpdir) / "adapter"
                adapter_dir.mkdir(parents=True, exist_ok=True)
                with warnings.catch_warnings(record=True) as load_warnings:
                    warnings.simplefilter("always")
                    loaded = LoRAManager.load_adapter(vit, adapter_dir)
                self.assertIs(loaded, vit)
                self.assertTrue(
                    any(
                        issubclass(w.category, UserWarning) and "torchao" in str(w.message).lower()
                        for w in load_warnings
                    )
                )

            fake_import_utils.is_torchao_available = raising_unrelated_import  # type: ignore[attr-defined]
            with self.assertRaises(ImportError):
                _ensure_peft_torchao_compat()

    def test_deberta_target_modules_and_tied_mlm_head(self) -> None:
        class MockDebertaBlock(torch.nn.Module):
            def __init__(self, dim: int = 16) -> None:
                super().__init__()
                self.query_proj = torch.nn.Linear(dim, dim)
                self.key_proj = torch.nn.Linear(dim, dim)
                self.value_proj = torch.nn.Linear(dim, dim)
                self.dense = torch.nn.Linear(dim, dim)

        deberta_mock = MockDebertaBlock(dim=16)
        inferred = _infer_target_modules(deberta_mock)
        self.assertEqual(inferred, ["query_proj", "key_proj", "value_proj"])

        enc = TinySyntheticTextEncoder(vocab_size=128, embed_dim=32)
        mlm_wrap = TextAdaptWrapper(enc, objective="mlm", vocab_size=128)
        self.assertIsNone(mlm_wrap.head.decoder)
        self.assertIs(mlm_wrap.head.tied_weight, enc.token_emb.weight)

    def test_timm_vision_backbone_dynamic_size_and_swin_guard(self) -> None:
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

        self.assertTrue(vit_bb.supports_lora)
        self.assertEqual(vit_bb.in_chans, 3)
        self.assertTrue(create_calls[0].get("dynamic_img_size"))

        self.assertFalse(swin_bb.supports_lora)
        self.assertEqual(swin_bb.in_chans, 3)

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

    def test_infer_target_modules_skips_conv2d_patch_embed_proj(self) -> None:
        class MockPatchEmbed(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = torch.nn.Conv2d(3, 16, kernel_size=14, stride=14)

        class MockAttn(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.qkv = torch.nn.Linear(16, 48)
                self.proj = torch.nn.Linear(16, 16)

        class MockBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = MockAttn()

        class MockViT(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.patch_embed = MockPatchEmbed()
                self.blocks = torch.nn.ModuleList([MockBlock(), MockBlock()])

        vit = MockViT()
        targets = _infer_target_modules(vit)
        self.assertEqual(targets, ["qkv", "attn.proj"])

        def matches_peft(name: str) -> bool:
            return name in targets or any(name.endswith(f".{t}") for t in targets)

        matched_modules = {
            name: mod for name, mod in vit.named_modules() if name and matches_peft(name)
        }
        self.assertNotIn("patch_embed.proj", matched_modules)
        self.assertIn("blocks.0.attn.qkv", matched_modules)
        self.assertIn("blocks.0.attn.proj", matched_modules)
        self.assertTrue(all(isinstance(m, torch.nn.Linear) for m in matched_modules.values()))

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

    def test_vision_adapt_wrapper_non_divisible_patch_size_14(self) -> None:
        for objective in ("simmim", "mae"):
            with self.subTest(objective=objective):
                vit = TinySyntheticViT(image_size=28, patch_size=14, embed_dim=32, depth=1, num_heads=4)
                wrapper = VisionAdaptWrapper(vit, objective=objective, decoder_dim=24, decoder_heads=3)
                wrapper.zero_grad()
                pixels = torch.randn(2, 3, 32, 32)
                out = wrapper(pixels, progress=0.5)
                self.assertEqual(out["loss"].dtype, torch.float32)
                self.assertEqual(out["embeddings"].shape, (2, 32))
                self.assertEqual(out["patch_mask"].shape, (2, 3, 3))
                self.assertTrue(torch.isfinite(out["loss"]).item())
                out["loss"].backward()
                _assert_finite_trainable_grads(self, wrapper)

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

    def test_tsdae_collator_and_word_segmenter(self) -> None:
        class MockHFTokenizer:
            pad_token_id = 0
            cls_token_id = 101
            sep_token_id = 102
            all_special_ids = [0, 101, 102]

            def __len__(self) -> int:
                return 1000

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
        collator = TSDAECollator(
            tokenizer=tok,
            max_length=32,
            delete_prob=0.99,
            word_segmenter=lambda s: s.replace("-", "_"),
            seed=42,
        )
        batch = collator(
            [
                {"sample_id": "s1", "text": "hoc-sinh di hoc o truong"},
                {"sample_id": "s2", "text": "mot"},
            ]
        )
        self.assertEqual(batch["input_ids"].dtype, torch.long)
        self.assertEqual(batch["noisy_input_ids"].dtype, torch.long)
        self.assertEqual(batch["noisy_attention_mask"].dtype, torch.long)
        self.assertEqual(batch["labels"].dtype, torch.long)
        # Special tokens (CLS=101, SEP=102) must be preserved in noisy view.
        for row_idx in range(2):
            active_noisy = batch["noisy_input_ids"][row_idx][
                batch["noisy_attention_mask"][row_idx].bool()
            ].tolist()
            self.assertEqual(active_noisy[0], 101)
            self.assertEqual(active_noisy[-1], 102)
            # At least 1 content token must survive even with delete_prob=0.99.
            content_noisy = [t for t in active_noisy if t not in {0, 101, 102}]
            self.assertGreaterEqual(len(content_noisy), 1)
        self.assertLessEqual(batch["noisy_input_ids"].shape[1], batch["input_ids"].shape[1])

        # Verify TextCollator word_segmenter hook & TSDAE end-to-end loss/backward.
        txt_collator = TextCollator(max_length=32, word_segmenter=lambda s: "x_" + s)
        txt_out = txt_collator([{"sample_id": "t1", "text": "a"}])
        self.assertEqual(txt_out["input_ids"].shape[1], 3)

        byte_tsdae = TSDAECollator(max_length=32, delete_prob=0.6, vocab_size=256, seed=7)
        byte_batch = byte_tsdae(
            [
                {"sample_id": "b1", "text": "sproutly text domain adaptation"},
                {"sample_id": "b2", "text": ""},
            ]
        )
        enc = TinySyntheticTextEncoder(vocab_size=256, embed_dim=32)
        tsd_wrap = TextAdaptWrapper(enc, objective="tsdae", vocab_size=256)
        tsd_out = tsd_wrap(
            byte_batch["input_ids"],
            byte_batch["attention_mask"],
            noisy_input_ids=byte_batch["noisy_input_ids"],
            noisy_attention_mask=byte_batch["noisy_attention_mask"],
        )
        self.assertTrue(torch.isfinite(tsd_out["loss"]).item())
        tsd_out["loss"].backward()
        _assert_finite_trainable_grads(self, tsd_wrap)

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
