<h1 align="center">
  <img src="Docs/Images/title.svg" alt="Sproutly" width="720">
</h1>

<p align="center"><em>Local-first seed-to-bloom annotation toolkit for Computer Vision and NLP with Multi-Backbone Ensemble.</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/license-MIT-E91E63?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=454545" alt="license">
  <img src="https://img.shields.io/github/last-commit/CBG6682/Sproutly?style=flat&logo=git&logoColor=white&labelColor=454545&color=E91E63" alt="last commit">
  <img src="https://img.shields.io/github/languages/top/CBG6682/Sproutly?style=flat&labelColor=454545&color=E91E63" alt="top language">
  <img src="https://img.shields.io/github/languages/count/CBG6682/Sproutly?style=flat&labelColor=454545&color=E91E63" alt="languages">
</p>

<p align="center"><em>Built with the tools and technologies:</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Hugging%20Face-F59E0B.svg?style=flat&logo=huggingface&logoColor=white" alt="Hugging Face">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E.svg?style=flat&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Gradio-FF7C00.svg?style=flat&logo=gradio&logoColor=white" alt="Gradio">
  <img src="https://img.shields.io/badge/Typer-009688.svg?style=flat&logo=typer&logoColor=white" alt="Typer">
  <img src="https://img.shields.io/badge/SQLite-003B57.svg?style=flat&logo=sqlite&logoColor=white" alt="SQLite">
  <img src="https://img.shields.io/badge/Pytest-0A9EDC.svg?style=flat&logo=pytest&logoColor=white" alt="Pytest">
</p>

<div align="center">

| **6 / 6** | **96.8%** | **202 / 202** | **<= 2.26 GB** |
|:---:|:---:|:---:|:---:|
| Datasets #1 Macro-F1 (k=10) | CIFAR-10 auto-accuracy | Passing unit and E2E tests | Peak inference VRAM (T4) |

</div>

<details>
<summary><b>Table of Contents</b></summary>

- [Overview](#overview)
- [Key capabilities](#key-capabilities)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Benchmark results](#benchmark-results)
- [Production runs and qualitative inspection](#production-runs-and-qualitative-inspection)
- [Ablation highlights](#ablation-highlights)
- [Limitations and roadmap](#limitations-and-roadmap)
- [License](#license)

</details>

---

## Overview

Sproutly is a local-first annotation toolkit for single-label and multi-label Computer Vision and NLP tasks. Starting from a small set of `k` user-labeled anchor seeds per class, it extracts L2-normalized FP32 embeddings from one or more frozen backbones and iteratively expands labels across rounds with cluster purity filtering, a calibrated secondary linear probe, and round-level audit rollback.

```mermaid
flowchart LR
    Data["Raw Data / HF Hub"] --> Emb["Frozen Backbones (FP32)"]
    Emb --> Seeds["Anchor Seeds (k / class)"]
    Seeds --> Bloom["BloomEngine + Ensemble (B8)"]
    Bloom --> Audit["Purity + Audit Check"]
    Audit --> Export["SessionStore / Export"]
```

---

## Key capabilities

- 🌱 **Seed-anchored Bloom loop:** Separates immutable `anchor_prototypes` from `dynamic_prototypes` updated per `(class, cluster_id)` via medoid or EMA, preventing prototype drift across rounds.
- 🔗 **Multi-backbone ensemble (`B8`):** Fuses `>= 2` frozen backbones (`softmax` with `T=0.25`, `vote`, or `concat`) with adaptive per-backbone weighting and optional adaptive zero-shot priors.
- 🛡️ **Cluster-soft and atomic hard rollback:** Demotes only failing clusters to `review_queue` under `cluster_soft` rollback while keeping clean clusters, or atomically reverts rounds in SQLite `SessionStore`.
- 🏷️ **Single-label and multi-label CV/NLP:** Supports `image_cls` (`timm`, `HFClipVisionBackbone`) and `text_cls` (`transformers`, `sentence-transformers`, `TfidfSvdTextBackbone`) with dedicated selection and Jaccard audit metrics.
- ⚙️ **Hardware-aware execution:** Auto-detects CPU/GPU/RAM/VRAM (`HardwareProfile`) to select presets, batch sizes, and `fp16`/`bf16` extraction with mandatory FP32 scoring and normalization.
- 📊 **Reproducible evaluation and UI:** Ships with `B0`–`B8` baselines, hyperparameter ablation, `Assets/` visualization generators, CLI pipelines, a local Gradio UI, and the thin orchestrator `demo.ipynb`.

---

## Installation

Requires `Python >= 3.11`. Install the core package with Vision, NLP, UI, and dev extras:

```bash
pip install -e ".[vision,nlp,ui,dev]"
```

Optional extras for FAISS/HDBSCAN, UMAP, or everything together:

```bash
pip install -e ".[search,viz]"
pip install -e ".[all]"
```

> [!NOTE]
> When optional dependencies (`faiss-cpu`, `hdbscan`, `umap-learn`) are absent, Sproutly automatically falls back to exact PyTorch FP32 matmul, `KMeans`/`MiniBatchKMeans`, and 2D PCA without breaking pipelines.

---

## Quick start

Run offline synthetic smoke tests on CPU (no network or GPU required):

```bash
pytest Tests/ -v
python Scripts/train.py --smoke-test --task image_cls --visualize
python Scripts/train.py --smoke-test --task text_cls --visualize
python Scripts/eval.py --smoke-test --visualize
python Scripts/infer.py --smoke-test
```

Run a multi-backbone ensemble (`B8`) training, evaluation, and inference pipeline on a Hugging Face dataset:

```bash
python Scripts/train.py \
  --task image_cls \
  --backbone vit_small_patch14_dinov2.lvd142m \
  --backbones vit_small_patch14_dinov2.lvd142m,openai/clip-vit-base-patch16 \
  --ensemble-mode softmax \
  --data hf://uoft-cs/cifar10 \
  --sample-fraction 0.20 \
  --seeds-per-class 5 \
  --config Configs/bloom.yaml \
  --visualize \
  --output-dir Outputs/train_image_cls

python Scripts/eval.py \
  --session-db Outputs/train_image_cls/session.db \
  --ground-truth Outputs/train_image_cls/ground_truth.json \
  --visualize \
  --output-dir Outputs/eval_image_cls
```

Launch the interactive Gradio UI or run the `B0`–`B8` benchmark suite:

```bash
sproutly ui
python Benchmark/run_benchmark.py --task image_cls --dataset cifar10 --config Configs/benchmark.yaml
```

For end-to-end GPU execution on Google Colab or Kaggle, open `demo.ipynb`.

---

## Benchmark results

All benchmarks were executed on `2x Tesla T4` (`fp16` feature extraction, `fp32` scoring) across 6 datasets (4 single-label, 2 multi-label), `k in {1, 3, 5, 10}`, and 3 random seeds (`42, 43, 44`) under the unified `OracleAuditor` protocol.

- **Single-label Vision (`cifar10`, `eurosat`):** Primary `vit_small_patch14_dinov2.lvd142m`; `B8` ensemble adds `openai/clip-vit-base-patch16`.
- **Single-label Text (`ag_news`):** Primary `sentence-transformers/all-MiniLM-L6-v2`; `B8` ensemble adds `intfloat/multilingual-e5-small`.
- **Single-label Fine-Grained Text (`banking77`, 77 classes):** Primary `intfloat/multilingual-e5-small`; `B8` ensemble adds `sentence-transformers/all-MiniLM-L6-v2`.
- **Multi-label (`amazon_planet`, 17 classes; `go_emotions`, 28 classes):** Same modality backbones above in `multi_label` mode.

### Comparison at `k = 10` seeds per class

| Dataset | Mode | Best `B1`–`B6` Acc ↑ | `B7` Acc ↑ | `B8` Acc ↑ | `B8` Macro-F1 ↑ | `B8` Cov ↑ | `B8` Auto-Acc ↑ | `B8` Risk ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cifar10` | single_label | **0.911** (`B5`) | 0.909 | 0.900 | **0.932** | 0.929 | **0.968** | **0.032** |
| `eurosat` | single_label | **0.853** (`B5`) | 0.807 | 0.818 | **0.861** | 0.874 | **0.933** | **0.067** |
| `ag_news` | single_label | 0.829 (`B1`) | 0.804 | **0.840** | **0.856** | 0.960 | **0.873** | **0.127** |
| `banking77` | single_label | 0.807 (`B3`) | 0.812 | **0.836** | **0.877** | 0.896 | **0.905** | **0.095** |
| `amazon_planet` | multi_label | **0.505** (`B5`) | 0.477 | 0.494 | **0.680** | 0.973 | 0.459 | 0.541 |
| `go_emotions` | multi_label | **0.299** (`B2`) | 0.195 | 0.250 | **0.458** | 0.469 | **0.423** | **0.577** |

### Low-seed highlights (`k = 1, 3, 5`)

| Dataset | Setting | Best `B1`–`B6` Acc ↑ | `B7` Acc ↑ | `B8` Acc ↑ | `B8` Macro-F1 ↑ | `B8` Cov ↑ | `B8` Auto-Acc ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cifar10` | `k = 1` | 0.891 (`B4`) | 0.685 | **0.913** | **0.932** | 0.957 | **0.954** |
| `cifar10` | `k = 3` | 0.891 (`B4`) | 0.847 | **0.909** | **0.931** | 0.951 | **0.956** |
| `eurosat` | `k = 3` | 0.743 (`B5`) | 0.746 | **0.821** | **0.852** | 0.902 | **0.908** |
| `ag_news` | `k = 5` | 0.788 (`B5`) | 0.751 | **0.817** | **0.831** | 0.958 | **0.850** |
| `banking77` | `k = 5` | 0.700 (`B2`) | 0.651 | **0.731** | **0.771** | 0.845 | **0.838** |
| `go_emotions` | `k = 1` | **0.175** (`B5`) | 0.054 | 0.171 | 0.130 | 0.562 | **0.267** |

<p align="center">
  <img src="Assets/cifar10/benchmark_comparison.png" alt="CIFAR-10 B0 to B8 benchmark comparison" width="80%">
</p>

<p align="center">
  <img src="Assets/banking77/benchmark_comparison.png" alt="Banking77 B0 to B8 benchmark comparison" width="80%">
</p>

<p align="center">
  <img src="Assets/go_emotions/benchmark_comparison.png" alt="GoEmotions multi-label B0 to B8 benchmark comparison" width="80%">
</p>

### Step latency, throughput, and peak VRAM (Tesla T4, `fp16`)

| Dataset | Train Latency (ms) ↓ | Infer Latency (ms) ↓ | Infer Throughput (samples/s) ↑ | Primary Infer VRAM (MB) ↓ | Ensemble Infer VRAM (MB) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cifar10` | 32.28 | 7.53 | 531.0 | 465.1 | 1691.8 |
| `eurosat` | 33.23 | 6.81 | 587.7 | 465.1 | 1691.8 |
| `ag_news` | 24.82 | 5.46 | 732.1 | 453.4 | 1901.9 |
| `banking77` | 78.80 | 10.07 | 397.2 | 2264.7 | 2264.7 |
| `amazon_planet` | 32.05 | 6.86 | 583.0 | 465.1 | 1691.8 |
| `go_emotions` | 25.16 | 5.48 | 730.2 | 453.4 | 1901.9 |

Full per-dataset CSV/JSON outputs are stored in [Docs/Results](Docs/Results) and remaining charts in [Assets](Assets).

---

## Production runs and qualitative inspection

End-to-end production runs with `B8` (`k = 5` seeds/class, 20% stratified split) followed by held-out test inference (`2,000` images and `1,520` texts):

| Pipeline | Samples | Coverage ↑ | Accuracy ↑ | Macro-F1 ↑ | Auto-Acc ↑ | Selective Risk ↓ | Test Infer Cov ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `image_cls` (`cifar10`) | 10,000 | 0.937 | **0.885** | **0.910** | **0.944** | **0.056** | **0.967** |
| `text_cls` (`ag_news`) | 24,000 | **0.964** | 0.772 | 0.786 | 0.800 | 0.200 | 0.926 |

<p align="center">
  <img src="Assets/image_cls/training_curves.png" alt="CIFAR-10 production Bloom coverage and audit schedule" width="80%">
</p>

<p align="center">
  <img src="Assets/image_cls/prediction_cases.png" alt="CIFAR-10 success vs failure prediction cases" width="80%">
</p>

<p align="center">
  <img src="Assets/text_cls/prediction_cases.png" alt="AG News success vs failure prediction cases" width="80%">
</p>

- **Success cases:** Clear single-topic news articles and distinct CIFAR-10 objects achieve `1.00` confidence.
- **Failure cases:** Vision errors occur on low-resolution `32x32` ambiguous silhouettes (e.g., ostrich labeled as `deer`, vintage truck as `automobile`); text errors occur on cross-topic articles where `Business` vs `Sci/Tech` or `World` vs `Sports` overlap.

---

## Ablation highlights

Single-factor ablation (`k = 1`, `seed = 42`) confirms the contribution of `cluster_soft` rollback, `auto_calibrate_tau`, and multi-backbone fusion across datasets:

| Factor | Comparison | `cifar10` Acc ↑ | `eurosat` Acc ↑ | `ag_news` Acc ↑ | `banking77` Acc ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| `rollback_mode` | `round` vs `cluster_soft` | 0.377 → **0.739** | 0.266 → **0.477** | 0.643 → **0.717** | 0.141 → **0.316** |
| `ensemble_mode` | `softmax` / `vote` / `concat` | 0.918 / 0.906 / **0.935** | **0.709** / 0.680 / 0.705 | 0.823 / **0.828** / 0.808 | **0.540** / 0.517 / 0.528 |
| `zero_shot_prior_weight` | `0.0` vs `0.35` | 0.869 → **0.918** | **0.728** → 0.709 | **0.831** → 0.823 | 0.504 → **0.540** |
| `tau_sim` (no auto-cal) | `0.65` → `0.85` | 0.302 → 0.218 | 0.267 → 0.253 | 0.480 → 0.003 | 0.261 → 0.050 |

<p align="center">
  <img src="Assets/cifar10/ablation_summary.png" alt="CIFAR-10 ablation study summary" width="80%">
</p>

---

## Limitations and roadmap

- **1-shot variance:** With `k = 1` seed per class on overlapping text datasets (`ag_news` `B8` `0.578`), quality depends heavily on the initial seed draw; performance stabilizes from `k >= 3`.
- **Zero-shot limits on domain multi-label:** General CLIP prompts (`B4`) remain weak on 17-class satellite multi-label imagery (`amazon_planet` Macro-F1 `0.127`), whereas `B8` reaches `0.680` Macro-F1 with few-shot Bloom expansion.
- **Fine-grained 28-emotion overlap:** On `go_emotions`, `B8` leads in Macro-F1 (`0.458`) and Auto-Accuracy (`0.423`) while keeping `0.469` coverage by deferring ambiguous items to review.
- **Benchmark protocol note:** GPU benchmarks in `demo.ipynb` ran across 3 seeds (`42, 43, 44`) on Tesla T4; `B8` takes `6–24s` per full dataset run depending on class count and pool size.

### Next milestones (Phase 2)

- **M4:** Object detection and instance/semantic segmentation via `MobileSAM` / `SAM 2` with a dedicated web canvas UI and COCO/YOLO/VOC/mask PNG export.
- **M5:** Multilingual NER, POS tagging, and sentence-pair similarity/NLI (`CoNLL`, `CoNLL-U`, Vietnamese word segmentation).
- **Optional extension:** Unsupervised LoRA domain adaptation (`SimMIM`/`MAE` and `MLM`/`SimCSE`/`TSDAE`) with `AdaptGuard` and `AdapterHub`.

---

## License

Released under the MIT License. See `pyproject.toml` for package metadata.
