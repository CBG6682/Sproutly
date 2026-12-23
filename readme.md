<h1 align="center">
  <img src="Assets/title.svg" alt="Sproutly" width="720">
</h1>

<p align="center"><em>Local-first seed-to-bloom annotation toolkit for Computer Vision and NLP with Multi-Backbone Ensemble.</em></p>

<p align="center">
  <img src="https://img.shields.io/github/license/CBG6682/Sproutly?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=454545&color=E91E63" alt="license">
  <img src="https://img.shields.io/github/last-commit/CBG6682/Sproutly?style=flat&logo=git&logoColor=white&labelColor=454545&color=E91E63" alt="last commit">
  <img src="https://img.shields.io/github/languages/top/CBG6682/Sproutly?style=flat&labelColor=454545&color=E91E63&logoColor=white" alt="top language">
  <img src="https://img.shields.io/github/languages/count/CBG6682/Sproutly?style=flat&labelColor=454545&color=E91E63&logoColor=white" alt="languages">
</p>

<p align="center"><em>Built with the tools and technologies:</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E.svg?style=flat&logo=huggingface&logoColor=white" alt="Hugging Face">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E.svg?style=flat&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Gradio-FF7C00.svg?style=flat&logo=gradio&logoColor=white" alt="Gradio">
  <img src="https://img.shields.io/badge/Typer-009688.svg?style=flat&logo=typer&logoColor=white" alt="Typer">
  <img src="https://img.shields.io/badge/SQLite-003B57.svg?style=flat&logo=sqlite&logoColor=white" alt="SQLite">
  <img src="https://img.shields.io/badge/Pytest-0A9EDC.svg?style=flat&logo=pytest&logoColor=white" alt="Pytest">
</p>

<div align="center">

| **87–96%** | **96.8%** | **202 / 202** | **<= 2.26 GB** |
|:---:|:---:|:---:|:---:|
| Auto-label coverage (single-label, k=10) | CIFAR-10 auto-accuracy (k=10) | Passing unit and E2E tests | Peak inference VRAM (T4) |

</div>

<details>
<summary><b>Table of Contents</b></summary>

- [Overview](#overview)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Benchmark results](#benchmark-results)
- [Production runs](#production-runs)
- [Ablation highlights](#ablation-highlights)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License](#license)

</details>

---

## Overview

Sproutly is a local-first annotation toolkit for single-label and multi-label Computer Vision and NLP classification. Starting from `k` user-labeled anchor seeds per class, it extracts L2-normalized FP32 embeddings from frozen backbones and iteratively expands labels across rounds with purity filtering, a calibrated secondary linear probe, and round-level audit rollback. Uncertain items are deferred to a review queue rather than forced into a class.

- **Best fit:** low-seed settings (`k <= 5`) or specialized domains where zero-shot models are weak (such as `eurosat` at `k = 3`).
- **Less compelling:** once roughly 10 labels per class exist, a plain linear probe matches or exceeds `B8` in overall accuracy on 4 of the 6 evaluated datasets; there, `B8` mainly provides selective-risk control on auto-labeled items.

---

## Architecture

The pipeline isolates frozen representation extraction, iterative seed-anchored scoring, audit verification, and persistent storage across modular packages under `Sproutly/`.

```mermaid
flowchart LR
    Data["Raw Data / HF Hub"] --> Emb["Frozen Backbones (FP32)"]
    Emb --> Seeds["Anchor Seeds (k / class)"]
    Seeds --> Bloom["BloomEngine + Ensemble (B8)"]
    Bloom --> Audit["Purity + Audit Check"]
    Audit --> Export["SessionStore / Export"]
```

- **Seed-anchored Bloom loop (`Engine/bloom_loop.py`, `Modules/bloom_ops.py`):** Separates immutable `anchor_prototypes` from `dynamic_prototypes` updated per `(class, cluster_id)` via medoid or EMA to limit prototype drift.
- **Multi-backbone ensemble (`B8`):** Fuses two or more frozen backbones (`softmax` at `T=0.25`, `vote`, or `concat`) with adaptive weighting and optional zero-shot priors.
- **Rollback and persistence (`Core/session.py`):** Supports `cluster_soft` rollback (demoting only failing clusters to `review_queue`) and atomic hard round rollback backed by SQLite `SessionStore`.
- **Modality and hardware adapters (`Models/`, `Tasks/`, `Core/hardware.py`):** Handles `image_cls` (`timm`, `HFClipVisionBackbone`) and `text_cls` (`transformers`, `sentence-transformers`, `TfidfSvdTextBackbone`) in single-label or multi-label mode, auto-selecting `fp16`/`bf16` extraction via `HardwareProfile` while keeping scoring in FP32.
- **Interfaces (`cli.py`, `Ui/gradio_app.py`, `Benchmark/`):** Exposes CLI pipelines, a local Gradio UI, `B0`–`B8` benchmarks, ablation runners, and the thin orchestrator `demo.ipynb`.

---

## Installation

Requires `Python >= 3.11`. Install the core package with Vision, NLP, UI, and dev extras:

```bash
pip install -e ".[vision,nlp,ui,dev]"
```

Optional extras for FAISS/HDBSCAN, UMAP, or the full bundle:

```bash
pip install -e ".[search,viz]"
pip install -e ".[all]"
```

> [!NOTE]
> When optional dependencies (`faiss-cpu`, `hdbscan`, `umap-learn`) are absent, Sproutly falls back to exact PyTorch FP32 matmul, `KMeans`/`MiniBatchKMeans`, and 2D PCA without breaking pipelines.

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

Run a multi-backbone ensemble (`B8`) training and evaluation pipeline on a Hugging Face dataset:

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

Launch the local Gradio UI or run the `B0`–`B8` benchmark suite:

```bash
sproutly ui
python Benchmark/run_benchmark.py --task image_cls --dataset cifar10 --config Configs/benchmark.yaml
```

For end-to-end GPU execution on Google Colab or Kaggle, use `demo.ipynb`.

---

## Benchmark results

All benchmarks ran on `2x Tesla T4` (`fp16` feature extraction, `fp32` scoring) across 6 datasets (4 single-label, 2 multi-label), `k in {1, 3, 5, 10}`, and 3 seeds (`42, 43, 44`) under `OracleAuditor`. Reported numbers are means over the 3 seeds.

- **Single-label vision (`cifar10`, `eurosat`):** Primary `vit_small_patch14_dinov2.lvd142m`; `B8` adds `openai/clip-vit-base-patch16`.
- **Single-label text (`ag_news`):** Primary `sentence-transformers/all-MiniLM-L6-v2`; `B8` adds `intfloat/multilingual-e5-small`.
- **Fine-grained text (`banking77`, 77 classes):** Primary `intfloat/multilingual-e5-small`; `B8` adds `sentence-transformers/all-MiniLM-L6-v2`.
- **Multi-label (`amazon_planet`, 17 classes; `go_emotions`, 28 classes):** Same modality backbones above in `multi_label` mode.

> [!IMPORTANT]
> `B8` fuses two backbones and can include a zero-shot prior, so it receives more information than single-backbone baselines. Part of its low-`k` advantage stems from the ensemble and prior rather than the Bloom loop alone (see [Ablation highlights](#ablation-highlights)).

### Metric definitions

- **Acc:** fraction of the full pool with a correct final label (deferred items count as errors).
- **Cov (coverage):** fraction of the pool assigned a label automatically.
- **Auto-Acc / Risk:** accuracy on auto-labeled items only; **Risk** is `1 - Auto-Acc`. Do not compare `Auto-Acc` directly against full-pool `Acc` of baselines that label every item.

### Comparison at `k = 10` seeds per class

| Dataset | Mode | Best `B1`–`B6` Acc ↑ | `B7` Acc ↑ | `B8` Acc ↑ | `B8` Cov | `B8` Auto-Acc | `B8` Risk ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cifar10` | `single_label` | **0.911** (`B5`) | 0.909 | 0.900 | 0.929 | 0.968 | 0.032 |
| `eurosat` | `single_label` | **0.853** (`B5`) | 0.807 | 0.818 | 0.874 | 0.933 | 0.067 |
| `ag_news` | `single_label` | 0.829 (`B1`) | 0.804 | **0.840** | 0.960 | 0.873 | 0.127 |
| `banking77` | `single_label` | 0.807 (`B3`) | 0.812 | **0.836** | 0.896 | 0.905 | 0.095 |
| `amazon_planet` | `multi_label` | **0.505** (`B5`) | 0.477 | 0.494 | 0.973 | 0.459 | 0.541 |
| `go_emotions` | `multi_label` | **0.299** (`B2`) | 0.195 | 0.250 | 0.469 | 0.423 | 0.577 |

At `k = 10`, `B8` leads overall accuracy on `ag_news` and `banking77`, while the best baseline leads by `1.1`–`4.9` points on the other four datasets. Across single-label datasets, `B8` auto-labels `87`–`96%` of the pool with `3.2%`–`12.7%` selective risk.

### Low-seed highlights (`k = 1, 3, 5`)

| Dataset | Setting | Best `B1`–`B6` Acc ↑ | `B7` Acc ↑ | `B8` Acc ↑ | `B8` Cov | `B8` Auto-Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `cifar10` | `k = 1` | 0.891 (`B4`) | 0.685 | **0.913** | 0.957 | 0.954 |
| `cifar10` | `k = 3` | 0.891 (`B4`) | 0.847 | **0.909** | 0.951 | 0.956 |
| `eurosat` | `k = 3` | 0.743 (`B5`) | 0.746 | **0.821** | 0.902 | 0.908 |
| `ag_news` | `k = 5` | 0.788 (`B5`) | 0.751 | **0.817** | 0.958 | 0.850 |
| `banking77` | `k = 5` | 0.700 (`B2`) | 0.651 | **0.731** | 0.845 | 0.838 |
| `go_emotions` | `k = 1` | **0.175** (`B5`) | 0.054 | 0.171 | 0.562 | 0.267 |

- **`cifar10` (`k = 1, 3`):** `B8` beats `k`-independent CLIP zero-shot (`B4`, `0.891`) by `2.2` and `1.8` points; ablation shows the zero-shot prior drives much of the `k = 1` gain.
- **`eurosat` (`k = 3`):** Largest margin (`0.821` vs `0.743`), where general zero-shot baselines lag.
- **`go_emotions` (`k = 1`):** `B8` trails the best baseline slightly (`0.171` vs `0.175`).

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
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cifar10` | 32.28 | 7.53 | 531.0 | 465.1 | 1691.8 |
| `eurosat` | 33.23 | 6.81 | 587.7 | 465.1 | 1691.8 |
| `ag_news` | 24.82 | 5.46 | 732.1 | 453.4 | 1901.9 |
| `banking77` | 78.80 | 10.07 | 397.2 | 2264.7 | 2264.7 |
| `amazon_planet` | 32.05 | 6.86 | 583.0 | 465.1 | 1691.8 |
| `go_emotions` | 25.16 | 5.48 | 730.2 | 453.4 | 1901.9 |

Full CSV/JSON outputs are stored in [Docs/Results](Docs/Results) and remaining charts in [Assets](Assets).

---

## Production runs

End-to-end `B8` runs (`k = 5` seeds/class, 20% stratified split) with held-out test inference (`2,000` images and `1,520` texts):

| Pipeline | Samples | Coverage | Accuracy | Auto-Acc | Selective Risk ↓ | Test Infer Cov |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `image_cls` (`cifar10`) | 10,000 | 0.937 | 0.885 | 0.944 | 0.056 | 0.967 |
| `text_cls` (`ag_news`) | 24,000 | 0.964 | 0.772 | 0.800 | 0.200 | 0.926 |

<p align="center">
  <img src="Assets/image_cls/training_curves.png" alt="CIFAR-10 production Bloom coverage and audit schedule" width="80%">
</p>

<p align="center">
  <img src="Assets/image_cls/prediction_cases.png" alt="CIFAR-10 success vs failure prediction cases" width="80%">
</p>

<p align="center">
  <img src="Assets/text_cls/prediction_cases.png" alt="AG News success vs failure prediction cases" width="80%">
</p>

- **Success cases:** Distinct CIFAR-10 objects and single-topic news articles reach `1.00` confidence.
- **Failure cases:** Vision errors arise on ambiguous `32x32` silhouettes (ostrich as `deer`, vintage truck as `automobile`); text errors occur on cross-topic articles overlapping `Business` vs `Sci/Tech` or `World` vs `Sports`.

---

## Ablation highlights

Single-factor ablation (`k = 1`, `seed = 42`, single run) isolates individual design choices. Because it uses one seed at the lowest `k`, small gaps should not be over-interpreted.

| Factor | Comparison | `cifar10` Acc ↑ | `eurosat` Acc ↑ | `ag_news` Acc ↑ | `banking77` Acc ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `rollback_mode` | `round` vs `cluster_soft` | 0.377 → **0.739** | 0.266 → **0.477** | 0.643 → **0.717** | 0.141 → **0.316** |
| `ensemble_mode` | `softmax` / `vote` / `concat` | 0.918 / 0.906 / **0.935** | **0.709** / 0.680 / 0.705 | 0.823 / **0.828** / 0.808 | **0.540** / 0.517 / 0.528 |
| `zero_shot_prior_weight` | `0.0` vs `0.35` | 0.869 → **0.918** | **0.728** → 0.709 | **0.831** → 0.823 | 0.504 → **0.540** |
| `tau_sim` (no auto-cal) | `0.65` → `0.85` | 0.302 → 0.218 | 0.267 → 0.253 | 0.480 → 0.003 | 0.261 → 0.050 |

- **Rollback mode:** `cluster_soft` outperforms whole-round rollback on all four datasets by demoting only failing clusters.
- **Fusion mode:** Compares backbone combination strategies with small, dataset-dependent differences; no single mode wins everywhere.
- **Zero-shot prior:** Helps strongly on `cifar10` (`0.869 → 0.918`) and `banking77`, and is neutral or slightly negative on `eurosat` and `ag_news`.
- **Similarity threshold:** Fixed absolute `tau_sim` is brittle (`ag_news` collapses from `0.480` to `0.003`), motivating `auto_calibrate_tau` as the default.

<p align="center">
  <img src="Assets/cifar10/ablation_summary.png" alt="CIFAR-10 ablation study summary" width="80%">
</p>

---

## Limitations

- **Simulated annotator:** Benchmarks rely on `OracleAuditor` using ground-truth labels; real human error and fatigue will reduce effective quality below these best-case figures.
- **Human seeds in pool:** Seeds and audited items count toward final pool accuracy. With many classes (`banking77`, 77 classes), larger `k` supplies a substantial share of human labels.
- **Public datasets and pretrained backbones:** Pretrained encoders may have seen similar public data, so results on proprietary domains can differ.
- **1-shot variance:** At `k = 1` on overlapping text (`ag_news` `B8` `0.578`), outcomes depend strongly on the initial seed draw; stability improves from `k >= 3`.
- **Multi-label domain gaps:** General CLIP prompts (`B4`) remain weak on 17-class satellite imagery (`amazon_planet`), and on 28-emotion `go_emotions` `B8` covers `46.9%` (`0.423` auto-accuracy, `0.250` overall vs `0.299` for `B2`), offering selective labeling rather than higher full-pool accuracy.
- **Scope and compute:** Release v0.1 covers classification only. GPU runs in `demo.ipynb` take `6`–`24s` per dataset across 3 seeds on Tesla T4 depending on class count and pool size.
- **Deferred experiment (unsupervised LoRA adaptation):** `SimMIM`/`MAE` and `MLM`/`SimCSE`/`TSDAE` adaptation with `AdaptGuard` and `AdapterHub` did not yield consistent gains over frozen backbones and is excluded from benchmarks and v0.1.

---

## Roadmap

Planned Phase 2 milestones documented for future releases:

- **M4:** Object detection and instance/semantic segmentation via `MobileSAM` / `SAM 2` with a web canvas UI and COCO/YOLO/VOC/mask PNG export.
- **M5:** Multilingual NER, POS tagging, and sentence-pair similarity/NLI (`CoNLL`, `CoNLL-U`, Vietnamese word segmentation).

---

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for full terms.
