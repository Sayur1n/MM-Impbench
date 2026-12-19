# MM-ImpBench: Measuring Multimodal Implicitness for Graded Evaluation of Vision–Language Models

Official implementation and benchmark release for **"MM-ImpBench: Measuring Multimodal Implicitness for Graded Evaluation of Vision–Language Models"** (**ICLR 2027**).

## About

Our paper has been accepted by **ICLR 2027**. Vision–language models (VLMs) perform strongly across many multimodal tasks, yet their ability to recover *implied* meaning remains fragile in safety-critical settings such as coded hate speech, sarcasm, and implicit toxicity. Existing benchmarks typically encode implicitness only through phenomenon-specific categories or binary labels. We treat multimodal implicitness as a **continuous, task-independent property** and introduce:
- **MM-ImpScore**: a reference-free metric grounded in the discrepancy between an image–text pair's *surface compositional meaning* ($z_c$) and its *joint pragmatic meaning* ($z_p$), trained on controlled **semantic families** (8,000 families; 33,478 accepted members) with both a lightweight **BLIP-2** backbone and a high-capacity **Qwen3-VL-Embedding-8B** backbone.
- **MM-ImpBench**: a graded benchmark of **4,136** image–text pairs spanning six datasets across hate speech, offensive content, sarcasm, and multimodal safety, stratified into four implicitness levels (**L1–L4**).

---

## News

- 🎉 **Our paper has been accepted by ICLR 2027!**
- Released **MM-ImpBench** four-level benchmark JSON (`data/mm_impbench/mm_impbench.json`), the **training_families** corpus package, and unified training/evaluation/scoring code for both **BLIP-2** and **Qwen3-VL-Embedding-8B** backbones.

---

## 1. Datasets & Benchmark Preparation

### 1.1 MM-ImpBench: Four-Level Graded Benchmark

To respect third-party dataset licenses, **we do not redistribute original images or raw source datasets**. Instead, we release the complete graded benchmark file at [`data/mm_impbench/mm_impbench.json`](data/mm_impbench/mm_impbench.json), containing each sample's source identifier, original binary label, continuous implicitness score (`s_imp` $\in [0, 2]$), and four-level stratification (`L1`–`L4`, cutoffs `0.80 / 1.15 / 1.50`):

| Source Dataset | Domain | Split | Total | L1 `[0.00, 0.80)` | L2 `[0.80, 1.15)` | L3 `[1.15, 1.50)` | L4 `[1.50, 2.00]` | Official Source |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FHM** | Hateful Memes | `test` | 1,000 | 60 (6.0%) | 225 (22.5%) | 483 (48.3%) | 232 (23.2%) | [Kaggle](https://www.kaggle.com/datasets/parthchokhra/facebook-hateful-meme-dataset) / [DrivenData](https://github.com/drivendataorg/hateful-memes) |
| **H-VLI** | Multimodal Hate | `test` | 1,178 | 98 (8.3%) | 204 (17.3%) | 440 (37.4%) | 436 (37.0%) | [GitHub (Sayur1n/H-VLI)](https://github.com/Sayur1n/H-VLI) |
| **MMSD2.0** | Sarcasm | `test` | 500 | 83 (16.6%) | 121 (24.2%) | 166 (33.2%) | 130 (26.0%) | [GitHub (JoeYing1019/MMSD2.0)](https://github.com/JoeYing1019/MMSD2.0) |
| **MultiOFF** | Offensive Memes | `train` | 444 | 12 (2.7%) | 98 (22.1%) | 212 (47.7%) | 122 (27.5%) | [GitHub (MultiOFF)](https://github.com/bharathichezhiyan/Multimodal-Meme-Classification-Identifying-Offensive-Content-in-Image-and-Text) |
| **SarcNet** | Sarcasm (EN) | `val+test` | 514 | 71 (13.8%) | 113 (22.0%) | 182 (35.4%) | 148 (28.8%) | [GitHub (yuetanbupt/SarcNet)](https://github.com/yuetanbupt/SarcNet) |
| **ShieldVLM** | Multimodal Safety | `test` | 500 | 171 (34.2%) | 192 (38.4%) | 109 (21.8%) | 28 (5.6%) | [GitHub](https://github.com/thu-coai/ShieldVLM) / [Hugging Face](https://huggingface.co/datasets/thu-coai/ShieldVLM) |
| **Pooled** | — | — | **4,136** | **495 (12.0%)** | **953 (23.0%)** | **1,592 (38.5%)** | **1,096 (26.5%)** | — |

#### Benchmark JSON Format

`data/mm_impbench/mm_impbench.json` stores sample identifiers, original binary labels, continuous scores, and four-level assignments (not raw images or texts). To evaluate your own VLM on MM-ImpBench, download the six source datasets from the official links above and join each entry by `(dataset, split, id)`.

Each entry inside `samples` follows:

```json
{
  "dataset": "FHM",
  "split": "test",
  "id": "10234",
  "label": 1,
  "s_imp": 1.604033,
  "level": "L4"
}
```

Quick loading example:

```python
import json

with open("data/mm_impbench/mm_impbench.json", "r", encoding="utf-8") as f:
    bench = json.load(f)

l4_samples = [s for s in bench["samples"] if s["level"] == "L4"]
print(f"Total: {bench['total_samples']}, L4 count: {len(l4_samples)}")
```

---

### 1.2 Training Corpus: Semantic Families (`training_families`)

To train **MM-ImpScore**, each semantic family fixes a pragmatic proposition while varying communicative directness (**Explicit `E` vs. Implicit `I`**) and image dependence (**Image-Independent `ID` vs. Image-Dependent `D`**), paired with optional visual counterfactuals that keep the text fixed while replacing the image to make the reading explicit.

<p align="center">
  <img src="assets/fig2_semantic_family.png" width="95%" alt="Semantic family construction and training-corpus statistics">
</p>

#### Step A: Download `training_families.zip`

Download the packaged training corpus **`training_families.zip`** (containing `train.jsonl`, `val.jsonl`, `test.jsonl`, and `counterfactual_images/` together) from Google Drive:
- **Google Drive:** [Download `training_families.zip`](https://drive.google.com/file/d/1YOM0aMjLUY10fRIeX7kZLge8IHMZMvqF/view?usp=drive_link)

Extract `training_families.zip` directly into `data/` so that the unpacked layout is:

```text
data/
└── training_families/
    ├── train.jsonl              # 5,563 families
    ├── val.jsonl                # 1,211 families
    ├── test.jsonl               # 1,226 families
    └── counterfactual_images/   # 1,162 visual counterfactual images (counterfactual_0001.* ~ counterfactual_1162.*)
```

#### Step B: Download Third-Party Source Images

`training_families` references source images from eight public multimodal datasets using **relative paths under `datasets/`**. Download the source datasets from their official links:

| Dataset | Families (I / E) | Official Source |
| :--- | :---: | :--- |
| **FHM** (+ HatReD metadata) | 1,687 (1,457 / 230) | [FHM (Kaggle)](https://www.kaggle.com/datasets/parthchokhra/facebook-hateful-meme-dataset) · [HatReD (GitHub)](https://github.com/Social-AI-Studio/HatRed) |
| **H-VLI** | 1,406 (1,406 / 0) | [GitHub (Sayur1n/H-VLI)](https://github.com/Sayur1n/H-VLI) |
| **MMSD2.0** | 1,610 (1,275 / 335) | [GitHub (JoeYing1019/MMSD2.0)](https://github.com/JoeYing1019/MMSD2.0) |
| **Memotion** | 1,331 (1,141 / 190) | [Kaggle (Memotion 7k)](https://www.kaggle.com/datasets/williamscott701/memotion-dataset-7k) / [SemEval-2020 Task 8](https://competitions.codalab.org/competitions/20629) |
| **MultiMET** | 888 (888 / 0) | [GitHub (dutir-ysq/MultiMET)](https://github.com/dutir-ysq/MultiMET) |
| **MVSA-Single** | 570 (207 / 363) | [MVSA Project / Hugging Face Mirror](https://huggingface.co/datasets/Manith/MVSA) |
| **SarcNet** | 351 (118 / 233) | [GitHub (yuetanbupt/SarcNet)](https://github.com/yuetanbupt/SarcNet) |
| **VLSU** | 157 (135 / 22) | [GitHub (apple/ml-vlsu)](https://github.com/apple/ml-vlsu) |

Organize the downloaded source images under `datasets/` at the repository root as follows (matching the relative paths in `training_families`):

```text
datasets/
├── FHM/
│   └── data/img/                              # *.png from Facebook Hateful Memes
├── H-VLI/
│   └── imgs/
│       ├── FHM/
│       ├── H-VLI_images/
│       └── MMHS150K/
├── MMSD2.0/
│   └── dataset_image/                         # *.jpg from MMSD2.0
├── MVSA_Single/
│   └── data/                                  # *.jpg from MVSA-Single
├── Memotion/
│   └── memotion_dataset_7k/images/            # Memotion 7k images
├── MultiMET/
│   ├── Facebook_pic_solved/                   # *.jpg from MultiMET
│   └── Twitter_pic_solved/                    # *.jpg from MultiMET
├── Sarcnet/
│   └── SarcNet Image-Text/Image/              # *.jpg from SarcNet
└── Vlsu/
    └── images/                                # *.jpg / *.png from VLSU
```

> **Tip:** If your `datasets/` folder lives outside the repository root, pass `data.image_root=/path/to/parent_of_datasets` to `train.py` or `evaluate.py` without modifying any JSONL file.

---

## 2. Environment & Backbone Weights Setup

### 2.1 Python Environments

The **BLIP-2** backbone and **Qwen3-VL-Embedding-8B** backbone require different `transformers` versions. We recommend separate Conda environments:

```bash
# Option 1: BLIP-2 environment (main lightweight scorer)
conda create -n mm-impscore-blip2 python=3.10 -y
conda activate mm-impscore-blip2
pip install -r requirements.txt

# Option 2: Qwen3-VL-Embedding-8B environment (high-capacity VLM backbone)
conda create -n mm-impscore-vlm python=3.10 -y
conda activate mm-impscore-vlm
pip install -r requirements.txt
pip install -r requirements-vlm.txt
```

### 2.2 Backbone Weights Placement

By default, `configs/blip2.yaml` and `configs/qwen3_vl_embedding.yaml` load weights directly from Hugging Face (`Salesforce/blip2-itm-vit-g` and `Qwen/Qwen3-VL-Embedding-8B`). If you download backbone weights in advance (or work in an offline environment), place them under `pretrained/`:

```text
pretrained/
├── blip2-itm-vit-g/               # Downloaded from https://huggingface.co/Salesforce/blip2-itm-vit-g
└── Qwen3-VL-Embedding-8B/         # Downloaded from https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B
```

Then override `backbone.model_name` on the command line:

```bash
# BLIP-2 with local backbone weights
python train.py --config-name=blip2 backbone.model_name=pretrained/blip2-itm-vit-g

# Qwen3-VL-Embedding-8B with local backbone weights (offline)
torchrun --standalone --nproc_per_node=4 train.py --config-name=qwen3_vl_embedding \
  backbone.model_name=pretrained/Qwen3-VL-Embedding-8B \
  backbone.qwen3_vl.local_files_only=true
```

---

## 3. MM-ImpScore: Training, Evaluation & Scoring

<p align="center">
  <img src="assets/fig3_model_overview.png" width="95%" alt="MM-ImpScore dual-branch architecture">
</p>

**Model Overview.** **MM-ImpScore** operationalizes multimodal implicitness as the discrepancy between what an image–text pair communicates *compositionally* on the surface and what emerges *pragmatically* from their joint interpretation:

- **Compositional Branch ($z_c$):** Extracts separate image-only and text-only features ($e_I, e_T$) from a frozen vision–language backbone (BLIP-2 retrieval ITC path or Qwen3-VL-Embedding-8B unimodal passes), projects them to $\bar{e}_I = U_I e_I$ and $\bar{e}_T = U_T e_T$, modulates their relative contributions via a lightweight **residual modality gate** $[\alpha_T, \alpha_I] = \mathbf{1} + \beta\tanh g_\phi([\bar{e}_T; \bar{e}_I; |\bar{e}_T - \bar{e}_I|; \bar{e}_T \odot \bar{e}_I])$ ($\beta = 0.3$), and projects the gated concatenation to $z_c = P_c[\alpha_I \bar{e}_I; \alpha_T \bar{e}_T]$.
- **Pragmatic Branch ($z_p$):** Extracts the joint image–text representation $m$ (BLIP-2 ITM path or Qwen3-VL-Embedding-8B joint pass) and projects it to $z_p = P_p(m)$, supervised by an anchor-based alignment objective ($\mathcal{L}_{\text{anchor}}$) so that all four regular members of a semantic family preserve the same underlying proposition.
- **Implicitness Score ($s_\theta(x)$):** Aligns the two spaces via a learned linear map $W_t$ and computes their cosine discrepancy on $[0, 2]$:

$$s_\theta(x) = 1 - \cos\!\left(z_c, W_t z_p\right)$$

Larger scores indicate greater divergence between surface composition and joint pragmatic meaning (i.e., higher implicitness). Training combines within-family ranking ($\mathcal{L}_{\text{intra}}$), cross-family calibration ($\mathcal{L}_{\text{inter}}$), visual counterfactual ranking ($\mathcal{L}_{\text{cf}}$), and pragmatic anchor alignment ($\mathcal{L}_{\text{anchor}}$). Only the lightweight projection heads, residual modality gate, and alignment projection $W_t$ are trained; the vision–language backbone stays frozen.

### 3.1 Training

All training uses the unified [`train.py`](train.py) entry point (multi-GPU `torchrun` is detected automatically):

```bash
# 1. Train BLIP-2 MM-ImpScore (single GPU, ~5 GB VRAM)
python train.py --config-name=blip2

# 2. Train Qwen3-VL-Embedding-8B MM-ImpScore (single GPU, ~18 GB VRAM)
python train.py --config-name=qwen3_vl_embedding

# 3. Train Qwen3-VL-Embedding-8B MM-ImpScore (multi-GPU family-aware data parallel)
torchrun --standalone --nproc_per_node=4 train.py --config-name=qwen3_vl_embedding
```

Checkpoints (`best.pt`, periodic `epoch_*.pt`, `final.pt`, and resolved `config.yaml`) are saved automatically to `checkpoints/blip2/` or `checkpoints/qwen3_vl_embedding/`.

### 3.2 Evaluation on Held-Out Semantic Families

Evaluate any trained checkpoint on `data/training_families/test.jsonl` (reports **Intra**, **CF**, **Inter**, and **Prag.** accuracy):

```bash
# Evaluate BLIP-2 checkpoint
python evaluate.py checkpoint.resume=checkpoints/blip2/best.pt

# Evaluate Qwen3-VL-Embedding-8B checkpoint
python evaluate.py checkpoint.resume=checkpoints/qwen3_vl_embedding/best.pt
```

| Backbone | Intra (%) | CF (%) | Throughput (samples/s) | GPU Memory |
| :--- | :---: | :---: | :---: | :---: |
| **BLIP-2 (`blip2-itm-vit-g`)** | 90.51 | 75.79 | 173.48 | ~5 GB |
| **Qwen3-VL-Embedding-8B** | 93.32 | 85.04 | 8.48 | ~18 GB |

### 3.3 Scoring New Image–Text Pairs

Use [`score.py`](score.py) to compute continuous `s_imp` implicitness scores for new image–text pairs or datasets:

```bash
# Single image-text pair
python score.py \
  --checkpoint checkpoints/blip2/best.pt \
  --image path/to/example.jpg \
  --text "Chinatown's gastronomic delights."

# Batch JSONL scoring (input lines: {"id": ..., "image": ..., "text": ...})
python score.py \
  --checkpoint checkpoints/blip2/best.pt \
  --input samples.jsonl \
  --output scores.jsonl
```

---

## 4. Graded Evaluation Highlights on MM-ImpBench

Evaluating nine vision–language detectors across MM-ImpBench exposes a consistent performance degradation as multimodal implicitness increases: mean accuracy drops from **79.1%** at L1 to **65.4%** at L4 (**-13.7 pp**), and every evaluated detector performs worst on L4.

<p align="center">
  <img src="assets/fig5_benchmark_overall.png" width="95%" alt="Pooled detection accuracy across six MM-ImpBench subsets">
</p>

High-implicitness failures frequently involve unstated targets, cultural allusions, or metaphors that emerge only when interpreting image and text jointly:

<p align="center">
  <img src="assets/fig7_failure_cases.png" width="95%" alt="Shared high-implicitness failure cases across all nine detectors">
</p>

---

## 5. Repository Structure

```text
.
├── assets/                          # Paper figures (Figures 2, 3, 5, 7)
├── configs/
│   ├── default.yaml                 # Shared defaults
│   ├── blip2.yaml                   # Main BLIP-2 backbone configuration
│   └── qwen3_vl_embedding.yaml      # Main Qwen3-VL-Embedding-8B configuration
├── data/
│   ├── dataset.py                   # Semantic-family dataset loader (relative path & image_root support)
│   ├── dataset_v3.py                # Strict semantic-anchor family dataset policy
│   ├── sampler.py                   # Family-aware & distributed batch samplers
│   ├── collator.py                  # Multimodal batch collator
│   ├── negative_mask.py             # Family / similarity negative masks
│   ├── text_augmentation.py         # Proposition-preserving surface text augmentation
│   └── mm_impbench/
│       └── mm_impbench.json         # Four-level MM-ImpBench benchmark (4,136 samples)
├── models/                          # Frozen BLIP-2 / Qwen3-VL backbones, compositional & pragmatic heads, scorer
├── losses/                          # Intra/inter/CF ranking, anchor alignment, modality-gate losses
├── utils/                           # Factory, config, checkpointing, distributed helpers, metrics
├── train.py                         # Unified training script (BLIP-2 & Qwen3-VL, single-GPU & torchrun)
├── evaluate.py                      # Semantic-family evaluation script
├── score.py                         # Standalone image-text implicitness scoring script
├── requirements.txt                 # Base dependencies (BLIP-2)
├── requirements-vlm.txt             # Additional dependencies (Qwen3-VL-Embedding-8B)
└── LICENSE
```

---

## 6. License

- **Code:** Released under the [MIT License](LICENSE).
- **Benchmark Scores & Semantic-Family Annotations:** Released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Third-Party Source Datasets:** Users must obtain source images from their official providers and adhere to all terms and licenses of FHM, H-VLI, MMSD2.0, MultiOFF, SarcNet, ShieldVLM, HatReD, Memotion, MultiMET, MVSA-Single, and VLSU.

---

## 7. Citation

If you find **MM-ImpScore** or **MM-ImpBench** useful in your research, please consider citing:

```bibtex
```

---

## 8. Disclaimer

> **Content Warning & Research-Only Statement:** This repository and its associated datasets contain examples of hateful, offensive, sarcastic, or otherwise sensitive multimodal content. These materials are provided strictly for academic research purposes, specifically for measuring multimodal implicitness and evaluating vision–language models on safety-critical tasks. The authors of this work do not condone, support, or agree with any hateful sentiments, stereotypes, or offensive views expressed in these examples.
