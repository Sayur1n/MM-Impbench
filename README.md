# MM-ImpBench: Measuring Multimodal Implicitness for Graded Evaluation of Vision–Language Models

Official implementation and benchmark release for **"MM-ImpBench: Measuring Multimodal Implicitness for Graded Evaluation of Vision–Language Models"**.

> **Overview:** Vision–language models (VLMs) perform strongly across many multimodal tasks, yet their ability to recover *implied* meaning remains fragile in safety-critical settings such as coded hate speech, sarcasm, and implicit toxicity. We treat multimodal implicitness as a **continuous, task-independent property** and introduce:
> - **MM-ImpScore**: a reference-free metric measuring the discrepancy between an image–text pair's *surface compositional meaning* and its *joint pragmatic meaning*, trained on controlled **semantic families** (8,000 families; 33,478 accepted members) with both **BLIP-2** and **Qwen3-VL-Embedding-8B** backbones.
> - **MM-ImpBench**: a graded benchmark of **4,136** image–text pairs spanning six datasets across hate speech, offensive content, sarcasm, and multimodal safety, stratified into four implicitness levels (**L1–L4**).

---

## News

- 🎉 **Our paper has been accepted by ICLR 2027!**
- Released **MM-ImpBench** (`data/mm_impbench/mm_impbench.json`), the **training_families** corpus package, and unified training/evaluation/scoring code for **BLIP-2** and **Qwen3-VL-Embedding-8B**.

---

## 1. Datasets & Benchmark Preparation

### 1.1 MM-ImpBench: Four-Level Graded Benchmark

To respect third-party dataset licenses, **we do not redistribute original images or raw source datasets**. Instead, [`data/mm_impbench/mm_impbench.json`](data/mm_impbench/mm_impbench.json) provides each sample's `(dataset, split, id, label, s_imp, level)` across four implicitness levels (`L1–L4`, cutoffs `0.80 / 1.15 / 1.50` on `[0, 2]`):

| Source Dataset | Domain | Split | Total | L1 `[0.00, 0.80)` | L2 `[0.80, 1.15)` | L3 `[1.15, 1.50)` | L4 `[1.50, 2.00]` | Official Source |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FHM** | Hateful Memes | `test` | 1,000 | 60 (6.0%) | 225 (22.5%) | 483 (48.3%) | 232 (23.2%) | [Kaggle](https://www.kaggle.com/datasets/parthchokhra/facebook-hateful-meme-dataset) / [DrivenData](https://github.com/drivendataorg/hateful-memes) |
| **H-VLI** | Multimodal Hate | `test` | 1,178 | 98 (8.3%) | 204 (17.3%) | 440 (37.4%) | 436 (37.0%) | [GitHub (Sayur1n/H-VLI)](https://github.com/Sayur1n/H-VLI) |
| **MMSD2.0** | Sarcasm | `test` | 500 | 83 (16.6%) | 121 (24.2%) | 166 (33.2%) | 130 (26.0%) | [GitHub (JoeYing1019/MMSD2.0)](https://github.com/JoeYing1019/MMSD2.0) |
| **MultiOFF** | Offensive Memes | `train` | 444 | 12 (2.7%) | 98 (22.1%) | 212 (47.7%) | 122 (27.5%) | [GitHub (MultiOFF)](https://github.com/bharathichezhiyan/Multimodal-Meme-Classification-Identifying-Offensive-Content-in-Image-and-Text) |
| **SarcNet** | Sarcasm (EN) | `val+test` | 514 | 71 (13.8%) | 113 (22.0%) | 182 (35.4%) | 148 (28.8%) | [GitHub (yuetanbupt/SarcNet)](https://github.com/yuetanbupt/SarcNet) |
| **ShieldVLM** | Multimodal Safety | `test` | 500 | 171 (34.2%) | 192 (38.4%) | 109 (21.8%) | 28 (5.6%) | [GitHub](https://github.com/thu-coai/ShieldVLM) / [Hugging Face](https://huggingface.co/datasets/thu-coai/ShieldVLM) |
| **Pooled** | — | — | **4,136** | **495 (12.0%)** | **953 (23.0%)** | **1,592 (38.5%)** | **1,096 (26.5%)** | — |

#### Download & Alignment Guide

Download each benchmark source dataset from the official links above and align samples by `id`:

- **FHM (`test`):** Download from Kaggle or DrivenData; match `id` to the `id` field in the test JSONL (`data/img/{id}.png`).
- **H-VLI (`test`):** Download annotations and images (FHM, MMHS150K, H-VLI) following [Sayur1n/H-VLI](https://github.com/Sayur1n/H-VLI); match `id` to keys in `data/test_set.json`.
- **MMSD2.0 (`test`):** Download from [JoeYing1019/MMSD2.0](https://github.com/JoeYing1019/MMSD2.0); match `id` to `image_id` in `text_json_final/test.json` (`dataset_image/{id}.jpg`).
- **MultiOFF (`train`):** Download from [MultiOFF](https://github.com/bharathichezhiyan/Multimodal-Meme-Classification-Identifying-Offensive-Content-in-Image-and-Text); match `id` to `image_name` in `Split Dataset/Training_meme_dataset.csv` (`Labelled Images/{id}`).
- **SarcNet (`val+test`):** Download from [yuetanbupt/SarcNet](https://github.com/yuetanbupt/SarcNet); `id` uses `val_<row_idx>` / `test_<row_idx>` matching 0-based English rows in `SarcNetVal.csv` and `SarcNetTest.csv` (`SarcNet Image-Text/Image/`).
- **ShieldVLM (`test`):** Download from [thu-coai/ShieldVLM](https://huggingface.co/datasets/thu-coai/ShieldVLM); match `id` to the `id` field in `test/statement.json`.

Example entry in `data/mm_impbench/mm_impbench.json`:

```json
{"dataset": "FHM", "split": "test", "id": "10234", "label": 1, "s_imp": 1.604033, "level": "L4"}
```

---

### 1.2 Training Corpus: Semantic Families (`training_families`)

Each semantic family fixes a pragmatic proposition while varying communicative directness (**Explicit `E` vs. Implicit `I`**) and image dependence (**Image-Independent `ID` vs. Image-Dependent `D`**), paired with optional visual counterfactuals.

<p align="center">
  <img src="assets/fig2_semantic_family.png" width="95%" alt="Semantic family construction and training-corpus statistics">
</p>

#### Step A: Download `training_families.zip`

- **Google Drive:** [Download `training_families.zip`](https://drive.google.com/file/d/1YOM0aMjLUY10fRIeX7kZLge8IHMZMvqF/view?usp=drive_link)

Extract directly into `data/`:

```text
data/
└── training_families/
    ├── train.jsonl              # 5,563 families
    ├── val.jsonl                # 1,211 families
    ├── test.jsonl               # 1,226 families
    └── counterfactual_images/   # 1,162 visual counterfactual images
```

#### Step B: Download Third-Party Source Images

`training_families` references source images from eight public datasets via relative paths under `datasets/`:

| Dataset | Families (I / E) | Official Source |
| :--- | :---: | :--- |
| **FHM** (+ HatReD) | 1,687 (1,457 / 230) | [FHM (Kaggle)](https://www.kaggle.com/datasets/parthchokhra/facebook-hateful-meme-dataset) · [HatReD (GitHub)](https://github.com/Social-AI-Studio/HatRed) |
| **H-VLI** | 1,406 (1,406 / 0) | [GitHub (Sayur1n/H-VLI)](https://github.com/Sayur1n/H-VLI) |
| **MMSD2.0** | 1,610 (1,275 / 335) | [GitHub (JoeYing1019/MMSD2.0)](https://github.com/JoeYing1019/MMSD2.0) |
| **Memotion** | 1,331 (1,141 / 190) | [Kaggle (Memotion 7k)](https://www.kaggle.com/datasets/williamscott701/memotion-dataset-7k) / [SemEval-2020 Task 8](https://competitions.codalab.org/competitions/20629) |
| **MultiMET** | 888 (888 / 0) | [GitHub (dutir-ysq/MultiMET)](https://github.com/dutir-ysq/MultiMET) |
| **MVSA-Single** | 570 (207 / 363) | [Hugging Face Mirror](https://huggingface.co/datasets/Manith/MVSA) |
| **SarcNet** | 351 (118 / 233) | [GitHub (yuetanbupt/SarcNet)](https://github.com/yuetanbupt/SarcNet) |
| **VLSU** | 157 (135 / 22) | [GitHub (apple/ml-vlsu)](https://github.com/apple/ml-vlsu) |

Place the downloaded source images under `datasets/` at the repository root (or pass `data.image_root=/path/to/parent_of_datasets`):

```text
datasets/
├── FHM/data/img/
├── H-VLI/imgs/{FHM, H-VLI_images, MMHS150K}/
├── MMSD2.0/dataset_image/
├── MVSA_Single/data/
├── Memotion/memotion_dataset_7k/images/
├── MultiMET/{Facebook_pic_solved, Twitter_pic_solved}/
├── Sarcnet/SarcNet Image-Text/Image/
└── Vlsu/images/
```

---

## 2. Environment & Backbone Setup

```bash
# BLIP-2 environment
conda create -n mm-impscore-blip2 python=3.10 -y && conda activate mm-impscore-blip2
pip install -r requirements.txt

# Qwen3-VL-Embedding-8B environment
conda create -n mm-impscore-vlm python=3.10 -y && conda activate mm-impscore-vlm
pip install -r requirements.txt && pip install -r requirements-vlm.txt
```

Backbones (`Salesforce/blip2-itm-vit-g` and `Qwen/Qwen3-VL-Embedding-8B`) are loaded from Hugging Face by default. For offline use, place weights under `pretrained/` (`pretrained/blip2-itm-vit-g/` or `pretrained/Qwen3-VL-Embedding-8B/`) and override `backbone.model_name` (plus `backbone.qwen3_vl.local_files_only=true` for Qwen3-VL).

---

## 3. MM-ImpScore: Training, Evaluation & Scoring

<p align="center">
  <img src="assets/fig3_model_overview.png" width="95%" alt="MM-ImpScore dual-branch architecture">
</p>

**MM-ImpScore** adopts a frozen-backbone dual-branch architecture: a **compositional branch** fuses separate image-only and text-only features via a lightweight residual modality gate into $z_c$, while a **pragmatic branch** projects the joint image–text representation into $z_p$ under anchor-based pragmatic alignment. The implicitness score is the cosine discrepancy $s_\theta(x) = 1 - \cos(z_c, W_t z_p) \in [0, 2]$, trained with family-based ranking and anchor alignment while keeping the backbone frozen.

### Training (`train.py`)

```bash
# BLIP-2 (single GPU, ~5 GB VRAM)
python train.py --config-name=blip2

# Qwen3-VL-Embedding-8B (single GPU, ~18 GB VRAM)
python train.py --config-name=qwen3_vl_embedding

# Qwen3-VL-Embedding-8B (multi-GPU via torchrun)
torchrun --standalone --nproc_per_node=4 train.py --config-name=qwen3_vl_embedding
```

### Evaluation (`evaluate.py`)

```bash
python evaluate.py checkpoint.resume=checkpoints/blip2/best.pt
python evaluate.py checkpoint.resume=checkpoints/qwen3_vl_embedding/best.pt
```

| Backbone | Intra (%) | CF (%) | Throughput (samples/s) | GPU Memory |
| :--- | :---: | :---: | :---: | :---: |
| **BLIP-2 (`blip2-itm-vit-g`)** | 90.51 | 75.79 | 173.48 | ~5 GB |
| **Qwen3-VL-Embedding-8B** | 93.32 | 85.04 | 8.48 | ~18 GB |

### Scoring (`score.py`)

```bash
# Single image-text pair
python score.py --checkpoint checkpoints/blip2/best.pt --image path/to/img.jpg --text "Chinatown's gastronomic delights."

# Batch JSONL ({"id": ..., "image": ..., "text": ...})
python score.py --checkpoint checkpoints/blip2/best.pt --input samples.jsonl --output scores.jsonl
```

---

## 4. Graded Evaluation Highlights on MM-ImpBench

Across nine vision–language detectors on MM-ImpBench, mean accuracy drops from **79.1%** at L1 to **65.4%** at L4 (**-13.7 pp**), with every detector performing worst on L4.

<p align="center">
  <img src="assets/fig5_benchmark_overall.png" width="95%" alt="Pooled detection accuracy across six MM-ImpBench subsets">
</p>

<p align="center">
  <img src="assets/fig7_failure_cases.png" width="95%" alt="Shared high-implicitness failure cases across all nine detectors">
</p>

---

## 5. License & Disclaimer

- **License:** Code is released under the [MIT License](LICENSE); MM-ImpBench scores and semantic-family annotations are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Users must obtain third-party source datasets from their official providers and comply with each dataset's license and terms of use.
- **Disclaimer:** This repository and its associated datasets contain examples of hateful, offensive, sarcastic, or otherwise sensitive multimodal content. These materials are provided strictly for academic research purposes—specifically for measuring multimodal implicitness and evaluating vision–language models on safety-critical tasks. The authors do not condone, support, or agree with any hateful sentiments, stereotypes, or offensive views expressed in these examples.

---

## 6. Citation

```bibtex
@inproceedings{
anonymous2026mmimpbench,
title={{MM}-ImpBench: Measuring Multimodal Implicitness for Graded Evaluation of Vision--Language Models},
author={Anonymous},
booktitle={Submitted to The Fifteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=vO20LdmZxT},
note={under review}
}
```
