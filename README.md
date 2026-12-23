<div align="center">

# Cross-Modal Semantic Retrieval with CLIP, SigLIP and Multilingual CLIP

**Search 1,000 images with a sentence, in English or Turkish, and find captions for any photo.**

[![Open main notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/denizzkantarr/cross-modal-retrieval/blob/main/notebooks/CENG596_A3_CLIP_Retrieval.ipynb)
[![Open search app in Colab](https://img.shields.io/badge/Colab-Search%20App-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/denizzkantarr/cross-modal-retrieval/blob/main/notebooks/CENG596_A3_Search_App.ipynb)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-5.x-FFD21E)
![Gradio](https://img.shields.io/badge/Gradio-app-F97316)
![License](https://img.shields.io/badge/code-MIT-green)

<img src="results/figures/demo_tr_0.png" width="90%" alt="Top-5 images for the Turkish query 'sahilde koşan bir köpek' (a dog running on the beach)">

<sub>Turkish query <i>"sahilde koşan bir köpek"</i> (a dog running on the beach) → top-5 images from the Flickr30k test gallery.</sub>

</div>

---

CENG 596 Multimodal AI · Project Assignment 3 · Çankaya University, MSc Computer Engineering · [Deniz Kantar](https://www.linkedin.com/in/deniz-kantar)

## Overview

A search engine that finds **images from text** and **text from images** on the Flickr30k 1K test split
(1,000 images, 5,000 captions). It accepts **English and Turkish** queries. Three pretrained dual-encoder models are compared:

| Model | Hugging Face id | Role |
|---|---|---|
| CLIP ViT-B/32 | `openai/clip-vit-base-patch32` | baseline (contrastive loss, 512-d) |
| SigLIP B/16-224 | `google/siglip-base-patch16-224` | comparison (sigmoid loss, 768-d) |
| Multilingual CLIP | `sentence-transformers/clip-ViT-B-32-multilingual-v1` | Turkish + English queries (text encoder distilled from CLIP; uses CLIP's image encoder) |

All inference runs locally (Colab T4 or a Mac). No hosted API is used. Cosine similarity, ranking and Recall@K are implemented
in the notebook, not taken from a search library. No fine-tuning: all models are used zero-shot.

## How it works

```mermaid
flowchart LR
    Q["Text query<br/>EN or TR"] --> TE["Text encoder<br/>CLIP / SigLIP / multilingual DistilBERT"]
    I["1,000 gallery images"] --> IE["Image encoder (ViT)<br/>encoded once, cached"]
    TE --> N1["L2 normalise"]
    IE --> N2["L2 normalise"]
    N1 --> S["Cosine similarity<br/>S = T · Iᵀ"]
    N2 --> S
    S --> R["Rank → top-K<br/>Recall@1/5/10"]
```

Both modalities are projected into one shared embedding space. The gallery is encoded once; a query costs one text
encoding plus one matrix product, so a search over 1,000 images takes a few milliseconds.
Multilingual CLIP is a student text encoder trained by **knowledge distillation** to reproduce CLIP's English text
embeddings for sentences in 50+ languages; CLIP's image encoder is unchanged, so the same image embeddings are reused.

## Results

Text → image and image → text retrieval, Recall@K (%), Flickr30k 1K test:

| Model | T→I R@1 | R@5 | R@10 | I→T R@1 | R@5 | R@10 | Query time (T4) | GPU memory |
|---|---|---|---|---|---|---|---|---|
| CLIP ViT-B/32 | 58.8 | 83.4 | 90.1 | 79.5 | 95.0 | 98.1 | 8.4 ms | 1.2 GB |
| SigLIP B/16 | **74.6** | **92.3** | **95.6** | **89.1** | **98.0** | **99.3** | 7.8 ms | 1.9 GB |

Turkish vs English queries (1,000 queries: the first caption per image, translated locally with `Helsinki-NLP/opus-mt-tc-big-en-tr`):

| Model | EN R@1 | EN R@10 | TR R@1 | TR R@10 |
|---|---|---|---|---|
| CLIP ViT-B/32 | 67.2 | 93.8 | 1.9 | 8.4 |
| SigLIP B/16 | 84.0 | 97.7 | 27.7 | 63.8 |
| Multilingual CLIP | 57.4 | 89.4 | **37.0** | **73.4** |

Minimal-pair test (one word changed; % of pairs where the original caption scores higher, 50% = chance):
objects 93.6 / 95.4, actions 85.8 / 86.1, colour 83.0 / 87.3, counting 70.9 / 82.6, **spatial 64.1 / 66.0** (CLIP / SigLIP).
The models know *what* is in an image much better than *where* things are.

<p align="center">
<img src="results/figures/recall_at_k_curve.png" width="48%" alt="Recall@K curves">
<img src="results/figures/expB3_minimal_pairs.png" width="48%" alt="Minimal-pair accuracy by category">
</p>

The full analysis (architecture figures, slices by query type and caption length, prompt templates, qualitative
successes and failures) is in [`report/CENG596_A3_Report.pdf`](report/CENG596_A3_Report.pdf).

## Repository layout

```
notebooks/
  CENG596_A3_CLIP_Retrieval.ipynb   main notebook: data, encoding, metrics, experiments A + B1–B5 (with outputs)
  CENG596_A3_Search_App.ipynb       interactive Gradio app (5 tabs, 3 models)
local_demo/                         the same app, offline on a Mac (Apple GPU / CPU)
results/                            CSV tables, JSON and figures produced by the main notebook
report/CENG596_A3_Report.pdf        written report
```

## How to run

**Colab (main notebook or app):** open the notebook in Colab, `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all`.
The main notebook takes about 10 minutes and writes `results.zip`. The app takes about 3 minutes and opens inline,
plus a temporary public `*.gradio.live` link.

**Local (macOS):** in `local_demo/`, run `./1_Kurulum.command` (Turkish instructions: [`local_demo/README_TR.md`](local_demo/README_TR.md)) once with internet access (creates a Python 3.11 venv with `uv`,
downloads the models and the dataset, pre-encodes the gallery), then `./2_Demoyu_Baslat.command`, which opens
`http://127.0.0.1:7860`. After setup no internet is needed. If macOS blocks the scripts:
`xattr -dr com.apple.quarantine .`

App tabs: 1 · text → image, 2 · image → text (upload or gallery), 3 · compare the three models, 4 · one-word test
(e.g. "left" vs "right"), 5 · t-SNE embedding map. For Turkish queries choose **Multilingual CLIP (TR+EN)**.

## Environment

Google Colab Free, NVIDIA Tesla T4 · Python 3.13 · PyTorch 2.14 · Transformers 5.24 · Datasets 5.0 · seed 42.
Dataset: [`nlphuji/flickr_1k_test_image_text_retrieval`](https://huggingface.co/datasets/nlphuji/flickr_1k_test_image_text_retrieval)
(Karpathy 1K test split of Flickr30k), downloaded automatically by the notebooks.

## References

- Radford et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. ICML.
- Zhai et al. (2023). Sigmoid Loss for Language Image Pre-Training. ICCV.
- Dosovitskiy et al. (2021). An Image is Worth 16x16 Words. ICLR.
- Reimers & Gurevych (2020). Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation. EMNLP.
- Young et al. (2014). From image descriptions to visual denotations. TACL.

## License

Code in this repository is released under the [MIT License](LICENSE). Pretrained models and the dataset keep their own
licences (SigLIP and Multilingual CLIP: Apache-2.0; CLIP: MIT code with OpenAI's model card terms; Flickr30k: research use).
Figures in `results/` show images from Flickr30k and are included for research and educational purposes only.
