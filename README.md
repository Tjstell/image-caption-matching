# Image–Caption Matching with CLIP

**Multimodal retrieval using a shared embedding space and optimal bipartite assignment.**

---

## Overview

Given 100 images and a pool of 500 pre-written captions, this project finds the five captions that best describe each image — with the hard constraint that every caption is used exactly once across all images.

This is not a captioning task (we never generate new text). It is a **retrieval and assignment problem**: find the globally optimal matching between visual content and natural language descriptions.

---

## The Problem in Two Parts

**Part 1 — Semantic matching.** How do you measure how well a caption describes an image? You can't compare raw pixels to a string of text. The solution is to convert both into vectors in a shared semantic space, where proximity means meaning similarity.

**Part 2 — Constrained assignment.** A greedy approach — grab the top 5 captions per image — breaks the uniqueness constraint when multiple images prefer the same caption. The correct solution is a **bipartite matching** solved by the Hungarian algorithm.

---

## Approach

### Why CLIP?

The course baseline uses two separately-trained models: a CNN (VGG16 or ResNet50) for image features and a language model (RoBERTa) for text features. This approach has a fundamental limitation: **the two embedding spaces were never trained to align with each other**. Measuring distance between a VGG16 vector and a RoBERTa vector is like comparing GPS coordinates on two different map projections — the math works, but the results are semantically uncalibrated.

[CLIP (Contrastive Language–Image Pretraining)](https://openai.com/research/clip), released by OpenAI, solves this directly. It was trained on 400 million image–text pairs with a contrastive objective: pull matching pairs close together in a shared vector space, and push mismatched pairs apart. The result is a single 512-dimensional space where image embeddings and text embeddings can be directly compared via cosine similarity.

This makes CLIP purpose-built for this exact task.

### Why Cosine Similarity?

CLIP embeddings are L2-normalized onto a unit hypersphere, which means the cosine similarity between two vectors equals their dot product. This is both mathematically clean and computationally efficient — the entire 100×500 similarity matrix is a single matrix multiplication.

Cosine similarity is also the conventional choice for CLIP. Euclidean distance on a hypersphere distorts as vector magnitude approaches zero, making it less reliable.

### Why the Hungarian Algorithm?

The Hungarian algorithm solves the optimal bipartite matching problem in O(n³) time. We expand our 100 images into 500 image-slots (100 × 5), then find the minimum-cost perfect matching between the 500 slots and 500 captions, where cost = 1 − similarity. This guarantees a globally optimal assignment — no caption is assigned twice, and no better matching exists.

`scipy.optimize.linear_sum_assignment` provides a fast implementation that runs in under a second for this dataset size.

### Pipeline

```
Images (100)   → CLIP Vision Encoder  → (100 × 512) matrix
Captions (500) → CLIP Text Encoder    → (500 × 512) matrix
                                               ↓
                         Cosine Similarity  → (100 × 500) score matrix
                                               ↓
                    linear_sum_assignment  → Optimal 1-to-1 assignment
                                               ↓
                              JSON output  → {filename: [5 captions]}
```

---

## Requirements

```
torch
transformers
Pillow
scipy
numpy
```

Install with:

```bash
pip install torch transformers Pillow scipy numpy
```

---

## Usage

### Directory Structure

```
project/
├── images/               ← your 100 images
├── captions.json         ← list of 500 caption strings
├── image_caption_matching.ipynb
├── submission.json       ← generated output
└── README.md
```

### Run the Notebook

Open `image_caption_matching.ipynb` in Jupyter and run all cells. The final cell writes `submission.json` in the required format:

```json
{
  "2986374_384ced38c.jpg": [
    "<start> a dog running through a grassy field <end>",
    "<start> a golden retriever playing outdoors <end>",
    ...
  ]
}
```

### Expected Captions File Format

```json
[
  "<start> a dog running through a grassy field <end>",
  "<start> two children playing on a beach <end>",
  ...
]
```

---

## Results and Validation

The notebook includes built-in assertions to verify:

- All 500 captions are assigned exactly once (no duplicates)
- Every image receives exactly 5 captions
- The assignment math is consistent before any computation begins

Sample output is printed during the assignment step so you can do a quick sanity check that the top matches look semantically reasonable before saving.

---

## Model Options

The model is configurable in the `Configuration` cell:

| Model | Speed | Quality | Notes |
|-------|-------|---------|-------|
| `openai/clip-vit-base-patch32` | Fast | Good | Recommended for this task |
| `openai/clip-vit-large-patch14` | Slow | Better | Use if quality matters more than speed |

Both are available via HuggingFace and will be downloaded and cached on first run (~600 MB and ~1.7 GB respectively).

---

## Possible Extensions

**Fine-tuning.** If your image dataset has a specific domain focus (medical imagery, satellite photos, etc.), fine-tuning CLIP on in-domain data can substantially improve matching quality.

**Two-stage retrieval.** Use CLIP to retrieve the top-k candidates, then re-rank with a cross-encoder model (e.g., BLIP-2 or LLaVA) for higher precision. Cross-encoders are too slow to run over all 500 captions per image but work well as a re-ranker over a shortlist.

**Scalability with FAISS.** For datasets with millions of captions, brute-force cosine similarity over the full matrix becomes too slow. [FAISS](https://github.com/facebookresearch/faiss) supports approximate nearest-neighbor search over large embedding sets with sub-millisecond query times.

**Soft assignment.** The Sinkhorn–Knopp algorithm provides a differentiable alternative to the Hungarian algorithm for optimal transport problems, useful if you want to incorporate this step into an end-to-end trainable pipeline.

---

## Acknowledgments

- [OpenAI CLIP paper](https://arxiv.org/abs/2103.00020) — Radford et al., 2021
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/) — model loading and inference
- [SciPy linear_sum_assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html) — Hungarian algorithm implementation
