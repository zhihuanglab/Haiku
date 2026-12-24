# Example: Patch Visualization + Cross-Modal Retrieval

Demonstrates Haiku's data and cross-modal retrieval capabilities using preprocessed demo data from `dataset/`.

## Notebooks

### Patch Visualization

[`patch_visualization.ipynb`](patch_visualization.ipynb) visualizes preprocessed CODEX + H&E patches:
- Multi-channel biomarker views (DAPI, CD3e, CD8, PanCK, Ki67, CD20, etc.)
- RGB composite overlays (R=PanCK, G=CD3e, B=DAPI)

### Case Example: Embedding Inference + Retrieval

[`case_example.ipynb`](case_example.ipynb) runs the full Haiku pipeline:
1. Loads the pretrained Haiku model (mIF + H&E + Text encoders)
2. Extracts trimodal embeddings for 959 patches across 4 tissue regions
3. Computes Text-to-CODEX and H&E-to-CODEX retrieval with ground-truth comparison
4. Visualizes top-5 retrieved patches as multi-channel composites with similarity scores

`patch_visualization.ipynb` is saved with its outputs; `case_example.ipynb` is saved without outputs and needs a GPU to run. The demo data is de-identified: regions carry neutral names, and patient numbers, tissue IDs and dates are removed from the captions.

## Data

All data is loaded from `dataset/` — no external paths or downloads required (beyond the model checkpoint).
