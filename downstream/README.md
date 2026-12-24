# 📊 Downstream Analysis

Notebooks for evaluating Haiku embeddings on downstream tasks.

## 📚 Notebooks

| # | Notebook | Task |
|---|----------|------|
| 03 | `03_knn_retrieval.ipynb` | Nearest-neighbour patch annotation, macro F1 (Fig. 2g–i) |
| 04 | `04_zero_shot.ipynb` | Zero-shot classification with text prompts (Fig. 2k) |
| 05 | `05_retrieval.ipynb` | Cross-modal retrieval, Recall@K (Fig. 2d–f) |
| 06 | `06_biomarker_inference.ipynb` | Fusion retrieval + per-biomarker Pearson correlation (PCC) |
| 07 | `07_linear_probing.ipynb` | Linear probes on frozen embeddings: patch split (Fig. 3b) and slice split (Supplementary Fig. S12) |
| 08 | `08_mil_classification.ipynb` | MIL treatment-response classification (melanoma; CRC pooled over FOLFIRI/FOLFOX + bevacizumab), five encoders, nested CV with per-encoder HP selection |
| 09 | `09_mil_survival.ipynb` | MIL-Cox CRC survival, five encoders, nested CV with per-encoder HP selection, pooled C-index + Kaplan–Meier |
| 11 | `11_perturbation_tnbc_metadata_only.ipynb` | Counterfactual metadata perturbation (TNBC, one patient; descriptive) |
| 12 | `12_perturbation_lung_metadata_only.ipynb` | Counterfactual metadata perturbation (lung, one patient; descriptive) |
| 13 | `13_cohort_counterfactual_lung.ipynb` | Cohort-scale per-patient counterfactual (71 Deceased lung patients; patient-level tests, clustering, grade classifier) |

## 🎯 Evaluation Pool (03 – 07)

The precomputed embeddings cover 51,831 patches of 399 test regions, listed in
`TEST_REGIONS_TXT` (one region per line). As in the manuscript, notebooks 03–07
evaluate only the 42,340 patches of the 336 regions whose patients do not appear in
the training set, listed in `PATIENT_DISJOINT_TXT` and applied by
`haiku.splits.patient_disjoint_pool`.

Notebooks 03, 04, 05 and 07 use the functions in
[`src/haiku/patch_eval.py`](../src/haiku/patch_eval.py), which produced the published
values. Label rules: tissue type and tumor grade are mapped to the categories in the
manuscript (`CAT_MAP`), undefined labels are dropped, and tumor grade, T stage and
N stage are evaluated on patches of cancer regions only. ROSIE and GigaTIME are
compared through their saved predictions for the same patches; running those two
models is not part of this repository.

## 🔬 Biomarker Inference (06)

Uses **fusion retrieval** (H&E + metadata text embeddings) to predict
biomarker expression via weighted top-K nearest neighbors, scored with
per-biomarker Pearson correlation (PCC) against held-out CODEX ground truth.
All gallery patches from the query's own tissue core are excluded before ranking.
Compared against H&E-only and MUSK baselines.

## 🧪 Linear Probing & MIL (07 / 08 / 09)

Linear probes (07) run over frozen Haiku embeddings, with patch-level folds and
with whole slices held out. MIL classification
(08) and MIL survival (09) compare five frozen spatial-proteomics encoders
(Haiku(mIF) after the projection head, KRONOS, Eva, VirTues (official),
VirTues (ours)) on the same held-out acquisitions and marker channels; only the
attention-based MIL head is trained (manuscript Fig. 3d–l; Methods, "Slice-level
prediction using multiple-instance learning"):

- repeated nested cross-validation grouped by patient (5 repeats; outer 5-fold
  for classification, 3-fold for survival), with hyperparameters selected
  separately for each encoder by an inner 3-fold patient-grouped CV over the
  same 8-point grid (embedding dim × learning rate × instance ℓ<sub>2</sub>
  normalization);
- classification: out-of-fold predictions of all repeats are concatenated and
  AUROC / AUPRC computed once; the CRC task pools the FOLFIRI + bevacizumab and
  FOLFOX + bevacizumab cohorts (47 patients) with folds stratified on
  outcome × regimen;
- survival: each acquisition's out-of-fold risk is averaged over repeats and
  one Harrell C-index computed; Kaplan–Meier curves split patients at the median
  pooled risk (log-rank test);
- 95% CIs are patient-clustered bootstrap percentile intervals and P values
  two-sided paired patient-clustered bootstrap tests against Haiku (B = 2,000).

Set `RUN_TRAINING = True` in the config cell to rerun the nested CV; otherwise
the notebooks recompute all statistics and plots from the out-of-fold
predictions of an earlier run in `downstream/mil_outputs/` (not part of this repository).

## 🧬 Counterfactual Perturbation (11 / 12)

Metadata-only in-silico perturbation: disease-level text is counterfactually
edited while fixing tissue morphology, and fusion retrieval recovers the
shifted niche. The query patches of one patient are not independent replicates, so
the per-cluster biomarker shifts are reported descriptively, without a hypothesis
test. The T- and N-stage composition of the retrieved patches is compared with a
two-sided Mann–Whitney U test with Benjamini–Hochberg correction.

## 👥 Cohort-Scale Counterfactual (13)

Repeats the notebook-12 Deceased → Alive survival edit independently for every
lung cancer patient recorded as Deceased (n = 71; manuscript Fig. 6e–h,
Supplementary Fig. S8, Methods "Population-scale per-patient counterfactual
inference"). Each patient keeps their own record; the edit sets the status to
Alive and multiplies their own survival duration by 2.4 (the 25 → 60 months
ratio of the single-patient edit). Retrieval settings match notebook 12
(`w_he = 0.6`, top-50, full atlas). Each patient is reduced to one shift per
marker (θ<sub>p,m</sub>, the score-weighted change in marker prevalence among
retrieved mIF neighbours, averaged over that patient's patches), and all
inference is at the patient level:

- one-sample two-sided Wilcoxon signed-rank test across patients per marker,
  BH q values over the 53 testable channels, paired d<sub>z</sub>, patient
  bootstrap 95% CI (B = 2,000);
- average-linkage / correlation-distance clustering of the standardized shift
  vectors;
- grade 3 vs grade 2 ℓ<sub>1</sub>-logistic regression under nested CV (outer
  stratified 5-fold, inner stratified 3-fold over C), pooled out-of-fold AUROC
  with a 2,000-permutation P. The grade field is removed from both captions for
  this analysis (AUROC 0.722, Fig. 6g,h); the run with grade kept (0.815) is a
  reference.

The logic lives in [`cohort/`](cohort/) (`cohort_counterfactual.py`,
`cohort_stats.py`, `cohort_plots.py`); outputs (effect matrix, per-marker
table, coefficients, figures) are written to `downstream/cohort_outputs/`.
Inputs, set in the notebook's config cell (or the environment variables of
the same name): `EMBEDDINGS_DIR` (precomputed `he_embedding.pt`,
`codex_embedding.pt`, `region_label.pt`, `region_id_mapping.json`),
`PATCH_LABELS_NPZ` (per-patch binary marker positivity, rows aligned with the
embeddings; `cohort.cohort_counterfactual.build_label_matrix` builds it from the
per-patch label JSONs) and `METADATA_DIR` (region metadata CSVs). Captions are
encoded with `Haiku.from_pretrained("zhihuanglab/Haiku")`. The whole cohort runs
in under a minute on one GPU.

> These inputs are derived from the held-out paired atlas, which is not part of
> `zhihuanglab/Haiku-demo-data`; the notebook therefore cannot be re-run from the
> public demo data alone. The executed notebook keeps its outputs so the
> results can be inspected without the data.

## ⚙️ Requirements

These notebooks require precomputed Haiku embeddings, one row per patch, saved as
`he_embedding.pt`, `codex_embedding.pt`, `text_embedding.pt` and `region_label.pt`
(index of each patch's region in the sorted region list). The baselines use the files
named in each notebook. The held-out paired atlas behind them is not public. The
slice folds of notebook 07 match the published ones with scikit-learn 1.5.2.
