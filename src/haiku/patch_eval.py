"""Patch-level evaluation used for Figures 2 and 3b and Supplementary Figure S12.

These are the functions that produced the published values: exact-patch retrieval,
nearest-neighbour annotation, the ROSIE / GigaTIME comparisons and the label rules.
"""

import json
import os
import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .splits import _read_lines, patient_disjoint_pool

DROP = {'nan', 'unknown', '-', '', 'none', '*'}
CAT_MAP = {
    'type': {'normal': 'Normal', 'nat': 'Normal', 'at': 'Normal',
             'hyperplasia': 'Benign/Precancerous',
             'malignant': 'Primary Tumor', 'tumor primary': 'Primary Tumor',
             'metastasis': 'Metastatic Tumor'},
    'grade': {'1': 'G1', '1--2': 'G1', 'g1': 'G1', '2': 'G2', '2--3': 'G2', 'g2': 'G2',
              '3': 'G3', 'g3': 'G3'},
}
CANCER = ('Primary Tumor', 'Metastatic Tumor')


# ---------------------------------------------------------------- pool and labels
def load_pool(embeddings_dir, test_regions_txt, patient_disjoint_txt):
    """Return (ref_ids, region_label, pool): pool indexes the 42,340 evaluated patches."""
    ref_ids = sorted(_read_lines(test_regions_txt))
    region_label = torch.load(os.path.join(embeddings_dir, 'region_label.pt'),
                              map_location='cpu').reshape(-1).numpy().astype(int)
    return ref_ids, region_label, patient_disjoint_pool(region_label, ref_ids, patient_disjoint_txt)


def load_region_features(ref_ids, metadata_dir):
    """Read each region's metadata table once: {region: {feature: value}}."""
    out = {}
    for region in ref_ids:
        for name in (region, region.split('_')[0]):
            path = os.path.join(metadata_dir, f'{name}.metadata.csv')
            if os.path.exists(path):
                d = pd.read_csv(path)
                out[region] = dict(zip(d['FEATURE_NAME'].astype(str).str.strip(),
                                       d['FEATURE_VALUE'].astype(str).str.strip()))
                break
    return out


def split_tnm(s):
    m = re.match(r'^(T[0-9A-Za-z]+)(N[0-9A-Za-z]+)(M[0-9A-Za-z]+)$', s.replace(' ', ''))
    return m.groups() if m else (None, None, None)


def region_value(feat, task, merge_substages=False):
    """Label of one region, or None. T and N are parsed from the TNM string."""
    v = feat.get('tnm' if task in ('T', 'N') else task, '').strip()
    if v.lower() in DROP:
        return None
    if task in ('T', 'N'):
        v = split_tnm(v)[0 if task == 'T' else 1]
        if v and merge_substages:                      # T1a, T1b -> T1
            m = re.match(r'^([TN][0-9])', v)
            v = m.group(1) if m else v
        return v
    return CAT_MAP[task].get(v.lower(), v) if task in CAT_MAP else v


def task_labels(task, ref_ids, region_label, pool, region_feat, merge_substages=False):
    """(patch indices into the full embedding matrices, labels) within the pool.

    Tumor grade, T and N are evaluated on patches of cancer regions only."""
    value = {}
    for i, region in enumerate(ref_ids):
        feat = region_feat.get(region)
        if feat is None:
            continue
        if task in ('grade', 'T', 'N') and region_value(feat, 'type') not in CANCER:
            continue
        v = region_value(feat, task, merge_substages)
        if v:
            value[i] = v
    ids = np.array([p for p in pool if region_label[p] in value])
    return ids, np.array([value[region_label[p]] for p in ids])


# ---------------------------------------------------------------- retrieval
def _device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


@torch.no_grad()
def topk_indices(query, gallery, k, batch_size=512):
    q = F.normalize(query.float(), dim=1).to(_device())
    g = F.normalize(gallery.float(), dim=1).to(_device())
    return torch.cat([torch.topk(q[s:s + batch_size] @ g.T, k, dim=1).indices.cpu()
                      for s in range(0, len(q), batch_size)])


def retrieval_exact(query, gallery, top_ks=(1, 5, 10, 20, 50)):
    """Recall@K when query i has exactly one relevant item, gallery patch i."""
    assert len(query) == len(gallery)
    hit = topk_indices(query, gallery, max(top_ks)) == torch.arange(len(query)).unsqueeze(1)
    return {f'R@{k}': int(hit[:, :k].any(1).sum()) / len(query) for k in top_ks}


# ---------------------------------------------------------------- nearest-neighbour annotation
def _f1_macro(pred, true, classes):
    f1s = []
    for c in classes:
        tp = ((pred == c) & (true == c)).sum()
        fp = ((pred == c) & (true != c)).sum()
        fn = ((pred != c) & (true == c)).sum()
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec = tp / (tp + fn) if tp + fn > 0 else 0.0
        if (true == c).sum() > 0:
            f1s.append(2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0)
    return float(np.mean(f1s))


def knn_classify(query, gallery, labels, top_ks=(1, 5, 10)):
    """Majority vote over the top-K gallery patches; paired patches share one label."""
    classes, y = np.unique(labels, return_inverse=True)
    top = torch.as_tensor(y)[topk_indices(query, gallery, max(top_ks))]
    out = {}
    for k in top_ks:
        pred = F.one_hot(top[:, :k], len(classes)).sum(1).argmax(1).numpy()
        out[f'F1_macro@{k}'] = _f1_macro(pred, y, range(len(classes)))
        out[f'accuracy@{k}'] = float((pred == y).mean())
    return out


def random_baseline_knn(labels, top_ks=(1, 5, 10), n_boot=5, seed=0):
    """Labels of randomly drawn gallery patches, averaged over n_boot draws."""
    rng = np.random.default_rng(seed)
    classes, y = np.unique(labels, return_inverse=True)
    out = {}
    for _ in range(n_boot):
        drawn = torch.as_tensor(y[rng.integers(0, len(y), size=(len(y), max(top_ks)))])
        for k in top_ks:
            pred = F.one_hot(drawn[:, :k], len(classes)).sum(1).argmax(1).numpy()
            out.setdefault(f'F1_macro@{k}', []).append(_f1_macro(pred, y, range(len(classes))))
            out.setdefault(f'accuracy@{k}', []).append(float((pred == y).mean()))
    return {k: float(np.mean(v)) for k, v in out.items()}


# ---------------------------------------------------------------- ROSIE / GigaTIME
PREDICTOR_ALIAS = {
    'GigaTIME': {'PD-1': 'PD1', 'PD-L1': 'PDL1', 'T-bet': 'Tbet', 'CD3': 'CD3e',
                 'CK': 'PanCK', 'PHH3-B': 'HistoneH3p'},
    'ROSIE': {'Keratin8/18': 'Keratin8_18'},
}
PREDICTOR_DROP = {'GigaTIME': {'TRITC', 'Cy5', 'Actin-D', 'Caspase3-D', 'Transgelin'}, 'ROSIE': set()}


def load_predictor(model, prediction_dir, expression, markers, pool):
    """(predicted, measured) z-scored marker matrices on the shared markers.

    prediction_dir holds `pred_markers.pt` (patches x channels, same patch order as the
    embeddings) and `meta.json` with the channel names. `expression` is the measured patch
    x marker matrix with -1 for markers that were not acquired."""
    norm = lambda s: re.sub(r'[^a-z0-9]', '', str(s).lower())
    chosen = ((expression != -1).float().mean(0) > 0.8).nonzero(as_tuple=True)[0].tolist()
    lookup = {norm(markers[i]): j for j, i in enumerate(chosen)}
    Y = expression[:, chosen].float().clone()
    for j in range(Y.shape[1]):
        m = Y[:, j] != -1
        v = Y[m, j]
        Y[m, j] = (v - v.mean()) / v.std().clamp(min=1e-6)
        Y[~m, j] = 0.0
    meta = json.load(open(os.path.join(prediction_dir, 'meta.json')))
    names = meta['channels'] if model == 'GigaTIME' else meta['channels_assumed']
    pairs = [(c, lookup[norm(PREDICTOR_ALIAS[model].get(n, n))]) for c, n in enumerate(names)
             if n not in PREDICTOR_DROP[model] and norm(PREDICTOR_ALIAS[model].get(n, n)) in lookup]
    P = torch.load(os.path.join(prediction_dir, 'pred_markers.pt'), map_location='cpu').float()
    out = []
    for M in (P[:, [c for c, _ in pairs]], Y[:, [j for _, j in pairs]]):
        ref = M[pool]
        out.append((M - ref.mean(0)) / ref.std(0).clamp(min=1e-6))
    return out
