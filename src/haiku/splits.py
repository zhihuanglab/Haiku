"""Shared sample filtering/split logic reused across notebooks."""

import json
import os

import numpy as np
import pandas as pd

from .constants import HaikuPaths


def _read_lines(path):
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def build_exclude_ids(paths=None):
    paths = paths or HaikuPaths()
    exclude_ids = set(_read_lines(paths.excluded_regions_txt))

    holdout_list = set(pd.read_csv(paths.holdout_csv)["ACQUISITION_ID"].tolist())
    image_skip_list = set(_read_lines(paths.image_skip_txt))
    test_ids = set(_read_lines(paths.test_regions_txt))
    liver_cancer = set(pd.read_csv(paths.liver_cancer_csv)["ACQUISITION_ID"].tolist())
    overlap_new = set(json.load(open(paths.overlap_new_json)).keys())

    exclude_ids.update(holdout_list)
    exclude_ids.update(image_skip_list)
    exclude_ids.update(test_ids)
    exclude_ids.update(liver_cancer)
    exclude_ids.update(overlap_new)
    return exclude_ids


def get_whole_region_ids(paths=None):
    paths = paths or HaikuPaths()
    all_ids = sorted(os.listdir(paths.codex_root))
    exclude_ids = build_exclude_ids(paths)
    return [rid for rid in all_ids if rid not in exclude_ids], all_ids


def get_paired_region_ids(paths=None):
    paths = paths or HaikuPaths()
    sample_dict = json.load(open(paths.paired_json))
    exclude_ids = build_exclude_ids(paths)
    return sorted([rid for rid in sample_dict.keys() if rid not in exclude_ids]), sample_dict


def patient_disjoint_pool(region_label, ref_ids, patient_disjoint_txt):
    """Indices of the patches used for evaluation in the manuscript.

    region_label: per-patch index into ref_ids (the sorted test regions the embeddings
    were computed on). patient_disjoint_txt: one region per line, the test regions whose
    patients do not appear in the training set (336 regions, 42,340 patches).
    """
    labels = np.asarray(region_label).reshape(-1).astype(int)
    if labels.max() + 1 != len(ref_ids):
        raise ValueError(f"embeddings cover {labels.max() + 1} regions but ref_ids has {len(ref_ids)}")
    keep = set(_read_lines(patient_disjoint_txt))
    return np.flatnonzero(np.isin(labels, [i for i, r in enumerate(ref_ids) if r in keep]))
