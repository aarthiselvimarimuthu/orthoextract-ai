"""Accuracy assessment against reference data.

* Pixel level: precision, recall, F1 and IoU of a binary mask.
* Object level: one-to-one matching of predicted and reference instances at an
  IoU threshold (default 0.5, the SpaceNet convention) -> object precision /
  recall / F1 and mean IoU of matches.
* Line level (centerlines): buffer-based completeness / correctness / quality
  (Wiedemann et al., 1998).

Report these numbers only for areas where you have reference data; they say
nothing about imagery the model has not been tested on.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def pixel_metrics(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray | None = None) -> dict:
    pred = pred.astype(bool)
    truth = truth.astype(bool)
    if valid is not None:
        pred = pred & valid
        truth = truth & valid
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "iou": iou}


def object_metrics(pred_labels: np.ndarray, truth_labels: np.ndarray, iou_threshold: float = 0.5) -> dict:
    """Greedy one-to-one matching of labelled instances by IoU."""
    pred_labels = pred_labels.astype(np.int64)
    truth_labels = truth_labels.astype(np.int64)
    n_pred = int(len(np.unique(pred_labels[pred_labels > 0])))
    n_true = int(len(np.unique(truth_labels[truth_labels > 0])))
    if n_pred == 0 or n_true == 0:
        return {"n_pred": n_pred, "n_true": n_true, "tp": 0, "fp": n_pred, "fn": n_true,
                "precision": 0.0, "recall": 0.0, "f1": 0.0, "mean_iou_matched": 0.0}
    both = (pred_labels > 0) & (truth_labels > 0)
    pairs, inter = np.unique(np.stack([pred_labels[both], truth_labels[both]]), axis=1, return_counts=True)
    area_p = dict(zip(*np.unique(pred_labels[pred_labels > 0], return_counts=True)))
    area_t = dict(zip(*np.unique(truth_labels[truth_labels > 0], return_counts=True)))
    cand = []
    for (p, t), i in zip(pairs.T, inter):
        iou = i / (area_p[p] + area_t[t] - i)
        if iou >= iou_threshold:
            cand.append((iou, p, t))
    cand.sort(reverse=True)
    used_p, used_t, ious = set(), set(), []
    for iou, p, t in cand:
        if p in used_p or t in used_t:
            continue
        used_p.add(p)
        used_t.add(t)
        ious.append(iou)
    tp = len(ious)
    fp, fn = n_pred - tp, n_true - tp
    precision = tp / n_pred
    recall = tp / n_true
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n_pred": n_pred, "n_true": n_true, "tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1, "mean_iou_matched": float(np.mean(ious)) if ious else 0.0}


def labels_from_mask(mask: np.ndarray) -> np.ndarray:
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3), bool))
    return lab


def line_metrics(pred_lines: list, truth_lines: list, buffer_m: float) -> dict:
    """Completeness / correctness / quality of centerlines with a tolerance buffer.

    Geometries must be in a metric CRS.
    """
    from shapely.ops import unary_union

    pred = unary_union(pred_lines) if pred_lines else None
    truth = unary_union(truth_lines) if truth_lines else None
    if pred is None or truth is None or pred.is_empty or truth.is_empty:
        return {"completeness": 0.0, "correctness": 0.0, "quality": 0.0,
                "pred_length": float(pred.length) if pred else 0.0,
                "truth_length": float(truth.length) if truth else 0.0}
    matched_truth = truth.intersection(pred.buffer(buffer_m)).length
    matched_pred = pred.intersection(truth.buffer(buffer_m)).length
    completeness = matched_truth / truth.length
    correctness = matched_pred / pred.length
    unmatched_truth = truth.length - matched_truth
    quality = matched_pred / (pred.length + unmatched_truth) if pred.length + unmatched_truth else 0.0
    return {"completeness": completeness, "correctness": correctness, "quality": quality,
            "pred_length": float(pred.length), "truth_length": float(truth.length), "buffer_m": buffer_m}
