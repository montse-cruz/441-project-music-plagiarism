"""Metrics shared by training (validation) and evaluation (test)."""

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def best_f1_threshold(labels, scores):
    """Threshold that maximises F1. Only ever pick it on VALIDATION data."""
    candidates = np.unique(scores)
    f1s = [f1_score(labels, scores >= t, zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(f1s))])


def binary_metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    pred = scores >= threshold
    return dict(threshold=threshold,
                precision=precision_score(labels, pred, zero_division=0),
                recall=recall_score(labels, pred, zero_division=0),
                f1=f1_score(labels, pred, zero_division=0),
                accuracy=float((pred == labels).mean()),
                roc_auc=roc_auc_score(labels, scores) if len(set(labels)) > 1 else float('nan'))


def cv_threshold_predictions(labels, scores, folds=5, seed=0):
    """Yes/no predictions where each fold uses the F1-best threshold of the OTHER folds.
    Lets training-free methods report P/R/F1 without tuning on the data they are scored on."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    order = np.random.default_rng(seed).permutation(len(labels))
    pred = np.zeros(len(labels), dtype=bool)
    for fold in np.array_split(order, folds):
        rest = np.setdiff1d(order, fold)
        threshold = best_f1_threshold(labels[rest], scores[rest])
        pred[fold] = scores[fold] >= threshold
    return pred


def recall_at_k(score_matrix, true_index, k=10):
    """score_matrix[i, j] = similarity of query i to candidate j.
    Fraction of queries whose true candidate is ranked in the top k."""
    ranks = (-score_matrix).argsort(axis=1)[:, :k]
    return float(np.mean([t in row for t, row in zip(true_index, ranks)]))
