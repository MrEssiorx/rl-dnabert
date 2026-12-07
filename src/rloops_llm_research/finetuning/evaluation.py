"""Nucleotide-level evaluation on the covered centers of genomic windows."""

from dataclasses import dataclass

import numpy as np

from ..intervals import overlap_bounds


def _checked_scores(scores):
    scores = np.asarray(scores)
    if not scores.size or not np.isfinite(scores).all():
        raise ValueError("Evaluation requires nonempty, finite scores")
    return scores


def _checked_binary(labels, scores):
    scores = _checked_scores(scores)
    labels = np.asarray(labels)
    if labels.shape != scores.shape:
        raise ValueError("Labels and scores must have the same shape")
    if labels.dtype != np.bool_ and not ((labels == 0) | (labels == 1)).all():
        raise ValueError("Nucleotide labels must be binary")
    return labels.astype(bool, copy=False), scores


def _ranked_counts(scores, positives, window_length=1):
    """Cumulate selected and positive bp at each distinct observed score."""
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    group_starts = np.flatnonzero(np.r_[True, sorted_scores[1:] != sorted_scores[:-1]])
    group_positives = np.add.reduceat(positives[order], group_starts, dtype=np.int64)
    selected = np.r_[group_starts[1:], scores.size] * window_length
    return sorted_scores[group_starts], np.cumsum(group_positives), selected


def _average_precision(true_positive, selected):
    total_positive = int(true_positive[-1])
    if total_positive == 0:
        return 0.0
    positive_increase = np.diff(true_positive, prepend=0)
    return float(np.dot(positive_increase, true_positive / selected) / total_positive)


def average_precision(labels, scores):
    """Average precision with all observations of a tied score grouped together."""
    labels, scores = _checked_binary(labels, scores)
    _, true_positive, selected = _ranked_counts(scores.ravel(), labels.ravel())
    return _average_precision(true_positive, selected)


def _at_threshold(scores, true_positive, selected, threshold):
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    number_selected = int(np.count_nonzero(scores >= threshold))
    if not number_selected:
        return 0, 0
    index = number_selected - 1
    return int(true_positive[index]), int(selected[index])


def _metrics(scores, true_positive, selected, threshold, include_roc_auc):
    positives = int(true_positive[-1])
    total = int(selected[-1])
    tp, predicted = _at_threshold(scores, true_positive, selected, threshold)
    result = {
        "average_precision": _average_precision(true_positive, selected),
        "positive_fraction": positives / total,
        "precision": tp / predicted if predicted else 0.0,
        "recall": tp / positives if positives else 0.0,
        "f1": 2 * tp / (predicted + positives) if predicted + positives else 0.0,
        "predicted_positive_fraction": predicted / total,
    }
    if include_roc_auc:
        negatives = total - positives
        auc = None
        if positives and negatives:
            fp_increase = np.diff(selected - true_positive, prepend=0)
            tp_pair = true_positive + np.r_[0, true_positive[:-1]]
            auc = float(np.dot(fp_increase, tp_pair) / (2 * positives * negatives))
        result["roc_auc"] = auc
    return result


def binary_metrics(labels, scores, *, threshold=0.5, include_roc_auc=True):
    """Compute pooled bp metrics. ROC AUC is undefined for single-class labels."""
    labels, scores = _checked_binary(labels, scores)
    counts = _ranked_counts(scores.ravel(), labels.ravel())
    return _metrics(*counts, threshold, include_roc_auc)


def validation_threshold(labels, scores):
    """Choose the observed threshold maximizing F1, then minimize distance to 0.5."""
    labels, scores = _checked_binary(labels, scores)
    thresholds, true_positive, selected = _ranked_counts(scores.ravel(), labels.ravel())
    positives = int(true_positive[-1])
    f1 = 2 * true_positive / (selected + positives)
    tied = thresholds[f1 == f1.max()].astype(np.float64)
    distance = abs(tied - 0.5)
    threshold = float(tied[distance == distance.min()].min())
    tp, predicted = _at_threshold(thresholds, true_positive, selected, 0.5)
    f1_at_half = 2 * tp / (predicted + positives) if predicted + positives else 0.0
    best_f1 = float(f1.max())
    return {
        "threshold": threshold,
        "f1": best_f1,
        "f1_at_0_5": f1_at_half,
        "f1_gain": best_f1 - f1_at_half,
    }


def _sigmoid(logits):
    return np.exp(-np.logaddexp(0.0, -logits))


@dataclass(frozen=True)
class GCBaseline:
    """Window-level logistic regression on standardized central GC fraction."""

    intercept: float
    coefficient: float
    gc_mean: float
    gc_scale: float

    def predict(self, gc_fractions):
        gc = np.asarray(gc_fractions, dtype=np.float64)
        return _sigmoid(self.intercept + self.coefficient * (gc - self.gc_mean) / self.gc_scale)


def fit_gc_baseline(gc_fractions, positive_fractions):
    """Fit binomial logistic regression with the positive bp fraction as the target."""
    gc = np.asarray(gc_fractions, dtype=np.float64)
    targets = np.asarray(positive_fractions, dtype=np.float64)
    if gc.ndim != 1 or gc.shape != targets.shape or not gc.size:
        raise ValueError("GC and target fractions must be same-length, nonempty vectors")
    if not (np.isfinite(gc).all() and np.isfinite(targets).all()):
        raise ValueError("GC and target fractions must be finite")
    if gc.min() < 0 or gc.max() > 1 or targets.min() < 0 or targets.max() > 1:
        raise ValueError("GC and target fractions must be in [0, 1]")
    gc_mean = float(gc.mean())
    prevalence = float(targets.mean())
    if not 0 < prevalence < 1:
        raise ValueError("The GC baseline requires positive and negative training bp")
    intercept = float(np.log(prevalence) - np.log1p(-prevalence))
    if gc.min() == gc.max():
        return GCBaseline(intercept, 0.0, gc_mean, 1.0)

    # A fractional target contributes both classes at the same predictor value.
    positive_gc = gc[targets > 0]
    negative_gc = gc[targets < 1]
    if positive_gc.max() <= negative_gc.min() or negative_gc.max() <= positive_gc.min():
        raise ValueError("The GC baseline has no finite fit on separated training data")

    scale = float(gc.std())
    design = np.column_stack((np.ones(gc.size), (gc - gc_mean) / scale))
    coefficients = np.array([intercept, 0.0])
    for _ in range(100):
        logits = design @ coefficients
        probability = _sigmoid(logits)
        gradient = design.T @ (probability - targets)
        if np.max(np.abs(gradient)) / gc.size < 1e-10:
            return GCBaseline(float(coefficients[0]), float(coefficients[1]), gc_mean, scale)
        curvature = probability * _sigmoid(-logits)
        hessian = (design.T * curvature) @ design
        step = np.linalg.solve(hessian, gradient)
        loss = np.sum(np.logaddexp(0, logits) - targets * logits)
        for backtrack in range(30):
            candidate = coefficients - step * 0.5**backtrack
            candidate_logits = design @ candidate
            candidate_loss = np.sum(np.logaddexp(0, candidate_logits) - targets * candidate_logits)
            if candidate_loss <= loss:
                coefficients = candidate
                break
        else:
            raise RuntimeError("GC logistic regression could not find a decreasing step")
    raise RuntimeError("GC logistic regression did not converge")


def gc_metrics(positive_counts, scores, *, window_length=1024, threshold=0.5, include_roc_auc=True):
    """Evaluate a score shared by all bp in a center without expanding the windows."""
    positive_counts = np.asarray(positive_counts)
    scores = _checked_scores(scores)
    if scores.ndim != 1 or positive_counts.shape != scores.shape:
        raise ValueError("GC scores and positive bp counts must be same-length vectors")
    if (
        not isinstance(window_length, (int, np.integer))
        or window_length <= 0
        or not np.issubdtype(positive_counts.dtype, np.integer)
        or positive_counts.min() < 0
        or positive_counts.max() > window_length
    ):
        raise ValueError("Positive bp counts must be integers from 0 to the center length")
    counts = _ranked_counts(scores, positive_counts, window_length)
    return _metrics(*counts, threshold, include_roc_auc)


def _peak_length_quartiles(rows):
    if not rows:
        return []
    lengths = np.array([row["length_bp"] for row in rows])
    cut_points = np.quantile(lengths, [0.25, 0.5, 0.75])
    # Preserve ties in peak lengths, even if repeated cutoffs leave a group empty.
    groups = np.searchsorted(cut_points, lengths, side="left")
    missed = np.array([row["predicted_positive_bp"] == 0 for row in rows])
    quartiles = []
    for quartile in range(4):
        in_group = groups == quartile
        size = int(in_group.sum())
        missed_count = int(np.count_nonzero(missed & in_group))
        quartiles.append({
            "quartile": quartile + 1,
            "length_lower_exclusive_bp": float(cut_points[quartile - 1]) if quartile else None,
            "length_upper_inclusive_bp": float(cut_points[quartile]) if quartile < 3 else None,
            "peaks": size,
            "fully_missed_peaks": missed_count,
            "fully_missed_fraction": missed_count / size if size else None,
        })
    return quartiles


def peak_errors(peaks, center_starts, labels, scores, *, threshold=0.5):
    """Measure detection over the covered bp of each half-open peak interval."""
    labels, scores = _checked_binary(labels, scores)
    starts = np.asarray(center_starts)
    peaks = np.asarray(peaks)
    if scores.ndim != 2 or starts.shape != (len(scores),):
        raise ValueError("Expected one coordinate and one score row per center")
    width = scores.shape[1]
    if (
        not np.issubdtype(starts.dtype, np.integer)
        or starts[0] < 0
        or np.any(starts[1:] < starts[:-1] + width)
    ):
        raise ValueError("Centers must be sorted and nonoverlapping, with integer coordinates")
    if (
        peaks.ndim != 2
        or peaks.shape[1] != 2
        or not np.issubdtype(peaks.dtype, np.integer)
        or np.any(peaks[:, 0] < 0)
        or np.any(peaks[:, 1] <= peaks[:, 0])
    ):
        raise ValueError("Peaks must be nonempty intervals with nonnegative integer coordinates")
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")

    ends = starts + width
    rows = []
    first_rows, stop_rows = overlap_bounds(starts, ends, *peaks.T)
    for (peak_start, peak_end), first, stop in zip(peaks, first_rows, stop_rows, strict=True):
        if first >= stop:
            continue
        covered = 0
        predicted = 0
        maximum = -np.inf
        for index in range(first, stop):
            left = max(0, peak_start - starts[index])
            right = min(width, peak_end - starts[index])
            if not labels[index, left:right].all():
                raise ValueError(f"Negative label inside peak [{peak_start}, {peak_end})")
            local_scores = scores[index, left:right]
            covered += len(local_scores)
            predicted += int(np.count_nonzero(local_scores >= threshold))
            maximum = max(maximum, local_scores.max())
        length = int(peak_end - peak_start)
        rows.append({
            "start": int(peak_start),
            "end": int(peak_end),
            "length_bp": length,
            "covered_bp": covered,
            "partially_covered": covered < length,
            "predicted_positive_bp": predicted,
            "predicted_positive_fraction": predicted / covered,
            "max_score": float(maximum),
        })
    rows.sort(key=lambda row: (row["start"], row["end"]))
    missed = [row for row in rows if row["predicted_positive_bp"] == 0]
    negatives = np.flatnonzero(~labels.any(axis=1))
    negative_example = None
    if negatives.size:
        mean_scores = scores.mean(axis=1, dtype=np.float64)
        index = int(negatives[np.argmax(mean_scores[negatives])])
        negative_example = {
            "start": int(starts[index]),
            "end": int(ends[index]),
            "mean_score": float(mean_scores[index]),
        }
    return {
        "peaks": rows,
        "length_quartiles": _peak_length_quartiles(rows),
        "examples": {
            "most_confident_missed_peak": min(missed, key=lambda row: row["max_score"], default=None),
            "most_covered_peak": max(rows, key=lambda row: row["predicted_positive_fraction"], default=None),
            "highest_scoring_negative_window": negative_example,
        },
    }
