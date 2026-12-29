"""Clustering quality, event-level, statistical, and pairwise-adjacency metrics for TADCluster."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse, stats
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

TOKEN_PATTERN = r"(?u)\b[\w][\w+#.\-]*\b"


@dataclass(frozen=True)
class TopicMetrics:
    """Summary metrics for an unlabeled QA clustering result."""

    clusters: int
    coverage: float
    npmi: Optional[float]
    tdisp_days: Optional[float]


@dataclass(frozen=True)
class EventLevelMetrics:
    """Stratum-level event detection and integrity metrics on labeled event benchmarks."""

    small_total: int
    small_detected: int
    small_detection_rate: float
    small_macro_f1: float
    large_total: int
    large_oversplit: int
    large_oversplit_rate: float
    large_low_retention: int
    large_low_retention_rate: float
    large_mean_retention: float


def _ctfidf_top_terms(
    texts: Sequence[str],
    labels: Sequence[int],
    top_n: int = 8,
    stop_words: Optional[str] = None,
) -> Dict[int, List[str]]:
    """Extract top representative terms per non-noise cluster using c-TF-IDF."""
    labels_arr = np.asarray(labels)
    cluster_ids = sorted(set(labels_arr.tolist()) - {-1})
    if not cluster_ids:
        return {}

    joined = [
        " ".join(str(texts[i]) for i in np.flatnonzero(labels_arr == cid))
        for cid in cluster_ids
    ]
    vectorizer = CountVectorizer(
        lowercase=False,
        stop_words=stop_words,
        token_pattern=TOKEN_PATTERN,
        ngram_range=(1, 1),
        min_df=1,
    )
    counts = vectorizer.fit_transform(joined).tocsr().astype(np.float64)
    term_freq_across_classes = np.asarray(counts.sum(axis=0)).ravel()
    avg_nr_words = float(np.asarray(counts.sum(axis=1)).mean())
    idf = np.log((avg_nr_words / np.maximum(term_freq_across_classes, 1.0)) + 1.0)
    tf = normalize(counts, axis=1, norm="l1", copy=True)
    ctfidf = tf @ sparse.diags(idf)
    vocab = np.asarray(vectorizer.get_feature_names_out())

    result: Dict[int, List[str]] = {}
    for row, cid in enumerate(cluster_ids):
        values = ctfidf.getrow(row).toarray().ravel()
        nonzero = np.flatnonzero(values > 0.0)
        if nonzero.size == 0:
            result[cid] = []
            continue
        order = nonzero[np.argsort(values[nonzero], kind="stable")[::-1]]
        result[cid] = vocab[order[:top_n]].tolist()
    return result


def _binary_term_matrix(
    texts: Sequence[str],
    vocabulary: Sequence[str],
    stop_words: Optional[str] = None,
) -> sparse.csr_matrix:
    vectorizer = CountVectorizer(
        lowercase=False,
        stop_words=stop_words,
        token_pattern=TOKEN_PATTERN,
        vocabulary=list(vocabulary),
        binary=True,
    )
    return vectorizer.transform(texts).astype(np.int8).tocsr()


def mean_topic_npmi(
    texts: Sequence[str],
    labels: Sequence[int],
    top_n: int = 8,
    stop_words: Optional[str] = None,
) -> Optional[float]:
    """Compute unweighted mean cluster NPMI over top c-TF-IDF terms (Eq. 9).

    Pairs that never co-occur receive -1; pairs co-occurring in every document
    (p(u, v) >= 1) are excluded. Only non-noise clusters with >= 3 documents enter
    the mean.
    """
    labels_arr = np.asarray(labels)
    cluster_ids = sorted(set(labels_arr.tolist()) - {-1})
    if len(cluster_ids) <= 1:
        return None

    topics = _ctfidf_top_terms(texts, labels_arr, top_n=top_n, stop_words=stop_words)
    vocab = sorted({term for terms in topics.values() for term in terms})
    if len(vocab) < 2:
        return None

    matrix = _binary_term_matrix(texts, vocab, stop_words=stop_words)
    n_docs = matrix.shape[0]
    if n_docs == 0:
        return None
    term_index = {term: i for i, term in enumerate(vocab)}
    doc_freq = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64)
    p_term = doc_freq / n_docs

    cluster_scores: List[float] = []
    for cid, terms in topics.items():
        if int(np.count_nonzero(labels_arr == cid)) < 3:
            continue
        valid_terms = [t for t in terms if p_term[term_index[t]] > 0.0]
        if len(valid_terms) < 2:
            continue
        pair_scores: List[float] = []
        for a, b in combinations(valid_terms, 2):
            ia, ib = term_index[a], term_index[b]
            co = float(matrix[:, ia].multiply(matrix[:, ib]).sum())
            if co <= 0.0:
                pair_scores.append(-1.0)
                continue
            p_ab = co / n_docs
            if p_ab >= 1.0:
                continue
            pmi = np.log(p_ab / (p_term[ia] * p_term[ib]))
            denom = -np.log(p_ab)
            if denom <= 0.0:
                continue
            pair_scores.append(float(np.clip(pmi / denom, -1.0, 1.0)))
        if pair_scores:
            cluster_scores.append(float(np.mean(pair_scores)))
    return float(np.mean(cluster_scores)) if cluster_scores else None


def temporal_dispersion_days(times_days: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Compute mean within-cluster sample standard deviation of timestamps (Eq. 10)."""
    t = np.asarray(times_days, dtype=np.float64)
    labels_arr = np.asarray(labels)
    values = [
        float(np.std(t[labels_arr == cid], ddof=1))
        for cid in sorted(set(labels_arr.tolist()) - {-1})
        if int(np.count_nonzero(labels_arr == cid)) >= 2
    ]
    return float(np.mean(values)) if values else None


def summarize_topics(
    texts: Sequence[str],
    times_days: Sequence[float],
    labels: Sequence[int],
    top_n: int = 8,
) -> TopicMetrics:
    labels_arr = np.asarray(labels)
    return TopicMetrics(
        clusters=int(len(set(labels_arr.tolist()) - {-1})),
        coverage=float(np.mean(labels_arr != -1)) if labels_arr.size else 0.0,
        npmi=mean_topic_npmi(texts, labels_arr, top_n=top_n),
        tdisp_days=temporal_dispersion_days(times_days, labels_arr),
    )


def _singletonize_noise(labels: Sequence[int]) -> np.ndarray:
    arr = np.asarray(labels, dtype=object).copy()
    for i in np.flatnonzero(np.asarray(labels) == -1):
        arr[i] = f"noise_{i}"
    return arr


def bcubed_precision_recall_f1(y_true: Sequence, y_pred: Sequence[int]) -> Tuple[float, float, float]:
    """Compute document-level B-Cubed precision, recall, and F1 (noise as singletons)."""
    truth = np.asarray(y_true, dtype=object)
    pred = _singletonize_noise(y_pred)
    if truth.shape != pred.shape:
        raise ValueError("y_true and y_pred must have equal length.")
    n = truth.size
    if n == 0:
        raise ValueError("Label arrays must be non-empty.")

    true_members: Dict[object, set[int]] = {}
    pred_members: Dict[object, set[int]] = {}
    for i, (t, p) in enumerate(zip(truth, pred)):
        true_members.setdefault(t, set()).add(i)
        pred_members.setdefault(p, set()).add(i)

    prec = np.empty(n, dtype=np.float64)
    rec = np.empty(n, dtype=np.float64)
    for i, (t, p) in enumerate(zip(truth, pred)):
        inter = len(true_members[t] & pred_members[p])
        prec[i] = inter / len(pred_members[p])
        rec[i] = inter / len(true_members[t])
    precision = float(np.mean(prec))
    recall = float(np.mean(rec))
    f1 = 0.0 if (precision + recall) == 0.0 else float(2.0 * precision * recall / (precision + recall))
    return precision, recall, f1


def evaluate_event_level(
    y_true: Sequence,
    y_pred: Sequence[int],
    small_min: int = 5,
    small_max: int = 15,
    large_min: int = 31,
    iou_threshold: float = 0.70,
    split_fraction: float = 0.10,
    low_retention_threshold: float = 0.80,
) -> EventLevelMetrics:
    """Evaluate small-event detection and large-event integrity (Section IV-D)."""
    truth = np.asarray(y_true, dtype=object)
    pred = np.asarray(y_pred, dtype=np.int32)
    if truth.shape != pred.shape:
        raise ValueError("y_true and y_pred must have equal length.")

    event_indices: Dict[object, List[int]] = {}
    for i, ev in enumerate(truth):
        event_indices.setdefault(ev, []).append(i)

    cluster_sizes = Counter(int(c) for c in pred if int(c) != -1)

    small_total = 0
    small_detected = 0
    small_f1s: List[float] = []
    large_total = 0
    large_oversplit = 0
    large_low_ret = 0
    large_rets: List[float] = []

    for idxs in event_indices.values():
        g_size = len(idxs)
        non_noise_counts = Counter(int(pred[i]) for i in idxs if int(pred[i]) != -1)

        if small_min <= g_size <= small_max:
            small_total += 1
            if not non_noise_counts:
                small_f1s.append(0.0)
                continue
            best_iou = max(
                inter / (g_size + cluster_sizes[cid] - inter)
                for cid, inter in non_noise_counts.items()
            )
            small_f1s.append(2.0 * best_iou / (1.0 + best_iou))
            if best_iou >= iou_threshold:
                small_detected += 1
        elif g_size >= large_min:
            large_total += 1
            if not non_noise_counts:
                large_rets.append(0.0)
                large_low_ret += 1
                continue
            split_count = sum(1 for inter in non_noise_counts.values() if inter >= split_fraction * g_size)
            if split_count >= 2:
                large_oversplit += 1
            ret = max(non_noise_counts.values()) / g_size
            large_rets.append(ret)
            if ret < low_retention_threshold:
                large_low_ret += 1

    return EventLevelMetrics(
        small_total=small_total,
        small_detected=small_detected,
        small_detection_rate=(small_detected / small_total) if small_total else 0.0,
        small_macro_f1=float(np.mean(small_f1s)) if small_f1s else 0.0,
        large_total=large_total,
        large_oversplit=large_oversplit,
        large_oversplit_rate=(large_oversplit / large_total) if large_total else 0.0,
        large_low_retention=large_low_ret,
        large_low_retention_rate=(large_low_ret / large_total) if large_total else 0.0,
        large_mean_retention=float(np.mean(large_rets)) if large_rets else 0.0,
    )


def bootstrap_paired_ci(
    differences: Sequence[float],
    seed: int = 42,
    n_boot: int = 10_000,
) -> Tuple[float, float]:
    """Compute percentile 95% paired bootstrap confidence interval."""
    x = np.asarray(differences, dtype=np.float64)
    if x.size < 2:
        raise ValueError("At least two paired differences are required.")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def wilcoxon_pvalue(differences: Sequence[float]) -> float:
    """Compute two-sided Wilcoxon signed-rank test p-value for paired differences."""
    x = np.asarray(differences, dtype=np.float64)
    if np.allclose(x, 0.0):
        return 1.0
    res = stats.wilcoxon(x, alternative="two-sided")
    return float(res.pvalue)


def evaluate_pairwise_adjacency(
    expected_linked: Sequence[bool],
    predicted_linked: Sequence[bool],
) -> Dict[str, float | int]:
    """Score pairwise direct-adjacency predictions (separation = False, recurrence = True)."""
    exp = np.asarray(expected_linked, dtype=bool)
    pred = np.asarray(predicted_linked, dtype=bool)
    if exp.shape != pred.shape:
        raise ValueError("expected_linked and predicted_linked must have equal length.")
    sep_mask = ~exp
    rec_mask = exp
    sep_correct = int(np.sum(pred[sep_mask] == exp[sep_mask]))
    rec_correct = int(np.sum(pred[rec_mask] == exp[rec_mask]))
    total = int(exp.size)
    correct = sep_correct + rec_correct
    return {
        "separation_correct": sep_correct,
        "separation_total": int(np.sum(sep_mask)),
        "recurrence_correct": rec_correct,
        "recurrence_total": int(np.sum(rec_mask)),
        "total_correct": correct,
        "total_pairs": total,
        "accuracy": correct / total if total else 0.0,
    }
