"""Core geometry, neighborhood graphs, separability analysis, and density extraction for TADCluster."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import sparse
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances

PenaltyName = Literal["exponential", "gaussian", "step"]
FusionName = Literal["rss", "additive"]
ExtractionMethod = Literal[
    "two_pass",
    "first_pass",
    "global_threshold",
    "4_truss",
    "5_truss",
    "cut_vertex",
]


@dataclass(frozen=True)
class GeometryConfig:
    """Configuration for sentence encoding and UMAP dimensionality reduction."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    umap_components: int = 50
    umap_neighbors: int = 15
    umap_metric: str = "cosine"
    random_seed: int = 42
    embedding_batch_size: int = 64


@dataclass(frozen=True)
class LocalNeighborhoodConfig:
    """Parameters governing local temporal neighborhood construction."""

    decay_y: float = 0.05
    min_margin_delta: float = 0.02
    contemporaneous_window_ratio: float = 0.25
    local_k: int = 4
    block_size: int = 256


@dataclass(frozen=True)
class ExtractionConfig:
    """Degree and cluster-size thresholds for graph-based density extraction."""

    pass1_min_degree: int = 5
    pass2_min_degree: int = 4
    min_cluster_size: int = 5


@dataclass
class CalibrationState:
    """Fitted UMAP projection and scale parameters learned on a calibration split."""

    umap_model: object
    max_distance: float
    time_scale_days: float
    d0: float
    reference_radius: float


@dataclass
class SemanticGeometry:
    """Reduced coordinates and normalized pairwise Euclidean distance matrix."""

    coordinates: np.ndarray
    distance: np.ndarray


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch when available."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def encode_texts(texts: Sequence[str], cfg: GeometryConfig) -> np.ndarray:
    """Encode documents into dense sentence vectors with a frozen pretrained encoder."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required; install requirements.txt first."
        ) from exc

    encoder = SentenceTransformer(cfg.model_name)
    embeddings = encoder.encode(
        list(texts),
        batch_size=cfg.embedding_batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    return np.asarray(embeddings, dtype=np.float32)


def _max_pairwise_euclidean(coordinates: np.ndarray, block_size: int = 512) -> float:
    """Compute the exact global maximum Euclidean distance using bounded memory."""
    x = np.asarray(coordinates, dtype=np.float32)
    n = x.shape[0]
    if n < 2:
        raise ValueError("At least two points are required to compute pairwise distances.")
    max_dist = 0.0
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        block = pairwise_distances(x[start:stop], x, metric="euclidean")
        block_max = float(np.max(block))
        if block_max > max_dist:
            max_dist = block_max
    if not np.isfinite(max_dist) or max_dist <= 0.0:
        raise ValueError("Semantic distances are degenerate; cannot normalize.")
    return max_dist


def fit_umap_projection(embeddings: np.ndarray, cfg: GeometryConfig) -> Tuple[object, np.ndarray]:
    """Fit UMAP on document embeddings and return the fitted model and coordinates."""
    if embeddings.shape[0] < 3:
        raise ValueError("At least three documents are required for UMAP reduction.")
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ImportError("umap-learn is required; install requirements.txt first.") from exc

    n_neighbors = min(cfg.umap_neighbors, max(2, embeddings.shape[0] - 1))
    n_components = min(cfg.umap_components, max(2, embeddings.shape[0] - 2))
    reducer = UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        metric=cfg.umap_metric,
        random_state=cfg.random_seed,
        transform_seed=cfg.random_seed,
        low_memory=True,
    )
    reduced = np.asarray(reducer.fit_transform(embeddings), dtype=np.float32)
    return reducer, reduced


def pairwise_normalized_distance(
    coordinates: np.ndarray, max_distance: Optional[float] = None
) -> Tuple[np.ndarray, float]:
    """Compute pairwise Euclidean distances normalized by a reference maximum M."""
    x = np.asarray(coordinates, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("coordinates must be a 2-D array with at least two rows.")
    dist = pairwise_distances(x, metric="euclidean", n_jobs=-1).astype(np.float32, copy=False)
    np.fill_diagonal(dist, 0.0)
    scale = float(np.max(dist)) if max_distance is None else float(max_distance)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Invalid normalization factor M.")
    dist /= scale
    return dist, scale


def timestamps_to_days(timestamps: Sequence) -> np.ndarray:
    """Convert UTC-parseable timestamps into floating-point days since the earliest post."""
    import pandas as pd

    ts = pd.to_datetime(timestamps, utc=True, errors="coerce")
    if ts.isna().any():
        bad = int(ts.isna().sum())
        raise ValueError(f"{bad} timestamp(s) could not be parsed.")
    ns = ts.astype("int64").to_numpy(dtype=np.int64)
    return (ns - ns.min()).astype(np.float64) / 86_400_000_000_000.0


def estimate_time_scale(
    times_days: Sequence[float],
    percentile: float = 20.0,
    max_pairs: int = 10_000,
    seed: int = 42,
) -> float:
    """Estimate community time scale h from pairwise absolute time gaps."""
    t = np.asarray(times_days, dtype=np.float64)
    n = t.size
    if n < 2:
        raise ValueError("At least two timestamps are required.")
    if not (0.0 < percentile < 100.0):
        raise ValueError("percentile must lie strictly between 0 and 100.")

    if n > 5000:
        rng = np.random.default_rng(seed)
        i = rng.integers(0, n, size=max_pairs * 2)
        j = rng.integers(0, n, size=max_pairs * 2)
        mask = i != j
        gaps = np.abs(t[i[mask]] - t[j[mask]])[:max_pairs]
    else:
        ii, jj = np.triu_indices(n, k=1)
        gaps = np.abs(t[ii] - t[jj])

    gaps = gaps[np.isfinite(gaps) & (gaps > 0.0)]
    if gaps.size == 0:
        raise ValueError("All pairwise time gaps are zero.")
    return max(float(np.percentile(gaps, percentile)), np.finfo(float).eps)


def estimate_time_scale_neighbors(
    times_days: Sequence[float],
    semantic_distance: np.ndarray,
    k_neighbors: int = 5,
) -> float:
    """Estimate h as the median time gap to each document's k nearest semantic neighbors."""
    t = np.asarray(times_days, dtype=np.float64)
    d = np.asarray(semantic_distance, dtype=np.float32)
    n = t.size
    if d.shape != (n, n):
        raise ValueError("semantic_distance shape does not match timestamps.")
    k = min(max(1, k_neighbors), n - 1)
    work = d.copy()
    np.fill_diagonal(work, np.inf)
    idx = np.argpartition(work, kth=k - 1, axis=1)[:, :k]
    gaps = np.abs(t[:, None] - t[idx])
    per_doc = np.median(gaps, axis=1)
    value = float(np.median(per_doc[np.isfinite(per_doc)]))
    if value <= 0.0:
        positive = gaps[gaps > 0.0]
        if positive.size == 0:
            raise ValueError("Semantic-neighbor time gaps are all zero.")
        value = float(np.median(positive))
    return value


def estimate_reference_radius(
    coordinates: np.ndarray,
    max_distance: float,
    reference_size: int = 500,
    kth_neighbor: int = 5,
    multiplier: float = 1.5,
    seed: int = 42,
) -> Tuple[float, float]:
    """Estimate median kth-neighbor distance d0 and reference radius r = multiplier * d0."""
    x = np.asarray(coordinates, dtype=np.float32)
    n = x.shape[0]
    if n <= kth_neighbor:
        raise ValueError("Not enough documents for the requested nearest-neighbor rule.")
    rng = np.random.default_rng(seed)
    size = min(reference_size, n)
    idx = np.sort(rng.choice(n, size=size, replace=False))
    sub = pairwise_distances(x[idx], metric="euclidean").astype(np.float32) / float(max_distance)
    np.fill_diagonal(sub, np.inf)
    k = min(kth_neighbor, size - 1)
    kth = np.partition(sub, kth=k - 1, axis=1)[:, k - 1]
    d0 = float(np.median(kth[np.isfinite(kth)]))
    radius = float(multiplier * d0)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("Reference-radius estimation produced an invalid value.")
    return d0, radius


def fit_calibration_state(
    embeddings: np.ndarray,
    times_days: Sequence[float],
    geom_cfg: GeometryConfig,
    percentile: float = 20.0,
    sample_pairs: int = 10_000,
    reference_size: int = 500,
    kth_neighbor: int = 5,
    radius_multiplier: float = 1.5,
    time_scale_override: Optional[float] = None,
) -> Tuple[CalibrationState, np.ndarray]:
    """Fit UMAP, normalization factor M, time scale h, d0, and radius r on calibration data."""
    set_global_seed(geom_cfg.random_seed)
    umap_model, coords = fit_umap_projection(embeddings, geom_cfg)
    max_dist = _max_pairwise_euclidean(coords)
    if time_scale_override is not None:
        h = float(time_scale_override)
    else:
        h = estimate_time_scale(
            times_days, percentile=percentile, max_pairs=sample_pairs, seed=geom_cfg.random_seed
        )
    d0, radius = estimate_reference_radius(
        coords,
        max_distance=max_dist,
        reference_size=reference_size,
        kth_neighbor=kth_neighbor,
        multiplier=radius_multiplier,
        seed=geom_cfg.random_seed,
    )
    state = CalibrationState(
        umap_model=umap_model,
        max_distance=max_dist,
        time_scale_days=h,
        d0=d0,
        reference_radius=radius,
    )
    return state, coords


def transform_embeddings(embeddings: np.ndarray, state: CalibrationState) -> np.ndarray:
    """Project evaluation documents using the UMAP mapping learned on calibration data."""
    return np.asarray(state.umap_model.transform(embeddings), dtype=np.float32)


def temporal_penalty(gap_days: np.ndarray, half_life: float, kind: PenaltyName) -> np.ndarray:
    """Evaluate temporal penalty T(z) for gap_days / half_life."""
    if half_life <= 0.0 or not np.isfinite(half_life):
        raise ValueError("half_life must be positive and finite.")
    z = np.asarray(gap_days, dtype=np.float32) / float(half_life)
    if kind == "exponential":
        return 1.0 - np.exp(-math.log(2.0) * z)
    if kind == "gaussian":
        return 1.0 - np.exp(-math.log(2.0) * np.square(z))
    if kind == "step":
        return (z > 1.0).astype(np.float32)
    raise ValueError(f"Unsupported penalty: {kind}")


def combined_distance(
    semantic_distance: np.ndarray,
    times_days: Sequence[float],
    alpha: float,
    half_life: float,
    penalty: PenaltyName = "exponential",
    fusion: FusionName = "rss",
    block_size: int = 256,
) -> np.ndarray:
    """Construct the global joint semantic-temporal distance matrix (Eq. 2)."""
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative.")
    semantic = np.asarray(semantic_distance, dtype=np.float32)
    n = semantic.shape[0]
    if semantic.shape != (n, n):
        raise ValueError("semantic_distance must be square.")
    t = np.asarray(times_days, dtype=np.float32)
    if t.shape != (n,):
        raise ValueError("timestamps length does not match distance matrix.")

    if alpha == 0.0:
        return semantic.copy()

    weight = float(math.sqrt(alpha))
    if fusion == "rss":
        out = np.square(semantic, dtype=np.float32)
    elif fusion == "additive":
        out = semantic.copy()
    else:
        raise ValueError(f"Unsupported fusion rule: {fusion}")

    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        gaps = np.abs(t[start:stop, None] - t[None, :])
        temp = temporal_penalty(gaps, half_life=half_life, kind=penalty).astype(np.float32, copy=False)
        if fusion == "rss":
            out[start:stop] += float(alpha) * np.square(temp, dtype=np.float32)
        else:
            out[start:stop] += weight * temp

    if fusion == "rss":
        np.sqrt(out, out=out)
    out = ((out + out.T) * 0.5).astype(np.float32, copy=False)
    np.fill_diagonal(out, 0.0)
    return out


# ==============================================================================
# Analytical separability criteria (Section III-C & Appendix A.2-A.3)
# ==============================================================================

def max_direct_gap(alpha: float, radius: float) -> float:
    """Maximum normalized time gap z permitting a direct edge for identical embeddings (Eq. 3)."""
    if alpha <= 0.0:
        return math.inf
    sqrt_alpha = math.sqrt(alpha)
    if sqrt_alpha <= radius:
        return math.inf
    return -math.log2(1.0 - radius / sqrt_alpha)


def critical_edge_weights(
    semantic_distance: np.ndarray,
    times_days: Sequence[float],
    radius: float,
    half_life: float,
    k: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute direct critical weights a_ij and mutual-reachability weights w_ij (Eq. 4)."""
    d = np.asarray(semantic_distance, dtype=np.float64)
    t = np.asarray(times_days, dtype=np.float64)
    n = d.shape[0]
    a = np.full((n, n), -np.inf, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            if d[i, j] > radius:
                continue
            dt = abs(t[i] - t[j])
            if dt == 0.0:
                val = math.inf
            else:
                pen = 1.0 - 2.0 ** (-dt / half_life)
                val = (radius * radius - d[i, j] * d[i, j]) / (pen * pen)
            a[i, j] = a[j, i] = val

    a_node = np.empty(n, dtype=np.float64)
    for i in range(n):
        row = np.delete(a[i], i)
        # kth largest critical weight ensuring at least k direct neighbors
        a_node[i] = float(np.sort(row)[-k])

    w = np.minimum(a, np.minimum(a_node[:, None], a_node[None, :]))
    np.fill_diagonal(w, -np.inf)
    return a, w


def local_critical_decay_weights(
    semantic_distance: np.ndarray,
    times_days: Sequence[float],
    local_scales: Sequence[float],
    radius: float,
    half_life: float,
    delta: float = 0.02,
    k: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute critical decay values lambda = -ln(y) for the first-pass core graph (Appendix A.3)."""
    d = np.asarray(semantic_distance, dtype=np.float64)
    t = np.asarray(times_days, dtype=np.float64)
    s = np.asarray(local_scales, dtype=np.float64)
    n = d.shape[0]
    a = np.full((n, n), -np.inf, dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            if d[i, j] > radius:
                continue
            z = abs(t[i] - t[j]) / half_life
            s_i, s_j = s[i], s[j]
            has_i, has_j = np.isfinite(s_i), np.isfinite(s_j)
            if has_i or has_j:
                s_ij = min(s_i, s_j) if (has_i and has_j) else (s_i if has_i else s_j)
                excess = d[i, j] / radius - s_ij
                if excess <= delta or z == 0.0:
                    val = math.inf
                else:
                    val = -math.log(excess) / z
            else:
                val = math.inf if (d[i, j] / radius <= float(fallback_radius(z))) else -math.inf
            a[i, j] = a[j, i] = val

    a_node = np.empty(n, dtype=np.float64)
    for i in range(n):
        row = np.delete(a[i], i)
        a_node[i] = float(np.sort(row)[-k])
    w = np.minimum(a, np.minimum(a_node[:, None], a_node[None, :]))
    np.fill_diagonal(w, -np.inf)
    return a, w


def phase_separation_interval(
    weights: np.ndarray,
    component: Sequence[int],
) -> Tuple[float, float, bool]:
    """Return (L(C), U(C), separable) for candidate phase C on critical-weight matrix w (Eq. 5)."""
    n = weights.shape[0]
    comp = sorted(set(int(v) for v in component))
    if len(comp) < 2 or len(comp) >= n:
        raise ValueError("Candidate phase C must contain at least 2 nodes and be a proper subset.")
    comp_set = set(comp)
    outside = [v for v in range(n) if v not in comp_set]

    # L(C): maximum critical edge weight leaving C
    lower = float(np.max(weights[np.ix_(comp, outside)]))

    # U(C): bottleneck capacity (widest spanning tree minimum edge) inside C via Prim's algorithm
    visited = {comp[0]}
    best_edge = {v: float(weights[comp[0], v]) for v in comp[1:]}
    upper = math.inf
    while best_edge:
        nxt = max(best_edge, key=best_edge.get)
        edge_w = best_edge.pop(nxt)
        if edge_w < upper:
            upper = edge_w
        visited.add(nxt)
        for v in list(best_edge.keys()):
            cand = float(weights[nxt, v])
            if cand > best_edge[v]:
                best_edge[v] = cand
    return lower, upper, (upper > lower and upper >= 0.0)


# ==============================================================================
# Local temporal neighborhood functions (Section III-D, Eqs. 6-7)
# ==============================================================================

def fallback_radius(z: np.ndarray | float) -> np.ndarray | float:
    """Normalized global fallback radius H0(z) when neither endpoint has a local scale (Eq. 7)."""
    arr = np.asarray(z, dtype=np.float64)
    val = np.sqrt(np.maximum(0.0, 1.0 - (5.0 / 9.0) * np.square(1.0 - np.power(2.0, -arr))))
    return float(val) if np.ndim(z) == 0 else val


def local_adjacency_radius(
    z: np.ndarray | float,
    local_scale: np.ndarray | float,
    decay_y: float = 0.05,
    min_margin_delta: float = 0.02,
) -> np.ndarray | float:
    """Normalized local neighborhood radius H_ij(z) = min(1, s_ij + max(delta, y^z)) (Eq. 6)."""
    if not (0.0 < decay_y < 1.0):
        raise ValueError("decay_y must lie strictly in (0, 1).")
    if not (0.0 <= min_margin_delta < 1.0):
        raise ValueError("min_margin_delta must lie in [0, 1).")
    z_arr = np.asarray(z, dtype=np.float64)
    s_arr = np.asarray(local_scale, dtype=np.float64)
    margin = np.maximum(min_margin_delta, np.power(decay_y, z_arr))
    radius = np.minimum(1.0, s_arr + margin)
    return float(radius) if (np.ndim(z) == 0 and np.ndim(local_scale) == 0) else radius


def inflection_time(time_scale_days: float, decay_y: float, min_margin_delta: float) -> float:
    """Return inflection gap t* = h * ln(delta) / ln(y) where decay hits floor delta."""
    if not (0.0 < decay_y < 1.0) or not (0.0 < min_margin_delta < 1.0):
        raise ValueError("Both decay_y and min_margin_delta must lie strictly in (0, 1).")
    return float(time_scale_days * math.log(min_margin_delta) / math.log(decay_y))


def _symmetric_adjacency(n: int, edge_pairs: List[Tuple[int, int]]) -> sparse.csr_matrix:
    """Build a symmetric binary CSR adjacency matrix without self-loops."""
    if not edge_pairs:
        return sparse.csr_matrix((n, n), dtype=np.int8)
    arr = np.asarray(edge_pairs, dtype=np.int32)
    rows = np.concatenate([arr[:, 0], arr[:, 1]])
    cols = np.concatenate([arr[:, 1], arr[:, 0]])
    data = np.ones(rows.size, dtype=np.int8)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.int8)
    mat.sum_duplicates()
    mat.data[:] = 1
    return mat


def estimate_local_scales_chunked(
    coordinates: np.ndarray,
    times_days: Sequence[float],
    max_distance: float,
    reference_radius: float,
    time_scale_days: float,
    window_ratio: float = 0.25,
    local_k: int = 4,
    block_size: int = 256,
) -> np.ndarray:
    """Estimate per-post local scale s_i = d_(k)(N_i) / r in bounded memory (Algorithm 1, lines 2-9)."""
    x = np.asarray(coordinates, dtype=np.float32)
    t = np.asarray(times_days, dtype=np.float64)
    n = x.shape[0]
    win = float(window_ratio * time_scale_days)
    r = float(reference_radius)
    inv_m = 1.0 / float(max_distance)
    scales = np.full(n, np.nan, dtype=np.float64)

    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        d_blk = pairwise_distances(x[start:stop], x, metric="euclidean").astype(np.float32)
        d_blk *= inv_m
        dt_blk = np.abs(t[start:stop, None] - t[None, :])
        mask = (dt_blk <= win) & (d_blk < r)
        for local_row, i in enumerate(range(start, stop)):
            mask[local_row, i] = False
            cand = d_blk[local_row, mask[local_row]]
            if cand.size >= local_k:
                kth = float(np.partition(cand, local_k - 1)[local_k - 1])
                scales[i] = kth / r
    return scales


def build_local_temporal_graph(
    coordinates: np.ndarray,
    times_days: Sequence[float],
    max_distance: float,
    reference_radius: float,
    time_scale_days: float,
    cfg: Optional[LocalNeighborhoodConfig] = None,
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    """Construct the sparse local temporal adjacency graph via 256-row block chunking (Algorithm 1)."""
    if cfg is None:
        cfg = LocalNeighborhoodConfig()
    x = np.asarray(coordinates, dtype=np.float32)
    t = np.asarray(times_days, dtype=np.float64)
    n = x.shape[0]
    r = float(reference_radius)
    h = float(time_scale_days)
    inv_m = 1.0 / float(max_distance)

    scales = estimate_local_scales_chunked(
        x,
        t,
        max_distance=max_distance,
        reference_radius=r,
        time_scale_days=h,
        window_ratio=cfg.contemporaneous_window_ratio,
        local_k=cfg.local_k,
        block_size=cfg.block_size,
    )
    valid = np.isfinite(scales)
    edges: List[Tuple[int, int]] = []

    for start in range(0, n, cfg.block_size):
        stop = min(start + cfg.block_size, n)
        d_blk = pairwise_distances(x[start:stop], x, metric="euclidean").astype(np.float32)
        d_blk *= inv_m
        for local_row, i in enumerate(range(start, stop)):
            row_d = d_blk[local_row]
            js = np.flatnonzero((np.arange(n) > i) & (row_d <= r))
            if js.size == 0:
                continue
            d_over_r = row_d[js].astype(np.float64) / r
            z = np.abs(t[i] - t[js]) / h
            has_i = bool(valid[i])
            has_j = valid[js]

            h_thresh = np.empty(js.size, dtype=np.float64)
            both_none = (~has_j) if not has_i else np.zeros(js.size, dtype=bool)
            if np.any(both_none):
                h_thresh[both_none] = fallback_radius(z[both_none])

            use_local = ~both_none
            if np.any(use_local):
                if has_i:
                    s_ij = np.where(has_j[use_local], np.minimum(scales[i], scales[js[use_local]]), scales[i])
                else:
                    s_ij = scales[js[use_local]]
                h_thresh[use_local] = local_adjacency_radius(
                    z[use_local], s_ij, decay_y=cfg.decay_y, min_margin_delta=cfg.min_margin_delta
                )

            keep = js[d_over_r <= h_thresh]
            edges.extend((i, int(j)) for j in keep)

    return _symmetric_adjacency(n, edges), scales


def build_global_temporal_graph(
    coordinates: np.ndarray,
    times_days: Sequence[float],
    max_distance: float,
    reference_radius: float,
    time_scale_days: float,
    alpha: float,
    block_size: int = 256,
) -> sparse.csr_matrix:
    """Construct the sparse adjacency graph under global distance D_ij <= r (Eq. 2)."""
    x = np.asarray(coordinates, dtype=np.float32)
    t = np.asarray(times_days, dtype=np.float64)
    n = x.shape[0]
    r_sq = float(reference_radius) ** 2
    inv_m = 1.0 / float(max_distance)
    edges: List[Tuple[int, int]] = []

    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        d_blk = pairwise_distances(x[start:stop], x, metric="euclidean").astype(np.float32)
        d_blk *= inv_m
        for local_row, i in enumerate(range(start, stop)):
            row_d = d_blk[local_row]
            js = np.flatnonzero((np.arange(n) > i) & (row_d <= reference_radius))
            if js.size == 0:
                continue
            z = np.abs(t[i] - t[js]) / float(time_scale_days)
            pen = 1.0 - np.power(2.0, -z)
            dist_sq = np.square(row_d[js].astype(np.float64)) + float(alpha) * np.square(pen)
            keep = js[dist_sq <= r_sq]
            edges.extend((i, int(j)) for j in keep)

    return _symmetric_adjacency(n, edges)


def build_st_dbscan_graph(
    coordinates: np.ndarray,
    times_days: Sequence[float],
    max_distance: float,
    reference_radius: float,
    time_window_days: float,
    block_size: int = 256,
) -> sparse.csr_matrix:
    """Construct the sparse ST-DBSCAN hard-window adjacency graph."""
    x = np.asarray(coordinates, dtype=np.float32)
    t = np.asarray(times_days, dtype=np.float64)
    n = x.shape[0]
    inv_m = 1.0 / float(max_distance)
    edges: List[Tuple[int, int]] = []

    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        d_blk = pairwise_distances(x[start:stop], x, metric="euclidean").astype(np.float32)
        d_blk *= inv_m
        dt_blk = np.abs(t[start:stop, None] - t[None, :])
        for local_row, i in enumerate(range(start, stop)):
            js = np.flatnonzero(
                (np.arange(n) > i)
                & (d_blk[local_row] <= reference_radius)
                & (dt_blk[local_row] <= time_window_days)
            )
            edges.extend((i, int(j)) for j in js)

    return _symmetric_adjacency(n, edges)


# ==============================================================================
# Graph-based density extraction strategies (Section III-E & Table 8)
# ==============================================================================

def _csr_to_adj_sets(graph: sparse.csr_matrix) -> List[Set[int]]:
    n = graph.shape[0]
    indptr, indices = graph.indptr, graph.indices
    adj: List[Set[int]] = []
    for u in range(n):
        nbrs = set(int(v) for v in indices[indptr[u] : indptr[u + 1]] if int(v) != u)
        adj.append(nbrs)
    return adj


def _connected_components(adj: List[Set[int]], active_nodes: Set[int], min_size: int) -> List[List[int]]:
    visited: Set[int] = set()
    components: List[List[int]] = []
    for start in sorted(active_nodes):
        if start in visited:
            continue
        queue = deque([start])
        visited.add(start)
        comp: List[int] = []
        while queue:
            u = queue.popleft()
            comp.append(u)
            for v in adj[u]:
                if v in active_nodes and v not in visited:
                    visited.add(v)
                    queue.append(v)
        if len(comp) >= min_size:
            components.append(sorted(comp))
    return components


def _extract_core_components(
    adj: List[Set[int]],
    active_nodes: Set[int],
    min_degree: int,
    min_cluster_size: int,
) -> List[List[int]]:
    core = {u for u in active_nodes if len(adj[u] & active_nodes) >= min_degree}
    return _connected_components(adj, core, min_cluster_size)


def extract_two_pass(
    graph: sparse.csr_matrix,
    cfg: Optional[ExtractionConfig] = None,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Two-pass density extraction with residual degree recomputation (Algorithm 1, lines 22-29)."""
    if cfg is None:
        cfg = ExtractionConfig()
    n = graph.shape[0]
    adj = _csr_to_adj_sets(graph)
    active = set(range(n))
    labels = np.full(n, -1, dtype=np.int32)
    next_label = 0
    stats: Dict[str, int] = {}

    for pass_idx, min_deg in enumerate((cfg.pass1_min_degree, cfg.pass2_min_degree), start=1):
        comps = _extract_core_components(adj, active, min_degree=min_deg, min_cluster_size=cfg.min_cluster_size)
        pass_docs = 0
        for comp in comps:
            for u in comp:
                labels[u] = next_label
            active.difference_update(comp)
            next_label += 1
            pass_docs += len(comp)
        stats[f"pass{pass_idx}_clusters"] = len(comps)
        stats[f"pass{pass_idx}_docs"] = pass_docs

    return labels, stats


def _extract_single_threshold(
    graph: sparse.csr_matrix,
    min_degree: int,
    min_cluster_size: int,
) -> np.ndarray:
    n = graph.shape[0]
    adj = _csr_to_adj_sets(graph)
    labels = np.full(n, -1, dtype=np.int32)
    comps = _extract_core_components(adj, set(range(n)), min_degree=min_degree, min_cluster_size=min_cluster_size)
    for cid, comp in enumerate(comps):
        for u in comp:
            labels[u] = cid
    return labels


def _extract_k_truss(
    graph: sparse.csr_matrix,
    k: int,
    min_cluster_size: int = 5,
) -> np.ndarray:
    """Iterative k-truss decomposition retaining edges in at least (k - 2) triangles."""
    n = graph.shape[0]
    adj = _csr_to_adj_sets(graph)
    need_triangles = k - 2
    support: Dict[Tuple[int, int], int] = {}
    queue: deque[Tuple[int, int]] = deque()

    for u in range(n):
        for v in adj[u]:
            if u < v:
                tri = len(adj[u] & adj[v])
                support[(u, v)] = tri
                if tri < need_triangles:
                    queue.append((u, v))

    removed: Set[Tuple[int, int]] = set()
    while queue:
        u, v = queue.popleft()
        if (u, v) in removed or v not in adj[u]:
            continue
        removed.add((u, v))
        common = adj[u] & adj[v]
        adj[u].remove(v)
        adj[v].remove(u)
        for w in common:
            for a, b in ((min(u, w), max(u, w)), (min(v, w), max(v, w))):
                if (a, b) in support and (a, b) not in removed:
                    support[(a, b)] -= 1
                    if support[(a, b)] < need_triangles:
                        queue.append((a, b))

    active = {u for u in range(n) if len(adj[u]) > 0}
    comps = _connected_components(adj, active, min_size=min_cluster_size)
    labels = np.full(n, -1, dtype=np.int32)
    for cid, comp in enumerate(comps):
        for u in comp:
            labels[u] = cid
    return labels


def _find_articulation_points(adj: List[Set[int]], nodes: Set[int]) -> Set[int]:
    """Iterative Tarjan DFS returning articulation points of the induced subgraph on nodes."""
    disc: Dict[int, int] = {}
    low: Dict[int, int] = {}
    parent: Dict[int, Optional[int]] = {}
    child_count: Dict[int, int] = {}
    articulation: Set[int] = set()
    timer = 0

    for root in sorted(nodes):
        if root in disc:
            continue
        disc[root] = low[root] = timer
        timer += 1
        parent[root] = None
        child_count[root] = 0
        nbr_list = sorted(v for v in adj[root] if v in nodes)
        stack: List[Tuple[int, List[int], int]] = [(root, nbr_list, 0)]

        while stack:
            u, nbrs, idx = stack[-1]
            if idx < len(nbrs):
                stack[-1] = (u, nbrs, idx + 1)
                v = nbrs[idx]
                if v not in disc:
                    parent[v] = u
                    child_count[u] = child_count.get(u, 0) + 1
                    child_count[v] = 0
                    disc[v] = low[v] = timer
                    timer += 1
                    v_nbrs = sorted(w for w in adj[v] if w in nodes)
                    stack.append((v, v_nbrs, 0))
                elif v != parent[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                p = parent[u]
                if p is not None:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if parent[p] is not None and low[u] >= disc[p]:
                        articulation.add(p)
        if child_count.get(root, 0) > 1:
            articulation.add(root)
    return articulation


def _extract_cut_vertex_removal(
    graph: sparse.csr_matrix,
    min_degree: int = 4,
    min_cluster_size: int = 5,
) -> np.ndarray:
    """Remove articulation points from the degree>=min_degree subgraph before extracting components."""
    n = graph.shape[0]
    adj = _csr_to_adj_sets(graph)
    core = {u for u in range(n) if len(adj[u]) >= min_degree}
    cuts = _find_articulation_points(adj, core)
    remaining = core - cuts
    comps = _connected_components(adj, remaining, min_size=min_cluster_size)
    labels = np.full(n, -1, dtype=np.int32)
    for cid, comp in enumerate(comps):
        for u in comp:
            labels[u] = cid
    return labels


def extract_clusters(
    graph: sparse.csr_matrix,
    method: ExtractionMethod = "two_pass",
    cfg: Optional[ExtractionConfig] = None,
) -> np.ndarray:
    """Extract cluster labels from an adjacency graph using the specified extraction strategy."""
    if cfg is None:
        cfg = ExtractionConfig()
    if method == "two_pass":
        labels, _ = extract_two_pass(graph, cfg)
        return labels
    if method == "first_pass":
        return _extract_single_threshold(graph, cfg.pass1_min_degree, cfg.min_cluster_size)
    if method == "global_threshold":
        return _extract_single_threshold(graph, cfg.pass2_min_degree, cfg.min_cluster_size)
    if method == "4_truss":
        return _extract_k_truss(graph, k=4, min_cluster_size=cfg.min_cluster_size)
    if method == "5_truss":
        return _extract_k_truss(graph, k=5, min_cluster_size=cfg.min_cluster_size)
    if method == "cut_vertex":
        return _extract_cut_vertex_removal(graph, cfg.pass2_min_degree, cfg.min_cluster_size)
    raise ValueError(f"Unsupported extraction method: {method}")


def fit_tadcluster_local(
    coordinates: np.ndarray,
    times_days: Sequence[float],
    max_distance: float,
    reference_radius: float,
    time_scale_days: float,
    local_cfg: Optional[LocalNeighborhoodConfig] = None,
    extract_cfg: Optional[ExtractionConfig] = None,
) -> Tuple[np.ndarray, Dict[str, int], np.ndarray]:
    """Run full TADCluster-Local (Algorithm 1): local neighborhood graph plus two-pass extraction."""
    graph, local_scales = build_local_temporal_graph(
        coordinates,
        times_days,
        max_distance=max_distance,
        reference_radius=reference_radius,
        time_scale_days=time_scale_days,
        cfg=local_cfg,
    )
    labels, stats = extract_two_pass(graph, extract_cfg)
    return labels, stats, local_scales


def fit_dbscan(distance: np.ndarray, eps: float, min_samples: int = 5) -> np.ndarray:
    """Run DBSCAN on a precomputed distance matrix."""
    if eps <= 0.0:
        raise ValueError("eps must be positive.")
    model = DBSCAN(eps=float(eps), min_samples=int(min_samples), metric="precomputed", n_jobs=-1)
    return model.fit_predict(distance).astype(np.int32)


def fit_hdbscan(
    distance: np.ndarray,
    min_cluster_size: int = 5,
    min_samples: Optional[int] = 5,
    cluster_selection_method: str = "eom",
) -> np.ndarray:
    """Run HDBSCAN on a precomputed distance matrix (float64 for backend stability)."""
    try:
        import hdbscan
    except ImportError as exc:
        raise ImportError("hdbscan is required; install requirements.txt first.") from exc

    d = np.asarray(distance, dtype=np.float64)
    model = hdbscan.HDBSCAN(
        metric="precomputed",
        min_cluster_size=int(min_cluster_size),
        min_samples=None if min_samples is None else int(min_samples),
        cluster_selection_method=cluster_selection_method,
        prediction_data=False,
        core_dist_n_jobs=-1,
    )
    return model.fit_predict(d).astype(np.int32)


def fit_st_dbscan(
    coordinates: np.ndarray,
    times_days: Sequence[float],
    max_distance: float,
    reference_radius: float,
    time_window_days: float,
    min_samples: int = 5,
    block_size: int = 256,
) -> np.ndarray:
    """Run ST-DBSCAN baseline with hard temporal window h and semantic radius r."""
    graph = build_st_dbscan_graph(
        coordinates,
        times_days,
        max_distance=max_distance,
        reference_radius=reference_radius,
        time_window_days=time_window_days,
        block_size=block_size,
    )
    # Core points have at least (min_samples - 1) non-self neighbors in the hard-window graph.
    return _extract_single_threshold(graph, min_degree=max(1, min_samples - 1), min_cluster_size=min_samples)


def cluster_count(labels: Sequence[int]) -> int:
    arr = np.asarray(labels)
    return int(len(set(arr.tolist()) - {-1}))


def coverage(labels: Sequence[int]) -> float:
    arr = np.asarray(labels)
    return float(np.mean(arr != -1)) if arr.size else 0.0
