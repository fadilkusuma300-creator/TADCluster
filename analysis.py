"""SO-Probe cross-version adjacency evaluation and analytical stratified boundary model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

from metrics import evaluate_pairwise_adjacency
from tadcluster import (
    inflection_time,
    local_adjacency_radius,
    max_direct_gap,
)


@dataclass(frozen=True)
class ProbePair:
    """Single SO-Probe question pair with UTC calendar dates and expected adjacency."""

    pair_id: str
    api: str
    earlier_id: int
    earlier_date: str
    later_id: int
    later_date: str
    expected_linked: bool

    @property
    def gap_days(self) -> int:
        d0 = datetime.fromisoformat(self.earlier_date).replace(tzinfo=timezone.utc)
        d1 = datetime.fromisoformat(self.later_date).replace(tzinfo=timezone.utc)
        return (d1 - d0).days


SO_PROBE_PAIRS: Tuple[ProbePair, ...] = (
    ProbePair("S01", "np.float", 69998557, "2021-11-17", 74844262, "2022-12-18", False),
    ProbePair("S02", "np.float", 69998557, "2021-11-17", 74971827, "2022-12-31", False),
    ProbePair("S03", "np.float", 69998557, "2021-11-17", 78595647, "2024-06-08", False),
    ProbePair("S04", "np.int", 70256972, "2021-12-07", 74946845, "2022-12-29", False),
    ProbePair("S05", "np.int", 70256972, "2021-12-07", 76425400, "2023-06-07", False),
    ProbePair("S06", "np.int", 70256972, "2021-12-07", 78969815, "2024-09-10", False),
    ProbePair("S07", "DataFrame.append", 72258848, "2022-05-16", 75956209, "2023-04-07", False),
    ProbePair("S08", "DataFrame.append", 72657415, "2022-06-17", 76887494, "2023-08-12", False),
    ProbePair("S09", "DataFrame.append", 74087564, "2022-10-16", 76020626, "2023-04-15", False),
    ProbePair("S10", "Series.iteritems", 73823010, "2022-09-23", 76200452, "2023-05-08", False),
    ProbePair("S11", "Series.iteritems", 75706292, "2023-03-11", 77636192, "2023-12-10", False),
    ProbePair("S12", "DataFrame.iteritems", 75973024, "2023-04-09", 76404811, "2023-06-05", False),
    ProbePair("R01", "np.float", 74844262, "2022-12-18", 78595647, "2024-06-08", True),
    ProbePair("R02", "np.float", 74971827, "2022-12-31", 79035175, "2024-09-28", True),
    ProbePair("R03", "np.int", 74946845, "2022-12-29", 76425400, "2023-06-07", True),
    ProbePair("R04", "np.int", 76425400, "2023-06-07", 78969815, "2024-09-10", True),
    ProbePair("R05", "DataFrame.append", 75956209, "2023-04-07", 76887494, "2023-08-12", True),
    ProbePair("R06", "DataFrame.append", 76020626, "2023-04-15", 77551168, "2023-11-26", True),
    ProbePair("R07", "DataFrame.append", 75956209, "2023-04-07", 77551168, "2023-11-26", True),
    ProbePair("R08", "Series.iteritems", 76200452, "2023-05-08", 77636192, "2023-12-10", True),
    ProbePair("R09", "DataFrame.iteritems", 76404811, "2023-06-05", 77331673, "2023-10-20", True),
    ProbePair("R10", "collections.Mapping", 69381312, "2021-09-29", 74693012, "2022-12-05", True),
    ProbePair("R11", "collections.Mapping", 71632325, "2022-03-26", 76261539, "2023-05-16", True),
    ProbePair("R12", "collections.Mapping", 74693012, "2022-12-05", 76261539, "2023-05-16", True),
)


def so_probe_question_ids() -> List[int]:
    """Return sorted unique Stack Overflow question IDs appearing in SO-Probe."""
    ids = {p.earlier_id for p in SO_PROBE_PAIRS} | {p.later_id for p in SO_PROBE_PAIRS}
    return sorted(ids)


def evaluate_so_probe_windows(
    pairs: Sequence[ProbePair] = SO_PROBE_PAIRS,
    time_scale_days: float = 172.0,
) -> Dict[str, object]:
    """Evaluate fixed calendar-day cutoff windows and find all optimal tied intervals."""
    expected = [p.expected_linked for p in pairs]
    gaps = [p.gap_days for p in pairs]

    fixed_rows = []
    for mult in (0.5, 1.0, 2.0, 3.0):
        window = mult * time_scale_days
        pred = [g <= window for g in gaps]
        fixed_rows.append({"window_days": window, **evaluate_pairwise_adjacency(expected, pred)})

    unique_gaps = sorted(set(gaps))
    best_total = -1
    best_intervals: List[Dict[str, object]] = []
    boundaries = [0] + unique_gaps + [max(unique_gaps) + 1]
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        probe_w = lo if lo > 0 else 0
        pred = [g <= probe_w for g in gaps]
        score = evaluate_pairwise_adjacency(expected, pred)
        total = int(score["total_correct"])
        if total > best_total:
            best_total = total
            best_intervals = [{"low_inclusive": lo, "high_exclusive": hi, **score}]
        elif total == best_total:
            best_intervals.append({"low_inclusive": lo, "high_exclusive": hi, **score})

    return {"fixed_windows": fixed_rows, "optimal_intervals": best_intervals}


def evaluate_so_probe_rules(
    d_over_r: Mapping[str, float],
    local_scales: Mapping[str, float],
    pairs: Sequence[ProbePair] = SO_PROBE_PAIRS,
    time_scale_days: float = 172.0,
    reference_radius: float = 0.477,
    global_alpha: float = 2.5,
    decay_y: float = 0.05,
    min_margin_delta: float = 0.02,
) -> Dict[str, object]:
    """Compare pure semantic, global exponential, and local neighborhood rules on SO-Probe."""
    expected = [p.expected_linked for p in pairs]
    pred_sem, pred_glob, pred_loc = [], [], []
    per_pair = []

    z_max_glob = max_direct_gap(global_alpha, reference_radius)
    max_days_glob = z_max_glob * time_scale_days

    for p in pairs:
        gap = p.gap_days
        z = gap / time_scale_days
        dr = float(d_over_r[p.pair_id])
        s_ij = float(local_scales[p.pair_id])
        radius_loc = float(local_adjacency_radius(z, s_ij, decay_y=decay_y, min_margin_delta=min_margin_delta))

        is_sem = dr <= 1.0
        # Global exponential edge condition: d^2 + alpha * T(z)^2 <= r^2
        pen = 1.0 - 2.0 ** (-z)
        is_glob = (dr * reference_radius) ** 2 + global_alpha * pen ** 2 <= reference_radius ** 2
        is_loc = dr <= radius_loc

        pred_sem.append(is_sem)
        pred_glob.append(is_glob)
        pred_loc.append(is_loc)
        per_pair.append(
            {
                "pair_id": p.pair_id,
                "api": p.api,
                "gap_days": gap,
                "z": round(z, 4),
                "local_scale": s_ij,
                "local_radius": round(radius_loc, 4),
                "d_over_r": dr,
                "expected_linked": p.expected_linked,
                "hard_window_linked": gap <= time_scale_days,
                "local_linked": is_loc,
            }
        )

    return {
        "windows": evaluate_so_probe_windows(pairs, time_scale_days=time_scale_days),
        "global_max_gap_days": max_days_glob,
        "pure_semantic": evaluate_pairwise_adjacency(expected, pred_sem),
        "global_exponential": evaluate_pairwise_adjacency(expected, pred_glob),
        "local_neighborhood": evaluate_pairwise_adjacency(expected, pred_loc),
        "per_pair": per_pair,
    }


def evaluate_inflection_table(
    decay_pairs: Sequence[Tuple[float, float]],
    d3_time_scale: float = 172.0,
    news_time_scale: float = 4.9,
    pairs: Sequence[ProbePair] = SO_PROBE_PAIRS,
) -> List[Dict[str, float | int]]:
    """Compute inflection time t* = h * ln(delta) / ln(y) and SO-Probe pairs strictly below t*."""
    gaps = [p.gap_days for p in pairs]
    rows = []
    for y_val, delta_val in decay_pairs:
        ratio = math.log(delta_val) / math.log(y_val)
        d3_t = inflection_time(d3_time_scale, y_val, delta_val)
        news_t = inflection_time(news_time_scale, y_val, delta_val)
        rows.append(
            {
                "y": float(y_val),
                "delta": float(delta_val),
                "t_star_over_h": ratio,
                "d3_t_star_days": d3_t,
                "news_t_star_days": news_t,
                "so_probe_pairs_below_t_star": int(sum(g < d3_t for g in gaps)),
            }
        )
    return rows


# ==============================================================================
# Analytical Stratified Boundary Model (Section V-E & Appendix A.4)
# ==============================================================================

def _uniform_cdf(x: float, lo: float, hi: float) -> float:
    if x <= lo:
        return 0.0
    if x >= hi:
        return 1.0
    return (x - lo) / (hi - lo)


def _no_edge_probability(
    radius_fn,
    scales: Sequence[float],
    gaps: Sequence[float],
    probs: Sequence[float],
    lo: float,
    hi: float,
) -> float:
    total = 0.0
    s_prob = 1.0 / len(scales)
    for s in scales:
        for z, p_z in zip(gaps, probs):
            margin = float(radius_fn(s, z)) - s
            total += s_prob * p_z * (1.0 - _uniform_cdf(margin, lo, hi))
    return total


def evaluate_boundary_model(
    scales: Sequence[float] = (0.70, 0.90),
    gaps: Sequence[float] = (1.0, 2.0, 3.0),
    p_plus: Sequence[float] = (1.0 / 3.0, 0.5, 1.0 / 6.0),
    p_minus: Sequence[float] = (2.0 / 3.0, 0.25, 1.0 / 12.0),
    e_plus: Tuple[float, float] = (-0.05, 0.35),
    e_minus: Tuple[float, float] = (-0.35, 0.05),
    target_oversplit: float = 0.025,
    decay_y: float = 0.05,
    min_margin_delta: float = 0.02,
    default_ring_share: float = 5.0 / 14.0,
) -> Dict[str, object]:
    """Compute exact analytical detection/over-split rates and crossover for the boundary model."""
    ep_lo, ep_hi = e_plus
    em_lo, em_hi = e_minus

    def eval_rule(radius_fn) -> Tuple[float, float]:
        det = _no_edge_probability(radius_fn, scales, gaps, p_plus, ep_lo, ep_hi)
        ovs = _no_edge_probability(radius_fn, scales, gaps, p_minus, em_lo, em_hi)
        return det, ovs

    # 1. Pure semantic radius (H(s, z) = 1.0)
    sem_det, sem_ovs = eval_rule(lambda s, z: 1.0)

    # 2. Hard time window h (link only when z <= 1; no cross-period links at z in {1, 2, 3} with strict z < 1?
    # At gap h, z=1 permits link; gaps 2h and 3h are disconnected -> P_pm = sum_{z>1} p_pm(z) + p_pm(h)*(1-F_pm(1-s)))
    hard_det, hard_ovs = eval_rule(lambda s, z: 1.0 if z <= 1.0 else -math.inf)

    # 3. Global exponential threshold sqrt(1 - q * T(z)^2), calibrated to target_oversplit
    def glob_r(s: float, z: float, q: float) -> float:
        pen = 1.0 - 2.0 ** (-z)
        return math.sqrt(max(0.0, 1.0 - q * pen * pen))

    q_cal = brentq(
        lambda q: eval_rule(lambda s, z: glob_r(s, z, q))[1] - target_oversplit,
        0.0,
        1.0,
        xtol=1e-12,
    )
    glob_det, glob_ovs = eval_rule(lambda s, z: glob_r(s, z, q_cal))

    # 4. Fixed local margin min(1, s + c), calibrated to target_oversplit
    c_cal = brentq(
        lambda c: eval_rule(lambda s, z: min(1.0, s + c))[1] - target_oversplit,
        -0.35,
        0.35,
        xtol=1e-12,
    )
    fix_det, fix_ovs = eval_rule(lambda s, z: min(1.0, s + c_cal))

    # 5. Default local exponential decay (Eq. 6)
    loc_det, loc_ovs = eval_rule(
        lambda s, z: local_adjacency_radius(z, s, decay_y=decay_y, min_margin_delta=min_margin_delta)
    )

    # 6. Remove floor margin (delta = 0)
    no_floor_det, no_floor_ovs = eval_rule(
        lambda s, z: local_adjacency_radius(z, s, decay_y=decay_y, min_margin_delta=0.0)
    )

    # 7. Independent endpoint scale perturbations (+/- 0.025 weighted 1/4, 3/4 via min(s_i, s_j))
    pert_det = 0.0
    pert_ovs = 0.0
    for shift, w in ((-0.025, 0.75), (0.025, 0.25)):
        d_s, o_s = eval_rule(
            lambda s, z, sh=shift: min(1.0, s + sh + max(min_margin_delta, decay_y ** z))
        )
        pert_det += w * d_s
        pert_ovs += w * o_s

    # 8. Shifted continuing-coverage offset upper endpoints u in {0.035, 0.050, 0.065}
    shifted_oversplit = {}
    for u in (0.035, 0.050, 0.065):
        g = lambda a: max(a, 0.0)
        shifted_oversplit[f"{u:.3f}"] = (2.0 * g(u - 0.05) + g(u - 0.02)) / 1.20

    # 9. Matched extraction strategies (Appendix A.4 conditional over-split factors c_i)
    # Small-event factor accounts for bridge/ring topology under equal 2.50% over-splitting.
    # For 4-truss: edge deletion halves large-event over-split -> p_no_edge = 0.05, yielding
    # small detection 0.8125 * (1 - omega) (exact crossover at omega = 1/65 against 0.80).
    crossover_omega = 1.0 - (loc_det / 0.8125)
    four_truss_at_default = 0.8125 * (1.0 - default_ring_share)

    # Upper bound from Eq. (13): P_+ <= 0.75 + 2 * P_-
    upper_bound = 0.75 + 2.0 * loc_ovs

    return {
        "calibrated_q_global": q_cal,
        "calibrated_c_fixed": c_cal,
        "theoretical_upper_bound": upper_bound,
        "adjacency_rules": {
            "pure_semantic": {"small_detection": sem_det, "large_oversplit": sem_ovs},
            "hard_window_h": {"small_detection": hard_det, "large_oversplit": hard_ovs},
            "global_exponential": {"small_detection": glob_det, "large_oversplit": glob_ovs},
            "fixed_local_margin": {"small_detection": fix_det, "large_oversplit": fix_ovs},
            "local_exponential_default": {"small_detection": loc_det, "large_oversplit": loc_ovs},
        },
        "perturbations": {
            "no_floor_delta_0": {"small_detection": no_floor_det, "large_oversplit": no_floor_ovs},
            "independent_scale_noise_pm0025": {"small_detection": pert_det, "large_oversplit": pert_ovs},
            "shifted_offset_oversplit": shifted_oversplit,
        },
        "truss_crossover": {
            "crossover_omega": crossover_omega,
            "default_omega": default_ring_share,
            "four_truss_detection_at_default_omega": four_truss_at_default,
            "two_pass_detection": loc_det,
        },
    }
