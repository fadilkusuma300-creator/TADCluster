"""Run TADCluster evaluation pipelines across QA corpora, News2013, SO-Probe, and the boundary model."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from analysis import (
    SO_PROBE_PAIRS,
    evaluate_boundary_model,
    evaluate_inflection_table,
    evaluate_so_probe_rules,
)
from metrics import (
    bcubed_precision_recall_f1,
    bootstrap_paired_ci,
    evaluate_event_level,
    summarize_topics,
    wilcoxon_pvalue,
)
from tadcluster import (
    CalibrationState,
    ExtractionConfig,
    GeometryConfig,
    LocalNeighborhoodConfig,
    build_global_temporal_graph,
    build_local_temporal_graph,
    cluster_count,
    combined_distance,
    coverage,
    encode_texts,
    estimate_local_scales_chunked,
    estimate_time_scale_neighbors,
    extract_clusters,
    extract_two_pass,
    fit_calibration_state,
    fit_dbscan,
    fit_hdbscan,
    fit_st_dbscan,
    fit_tadcluster_local,
    pairwise_normalized_distance,
    set_global_seed,
    timestamps_to_days,
    transform_embeddings,
)

DATASETS = ("D2", "D1", "D3")


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration file must be a YAML mapping.")
    return cfg


def load_dataset(path: Path, require_labels: bool = False) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    required = {"id", "text", "timestamp"}
    if require_labels:
        required.add("event_label")
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    id_cols = ["source", "id"] if "source" in df.columns else ["id"]
    if df.duplicated(subset=id_cols).any():
        raise ValueError(f"{path} contains duplicate document identifiers.")
    if df["text"].isna().any() or (df["text"].astype(str).str.strip() == "").any():
        raise ValueError(f"{path} contains empty text rows.")
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if ts.isna().any():
        raise ValueError(f"{path} contains unparseable timestamps.")
    out = df.copy()
    out["timestamp"] = ts
    return out.sort_values(["timestamp", "id"]).reset_index(drop=True)


def geometry_cfg(cfg: Mapping) -> GeometryConfig:
    g = cfg["geometry"]
    return GeometryConfig(
        model_name=str(g["model_name"]),
        umap_components=int(g["umap_components"]),
        umap_neighbors=int(g["umap_neighbors"]),
        umap_metric=str(g.get("umap_metric", "cosine")),
        random_seed=int(cfg["seed"]),
        embedding_batch_size=int(g.get("embedding_batch_size", 64)),
    )


def local_cfg(cfg: Mapping) -> LocalNeighborhoodConfig:
    l = cfg["local_neighborhood"]
    return LocalNeighborhoodConfig(
        decay_y=float(l["decay_y"]),
        min_margin_delta=float(l["min_margin_delta"]),
        contemporaneous_window_ratio=float(l["contemporaneous_window_ratio"]),
        local_k=int(l["local_k"]),
        block_size=int(l["block_size"]),
    )


def extract_cfg(cfg: Mapping) -> ExtractionConfig:
    e = cfg["extraction"]
    return ExtractionConfig(
        pass1_min_degree=int(e["pass1_min_degree"]),
        pass2_min_degree=int(e["pass2_min_degree"]),
        min_cluster_size=int(e["min_cluster_size"]),
    )


def temporal_stratified_indices(
    timestamps: Sequence, fraction: float, seed: int, bins: int = 10
) -> np.ndarray:
    """Sample a fraction from each chronological bin without reading topic or event labels."""
    if not (0.0 < fraction < 1.0):
        raise ValueError("fraction must lie strictly in (0, 1).")
    n = len(timestamps)
    order = np.argsort(pd.to_datetime(timestamps, utc=True).astype("int64"), kind="stable")
    groups = np.array_split(order, min(bins, n))
    rng = np.random.default_rng(seed)
    chosen: List[int] = []
    for group in groups:
        if group.size == 0:
            continue
        count = int(round(group.size * fraction))
        count = min(group.size - 1 if group.size > 1 else 1, max(1, count))
        chosen.extend(rng.choice(group, size=count, replace=False).tolist())
    idx = np.asarray(sorted(set(chosen)), dtype=np.int64)
    target = int(round(n * fraction))
    if idx.size > target:
        idx = np.sort(rng.choice(idx, size=target, replace=False))
    elif idx.size < target:
        rem = np.setdiff1d(np.arange(n), idx, assume_unique=False)
        idx = np.sort(np.concatenate([idx, rng.choice(rem, size=target - idx.size, replace=False)]))
    return idx


def calibration_evaluation_split(
    df: pd.DataFrame, fraction: float, seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cal_idx = temporal_stratified_indices(df["timestamp"], fraction=fraction, seed=seed)
    mask = np.ones(len(df), dtype=bool)
    mask[cal_idx] = False
    eval_idx = np.flatnonzero(mask)
    return df.iloc[cal_idx].reset_index(drop=True), df.iloc[eval_idx].reset_index(drop=True)


def _calibrate(
    cal_df: pd.DataFrame,
    cfg: Mapping,
    time_scale_override: Optional[float] = None,
) -> Tuple[CalibrationState, np.ndarray, np.ndarray, np.ndarray]:
    """Encode calibration split and fit UMAP, M, h, d0, and r."""
    texts = cal_df["text"].astype(str).tolist()
    days = timestamps_to_days(cal_df["timestamp"])
    emb = encode_texts(texts, geometry_cfg(cfg))
    s = cfg["scale"]
    state, cal_coords = fit_calibration_state(
        emb,
        days,
        geom_cfg=geometry_cfg(cfg),
        percentile=float(s["half_life_percentile"]),
        sample_pairs=int(s["half_life_sample_pairs"]),
        reference_size=int(s["reference_size"]),
        kth_neighbor=int(s["kth_neighbor"]),
        radius_multiplier=float(s["radius_multiplier"]),
        time_scale_override=time_scale_override,
    )
    return state, cal_coords, days, emb


def _select_global_alpha(
    cal_texts: Sequence[str],
    cal_dist: np.ndarray,
    cal_days: np.ndarray,
    state: CalibrationState,
    cfg: Mapping,
) -> Tuple[float, List[dict]]:
    rows = []
    for alpha in [float(x) for x in cfg["selection"]["alpha_grid"]]:
        dist = combined_distance(cal_dist, cal_days, alpha=alpha, half_life=state.time_scale_days)
        labels = fit_dbscan(dist, eps=state.reference_radius, min_samples=int(cfg["dbscan"]["min_samples"]))
        m = summarize_topics(cal_texts, cal_days, labels, top_n=int(cfg["metrics"]["top_terms"]))
        rows.append({"alpha": alpha, **asdict(m)})
    valid = [r for r in rows if r["npmi"] is not None and np.isfinite(r["npmi"])]
    if not valid:
        raise RuntimeError("No valid global alpha candidate found on calibration split.")
    best = sorted(valid, key=lambda r: (-float(r["npmi"]), float(r["alpha"])))[0]
    return float(best["alpha"]), rows


def _run_bertopic(df: pd.DataFrame, cfg: Mapping, min_cluster_size: int, min_samples: int):
    from bertopic import BERTopic
    import hdbscan
    from umap import UMAP

    seed = int(cfg["seed"])
    set_global_seed(seed)
    hdb = hdbscan.HDBSCAN(
        min_cluster_size=int(min_cluster_size),
        min_samples=int(min_samples),
        cluster_selection_method=str(cfg["hdbscan"]["cluster_selection_method"]),
        metric="euclidean",
        prediction_data=False,
    )
    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed)
    model = BERTopic(
        embedding_model=str(cfg["geometry"]["model_name"]),
        umap_model=umap_model,
        hdbscan_model=hdb,
        top_n_words=int(cfg["metrics"]["top_terms"]),
        calculate_probabilities=False,
        verbose=False,
    )
    texts = df["text"].astype(str).tolist()
    topics, _ = model.fit_transform(texts)
    labels = np.asarray(topics, dtype=np.int32)
    return summarize_topics(texts, timestamps_to_days(df["timestamp"]), labels, int(cfg["metrics"]["top_terms"])), labels


def _run_fastopic(df: pd.DataFrame, cfg: Mapping, num_topics: int):
    from fastopic import FASTopic
    from topmost import Preprocess

    set_global_seed(int(cfg["seed"]))
    texts = df["text"].astype(str).tolist()
    model = FASTopic(
        int(num_topics),
        preprocess=Preprocess(),
        num_top_words=int(cfg["metrics"]["top_terms"]),
        doc_embed_model=str(cfg["geometry"]["model_name"]),
        device=str(cfg["fastopic"]["device"]),
        low_memory=bool(cfg["fastopic"]["low_memory"]),
        low_memory_batch_size=cfg["fastopic"]["low_memory_batch_size"],
        verbose=False,
    )
    _, theta = model.fit_transform(
        texts,
        epochs=int(cfg["fastopic"]["epochs"]),
        learning_rate=float(cfg["fastopic"]["learning_rate"]),
    )
    labels = np.asarray(theta).argmax(axis=1).astype(np.int32)
    return summarize_topics(texts, timestamps_to_days(df["timestamp"]), labels, int(cfg["metrics"]["top_terms"])), labels


def run_distance_comparison(data_dir: Path, output_dir: Path, cfg: Mapping, main_results: Optional[Mapping] = None) -> dict:
    """Compare step, Gaussian, and exponential penalties under RSS and additive fusion (Table 3)."""
    if main_results is None:
        main_results = _read_json(output_dir / "main_summary.json")
    results = {}
    for ds in DATASETS:
        df = load_dataset(data_dir / f"{ds}.csv")
        cal, eva = calibration_evaluation_split(df, float(cfg["selection"]["calibration_fraction"]), int(cfg["seed"]))
        state, _, _, _ = _calibrate(cal, cfg)
        eva_texts = eva["text"].astype(str).tolist()
        eva_days = timestamps_to_days(eva["timestamp"])
        eva_coords = transform_embeddings(encode_texts(eva_texts, geometry_cfg(cfg)), state)
        eva_dist, _ = pairwise_normalized_distance(eva_coords, max_distance=state.max_distance)
        alpha = float(main_results[ds]["selected_alpha"])

        variants = (
            ("semantic_only", 0.0, "exponential", "rss"),
            ("step_rss", alpha, "step", "rss"),
            ("gaussian_rss", alpha, "gaussian", "rss"),
            ("exponential_additive", alpha, "exponential", "additive"),
            ("exponential_rss", alpha, "exponential", "rss"),
        )
        rows = {}
        for name, a, pen, fus in variants:
            d_mat = combined_distance(eva_dist, eva_days, alpha=a, half_life=state.time_scale_days, penalty=pen, fusion=fus)
            labels = fit_hdbscan(
                d_mat,
                min_cluster_size=int(cfg["hdbscan"]["min_cluster_size"]),
                min_samples=int(cfg["hdbscan"]["min_samples"]),
                cluster_selection_method=str(cfg["hdbscan"]["cluster_selection_method"]),
            )
            rows[name] = asdict(summarize_topics(eva_texts, eva_days, labels, int(cfg["metrics"]["top_terms"])))
        results[ds] = rows
    _write_json(output_dir / "distance_comparison.json", results)
    return results


def run_main_comparison(data_dir: Path, output_dir: Path, cfg: Mapping) -> dict:
    """Evaluate all baselines and TADCluster variants across D2, D1, and D3 (Table 4)."""
    all_results = {}
    top_n = int(cfg["metrics"]["top_terms"])
    l_cfg = local_cfg(cfg)
    e_cfg = extract_cfg(cfg)

    for ds in DATASETS:
        df = load_dataset(data_dir / f"{ds}.csv")
        cal, eva = calibration_evaluation_split(df, float(cfg["selection"]["calibration_fraction"]), int(cfg["seed"]))
        cal_texts = cal["text"].astype(str).tolist()
        state, cal_coords, cal_days, _ = _calibrate(cal, cfg)
        cal_dist, _ = pairwise_normalized_distance(cal_coords, max_distance=state.max_distance)
        alpha, alpha_traj = _select_global_alpha(cal_texts, cal_dist, cal_days, state, cfg)

        eva_texts = eva["text"].astype(str).tolist()
        eva_days = timestamps_to_days(eva["timestamp"])
        eva_coords = transform_embeddings(encode_texts(eva_texts, geometry_cfg(cfg)), state)
        eva_dist, _ = pairwise_normalized_distance(eva_coords, max_distance=state.max_distance)

        global_dist = combined_distance(eva_dist, eva_days, alpha=alpha, half_life=state.time_scale_days)
        hdb_sem = fit_hdbscan(eva_dist, 5, 5, str(cfg["hdbscan"]["cluster_selection_method"]))
        bt_p = cfg["selection"]["bertopic_params"][ds]
        bert_m, _ = _run_bertopic(eva, cfg, int(bt_p["min_cluster_size"]), int(bt_p["min_samples"]))
        fast_m, _ = _run_fastopic(eva, cfg, int(cfg["selection"]["fastopic_topics"][ds]))
        st_labels = fit_st_dbscan(
            eva_coords,
            eva_days,
            max_distance=state.max_distance,
            reference_radius=state.reference_radius,
            time_window_days=state.time_scale_days,
            min_samples=int(cfg["dbscan"]["min_samples"]),
            block_size=l_cfg.block_size,
        )
        tad_db = fit_dbscan(global_dist, state.reference_radius, int(cfg["dbscan"]["min_samples"]))
        tad_hdb = fit_hdbscan(global_dist, 5, 5, str(cfg["hdbscan"]["cluster_selection_method"]))
        g_global = build_global_temporal_graph(
            eva_coords,
            eva_days,
            max_distance=state.max_distance,
            reference_radius=state.reference_radius,
            time_scale_days=state.time_scale_days,
            alpha=alpha,
            block_size=l_cfg.block_size,
        )
        tad_g2r, _ = extract_two_pass(g_global, e_cfg)
        tad_local, pass_stats, _ = fit_tadcluster_local(
            eva_coords,
            eva_days,
            max_distance=state.max_distance,
            reference_radius=state.reference_radius,
            time_scale_days=state.time_scale_days,
            local_cfg=l_cfg,
            extract_cfg=e_cfg,
        )

        all_results[ds] = {
            "calibration": {
                "cal_size": len(cal),
                "eval_size": len(eva),
                "time_scale_days": state.time_scale_days,
                "d0": state.d0,
                "reference_radius": state.reference_radius,
                "selected_alpha": alpha,
                "alpha_trajectory": alpha_traj,
            },
            "selected_alpha": alpha,
            "two_pass_stats": pass_stats,
            "methods": {
                "HDBSCAN": asdict(summarize_topics(eva_texts, eva_days, hdb_sem, top_n)),
                "BERTopic-HDBSCAN": asdict(bert_m),
                "FASTopic": asdict(fast_m),
                "ST-DBSCAN": asdict(summarize_topics(eva_texts, eva_days, st_labels, top_n)),
                "TADCluster-DBSCAN": asdict(summarize_topics(eva_texts, eva_days, tad_db, top_n)),
                "TADCluster-HDBSCAN": asdict(summarize_topics(eva_texts, eva_days, tad_hdb, top_n)),
                "TADCluster-Global-2R": asdict(summarize_topics(eva_texts, eva_days, tad_g2r, top_n)),
                "TADCluster-Local": asdict(summarize_topics(eva_texts, eva_days, tad_local, top_n)),
            },
        }
        _write_json(output_dir / f"main_{ds}.json", all_results[ds])
    _write_json(output_dir / "main_summary.json", all_results)
    return all_results


def _match_semantic_hdbscan(
    eva_texts: Sequence[str],
    eva_dist: np.ndarray,
    eva_days: np.ndarray,
    target_k: int,
    target_cov: float,
    cfg: Mapping,
) -> dict:
    """Select the lowest-TDisp pure-semantic HDBSCAN within cluster-count and coverage tolerances."""
    max_k_rel = float(cfg["matched"]["max_cluster_rel_diff"])
    max_cov_diff = float(cfg["matched"]["max_coverage_abs_diff"])
    method = str(cfg["hdbscan"]["cluster_selection_method"])
    top_n = int(cfg["metrics"]["top_terms"])

    feasible = []
    for mcs in cfg["matched"]["min_cluster_size"]:
        for ms in cfg["matched"]["min_samples"]:
            labels = fit_hdbscan(eva_dist, int(mcs), int(ms), method)
            k = cluster_count(labels)
            cov = coverage(labels)
            if k == 0:
                continue
            if abs(k - target_k) / max(1, target_k) <= max_k_rel and abs(cov - target_cov) <= max_cov_diff:
                m = summarize_topics(eva_texts, eva_days, labels, top_n)
                if m.tdisp_days is not None:
                    feasible.append({"min_cluster_size": int(mcs), "min_samples": int(ms), **asdict(m)})
    if not feasible:
        return {"matched": False}
    best = sorted(feasible, key=lambda r: (float(r["tdisp_days"]), r["min_cluster_size"], r["min_samples"]))[0]
    return {"matched": True, **best}


def run_matched_controls(data_dir: Path, output_dir: Path, cfg: Mapping, main_results: Optional[Mapping] = None) -> dict:
    """Match pure-semantic HDBSCAN controls against TADCluster-DBSCAN and TADCluster-Local (Table 5)."""
    if main_results is None:
        main_results = _read_json(output_dir / "main_summary.json")
    results = {}
    for ds in DATASETS:
        df = load_dataset(data_dir / f"{ds}.csv")
        cal, eva = calibration_evaluation_split(df, float(cfg["selection"]["calibration_fraction"]), int(cfg["seed"]))
        state, _, _, _ = _calibrate(cal, cfg)
        eva_texts = eva["text"].astype(str).tolist()
        eva_days = timestamps_to_days(eva["timestamp"])
        eva_coords = transform_embeddings(encode_texts(eva_texts, geometry_cfg(cfg)), state)
        eva_dist, _ = pairwise_normalized_distance(eva_coords, max_distance=state.max_distance)

        db_res = main_results[ds]["methods"]["TADCluster-DBSCAN"]
        loc_res = main_results[ds]["methods"]["TADCluster-Local"]
        results[ds] = {
            "control_A_for_TADCluster_DBSCAN": _match_semantic_hdbscan(
                eva_texts, eva_dist, eva_days, int(db_res["clusters"]), float(db_res["coverage"]), cfg
            ),
            "control_B_for_TADCluster_Local": _match_semantic_hdbscan(
                eva_texts, eva_dist, eva_days, int(loc_res["clusters"]), float(loc_res["coverage"]), cfg
            ),
        }
    _write_json(output_dir / "matched_controls.json", results)
    return results


def run_time_scale_comparison(data_dir: Path, output_dir: Path, cfg: Mapping) -> dict:
    """Compare fixed 30-day, 20th-percentile, and semantic-neighbor time scales."""
    results = {}
    for ds in DATASETS:
        df = load_dataset(data_dir / f"{ds}.csv")
        cal, eva = calibration_evaluation_split(df, float(cfg["selection"]["calibration_fraction"]), int(cfg["seed"]))
        cal_texts = cal["text"].astype(str).tolist()
        cal_days = timestamps_to_days(cal["timestamp"])
        cal_emb = encode_texts(cal_texts, geometry_cfg(cfg))
        eva_texts = eva["text"].astype(str).tolist()
        eva_days = timestamps_to_days(eva["timestamp"])
        eva_emb = encode_texts(eva_texts, geometry_cfg(cfg))

        # Fit base geometry once to compute semantic-neighbor time scale cleanly.
        base_state, base_coords = fit_calibration_state(cal_emb, cal_days, geometry_cfg(cfg))
        base_dist, _ = pairwise_normalized_distance(base_coords, max_distance=base_state.max_distance)
        h_map = {
            "fixed30": float(cfg["scale"]["half_life_fixed_days"]),
            "percentile20": base_state.time_scale_days,
            "semantic_neighbors": estimate_time_scale_neighbors(cal_days, base_dist, int(cfg["dbscan"]["min_samples"])),
        }
        rows = {}
        for name, h_val in h_map.items():
            state = CalibrationState(
                umap_model=base_state.umap_model,
                max_distance=base_state.max_distance,
                time_scale_days=h_val,
                d0=base_state.d0,
                reference_radius=base_state.reference_radius,
            )
            alpha, _ = _select_global_alpha(cal_texts, base_dist, cal_days, state, cfg)
            eva_coords = transform_embeddings(eva_emb, state)
            eva_dist, _ = pairwise_normalized_distance(eva_coords, max_distance=state.max_distance)
            d_mat = combined_distance(eva_dist, eva_days, alpha=alpha, half_life=h_val)
            labels = fit_dbscan(d_mat, state.reference_radius, int(cfg["dbscan"]["min_samples"]))
            m = summarize_topics(eva_texts, eva_days, labels, int(cfg["metrics"]["top_terms"]))
            rows[name] = {"half_life_days": h_val, "selected_alpha": alpha, **asdict(m)}
        results[ds] = rows
    _write_json(output_dir / "time_scale_comparison.json", results)
    return results


def run_repeated_subsampling(data_dir: Path, output_dir: Path, cfg: Mapping) -> dict:
    """Run 30 paired time-stratified subsamples with bootstrap CI and Wilcoxon test (Table 6)."""
    repeats = int(cfg["statistics"]["repeats"])
    l_cfg = local_cfg(cfg)
    e_cfg = extract_cfg(cfg)
    top_n = int(cfg["metrics"]["top_terms"])
    out = {}

    for ds in DATASETS:
        full = load_dataset(data_dir / f"{ds}.csv")
        cmp_name = str(cfg["statistics"]["comparators"][ds])
        stats_rows: Dict[str, List[float]] = {"TADCluster-DBSCAN": [], "TADCluster-Local": [], cmp_name: []}

        for rep in range(repeats):
            idx = temporal_stratified_indices(
                full["timestamp"],
                fraction=float(cfg["statistics"]["resample_fraction"]),
                seed=int(cfg["seed"]) + 1000 + rep,
            )
            sample = full.iloc[idx].reset_index(drop=True)
            cal, eva = calibration_evaluation_split(
                sample, float(cfg["selection"]["calibration_fraction"]), int(cfg["seed"]) + 2000 + rep
            )
            cal_texts = cal["text"].astype(str).tolist()
            state, cal_coords, cal_days, _ = _calibrate(cal, cfg)
            cal_dist, _ = pairwise_normalized_distance(cal_coords, max_distance=state.max_distance)
            alpha, _ = _select_global_alpha(cal_texts, cal_dist, cal_days, state, cfg)

            eva_texts = eva["text"].astype(str).tolist()
            eva_days = timestamps_to_days(eva["timestamp"])
            eva_coords = transform_embeddings(encode_texts(eva_texts, geometry_cfg(cfg)), state)
            eva_dist, _ = pairwise_normalized_distance(eva_coords, max_distance=state.max_distance)

            global_d = combined_distance(eva_dist, eva_days, alpha=alpha, half_life=state.time_scale_days)
            m_db = summarize_topics(eva_texts, eva_days, fit_dbscan(global_d, state.reference_radius, 5), top_n)
            loc_labels, _, _ = fit_tadcluster_local(
                eva_coords, eva_days, state.max_distance, state.reference_radius, state.time_scale_days, l_cfg, e_cfg
            )
            m_loc = summarize_topics(eva_texts, eva_days, loc_labels, top_n)

            if cmp_name == "FASTopic":
                m_cmp, _ = _run_fastopic(eva, cfg, int(cfg["selection"]["fastopic_topics"][ds]))
            elif cmp_name == "HDBSCAN":
                m_cmp = summarize_topics(
                    eva_texts, eva_days, fit_hdbscan(eva_dist, 5, 5, str(cfg["hdbscan"]["cluster_selection_method"])), top_n
                )
            else:
                raise ValueError(f"Unsupported comparator: {cmp_name}")

            if m_db.npmi is None or m_loc.npmi is None or m_cmp.npmi is None:
                raise RuntimeError(f"{ds} repeat {rep + 1}: degenerate NPMI score.")
            stats_rows["TADCluster-DBSCAN"].append(float(m_db.npmi))
            stats_rows["TADCluster-Local"].append(float(m_loc.npmi))
            stats_rows[cmp_name].append(float(m_cmp.npmi))

        cmp_arr = np.asarray(stats_rows[cmp_name])
        ds_summary = {}
        for variant in ("TADCluster-DBSCAN", "TADCluster-Local"):
            var_arr = np.asarray(stats_rows[variant])
            diff = var_arr - cmp_arr
            lo, hi = bootstrap_paired_ci(diff, int(cfg["seed"]), int(cfg["statistics"]["bootstrap_samples"]))
            ds_summary[variant] = {
                "baseline": cmp_name,
                "variant_mean": float(np.mean(var_arr)),
                "variant_std": float(np.std(var_arr, ddof=1)),
                "baseline_mean": float(np.mean(cmp_arr)),
                "baseline_std": float(np.std(cmp_arr, ddof=1)),
                "paired_diff_mean": float(np.mean(diff)),
                "bootstrap_95_ci": [lo, hi],
                "wilcoxon_p": wilcoxon_pvalue(diff),
            }
        out[ds] = ds_summary
    _write_json(output_dir / "repeated_subsampling.json", out)
    return out


def _score_news_labels(y_true: np.ndarray, y_pred: np.ndarray, cfg: Mapping) -> dict:
    p, r, f1 = bcubed_precision_recall_f1(y_true, y_pred)
    ev = evaluate_event_level(
        y_true,
        y_pred,
        iou_threshold=float(cfg["metrics"]["small_event_iou"]),
        split_fraction=float(cfg["metrics"]["large_event_split_frac"]),
        low_retention_threshold=float(cfg["metrics"]["large_event_low_retention"]),
    )
    return {
        "bcubed_precision": p,
        "bcubed_recall": r,
        "bcubed_f1": f1,
        "clusters": cluster_count(y_pred),
        "coverage": coverage(y_pred),
        **asdict(ev),
    }


def run_news2013(data_dir: Path, output_dir: Path, cfg: Mapping) -> dict:
    """Evaluate document-level and event-level performance on News2013 (Tables 7 & 8)."""
    train = load_dataset(data_dir / "news2013_train.csv", require_labels=True)
    test = load_dataset(data_dir / "news2013_test.csv", require_labels=True)
    l_cfg = local_cfg(cfg)
    e_cfg = extract_cfg(cfg)

    cal_texts = train["text"].astype(str).tolist()
    state, cal_coords, cal_days, _ = _calibrate(train, cfg)
    cal_dist, _ = pairwise_normalized_distance(cal_coords, max_distance=state.max_distance)
    alpha, _ = _select_global_alpha(cal_texts, cal_dist, cal_days, state, cfg)

    test_texts = test["text"].astype(str).tolist()
    test_days = timestamps_to_days(test["timestamp"])
    test_coords = transform_embeddings(encode_texts(test_texts, geometry_cfg(cfg)), state)
    test_dist, _ = pairwise_normalized_distance(test_coords, max_distance=state.max_distance)
    y_true = test["event_label"].astype(str).to_numpy()

    g_global = build_global_temporal_graph(
        test_coords, test_days, state.max_distance, state.reference_radius, state.time_scale_days, alpha, l_cfg.block_size
    )
    g_local, _ = build_local_temporal_graph(
        test_coords, test_days, state.max_distance, state.reference_radius, state.time_scale_days, l_cfg
    )
    global_d = combined_distance(test_dist, test_days, alpha=alpha, half_life=state.time_scale_days)
    hdb_method = str(cfg["hdbscan"]["cluster_selection_method"])

    results = {
        "calibration": {
            "time_scale_days": state.time_scale_days,
            "d0": state.d0,
            "reference_radius": state.reference_radius,
            "selected_alpha": alpha,
        },
        "methods": {
            "SBERT_HDBSCAN": _score_news_labels(y_true, fit_hdbscan(test_dist, 5, 5, hdb_method), cfg),
            "ST_DBSCAN": _score_news_labels(
                y_true,
                fit_st_dbscan(test_coords, test_days, state.max_distance, state.reference_radius, state.time_scale_days, 5, l_cfg.block_size),
                cfg,
            ),
            "TADCluster_HDBSCAN": _score_news_labels(y_true, fit_hdbscan(global_d, 5, 5, hdb_method), cfg),
            "Global_first_pass": _score_news_labels(y_true, extract_clusters(g_global, "first_pass", e_cfg), cfg),
            "Global_two_pass": _score_news_labels(y_true, extract_clusters(g_global, "two_pass", e_cfg), cfg),
            "Local_first_pass": _score_news_labels(y_true, extract_clusters(g_local, "first_pass", e_cfg), cfg),
            "Local_global_threshold": _score_news_labels(y_true, extract_clusters(g_local, "global_threshold", e_cfg), cfg),
            "Local_5_truss": _score_news_labels(y_true, extract_clusters(g_local, "5_truss", e_cfg), cfg),
            "Local_4_truss": _score_news_labels(y_true, extract_clusters(g_local, "4_truss", e_cfg), cfg),
            "Local_cut_vertex": _score_news_labels(y_true, extract_clusters(g_local, "cut_vertex", e_cfg), cfg),
            "TADCluster_Local": _score_news_labels(y_true, extract_clusters(g_local, "two_pass", e_cfg), cfg),
        },
    }
    _write_json(output_dir / "news2013.json", results)
    return results


def run_sensitivity(data_dir: Path, output_dir: Path, cfg: Mapping) -> dict:
    """Evaluate single-parameter perturbations of (y, delta, window_ratio) on News2013 (Table 12)."""
    train = load_dataset(data_dir / "news2013_train.csv", require_labels=True)
    test = load_dataset(data_dir / "news2013_test.csv", require_labels=True)
    state, _, _, _ = _calibrate(train, cfg)
    test_texts = test["text"].astype(str).tolist()
    test_days = timestamps_to_days(test["timestamp"])
    test_coords = transform_embeddings(encode_texts(test_texts, geometry_cfg(cfg)), state)
    y_true = test["event_label"].astype(str).to_numpy()
    e_cfg = extract_cfg(cfg)
    base_l = local_cfg(cfg)

    rows = []
    for y_val, d_val in cfg["sensitivity"]["decay_pairs"]:
        lc = LocalNeighborhoodConfig(
            decay_y=float(y_val),
            min_margin_delta=float(d_val),
            contemporaneous_window_ratio=base_l.contemporaneous_window_ratio,
            local_k=base_l.local_k,
            block_size=base_l.block_size,
        )
        labels, _, _ = fit_tadcluster_local(
            test_coords, test_days, state.max_distance, state.reference_radius, state.time_scale_days, lc, e_cfg
        )
        rows.append({"y": float(y_val), "delta": float(d_val), "window_ratio": lc.contemporaneous_window_ratio, **_score_news_labels(y_true, labels, cfg)})

    for w_ratio in cfg["sensitivity"]["window_ratios"]:
        if abs(float(w_ratio) - base_l.contemporaneous_window_ratio) < 1e-9:
            continue
        lc = LocalNeighborhoodConfig(
            decay_y=base_l.decay_y,
            min_margin_delta=base_l.min_margin_delta,
            contemporaneous_window_ratio=float(w_ratio),
            local_k=base_l.local_k,
            block_size=base_l.block_size,
        )
        labels, _, _ = fit_tadcluster_local(
            test_coords, test_days, state.max_distance, state.reference_radius, state.time_scale_days, lc, e_cfg
        )
        rows.append({"y": lc.decay_y, "delta": lc.min_margin_delta, "window_ratio": float(w_ratio), **_score_news_labels(y_true, labels, cfg)})

    out = {"news2013_sensitivity": rows}
    _write_json(output_dir / "sensitivity.json", out)
    return out


def run_so_probe(data_dir: Path, output_dir: Path, cfg: Mapping) -> dict:
    """Evaluate direct pairwise adjacency on SO-Probe using D3 calibration geometry (Tables 9-11)."""
    d3 = load_dataset(data_dir / "D3.csv")
    probe_df = load_dataset(data_dir / "so_probe_posts.csv")
    cal, _ = calibration_evaluation_split(d3, float(cfg["selection"]["calibration_fraction"]), int(cfg["seed"]))
    state, _, _, _ = _calibrate(cal, cfg)

    sp = cfg["so_probe"]
    h_days = float(sp["time_scale_days"])
    radius = float(sp["reference_radius"])
    l_cfg = local_cfg(cfg)

    probe_texts = probe_df["text"].astype(str).tolist()
    probe_coords = transform_embeddings(encode_texts(probe_texts, geometry_cfg(cfg)), state)
    probe_days = timestamps_to_days(probe_df["timestamp"])
    id_to_idx = {str(pid): idx for idx, pid in enumerate(probe_df["id"].astype(str))}

    scales = estimate_local_scales_chunked(
        probe_coords,
        probe_days,
        max_distance=state.max_distance,
        reference_radius=radius,
        time_scale_days=h_days,
        window_ratio=l_cfg.contemporaneous_window_ratio,
        local_k=l_cfg.local_k,
        block_size=l_cfg.block_size,
    )
    d_over_r: Dict[str, float] = {}
    local_scales: Dict[str, float] = {}
    for p in SO_PROBE_PAIRS:
        i = id_to_idx[str(p.earlier_id)]
        j = id_to_idx[str(p.later_id)]
        dist = float(np.linalg.norm(probe_coords[i] - probe_coords[j]) / state.max_distance)
        d_over_r[p.pair_id] = dist / radius
        avail = [s for s in (scales[i], scales[j]) if np.isfinite(s)]
        if not avail:
            raise RuntimeError(f"SO-Probe pair {p.pair_id} lacks contemporaneous local scales.")
        local_scales[p.pair_id] = min(avail)

    result = evaluate_so_probe_rules(
        d_over_r=d_over_r,
        local_scales=local_scales,
        time_scale_days=h_days,
        reference_radius=radius,
        global_alpha=float(sp["global_alpha"]),
        decay_y=l_cfg.decay_y,
        min_margin_delta=l_cfg.min_margin_delta,
    )
    result["inflection_table"] = evaluate_inflection_table(
        [(float(y), float(d)) for y, d in cfg["sensitivity"]["decay_pairs"]],
        d3_time_scale=h_days,
        news_time_scale=4.9,
    )
    _write_json(output_dir / "so_probe.json", result)
    return result


def run_boundary_analysis(output_dir: Path, cfg: Mapping) -> dict:
    """Evaluate the analytical stratified boundary model (Table 13 & Fig. 5)."""
    bm = cfg["boundary_model"]
    l_cfg = local_cfg(cfg)
    result = evaluate_boundary_model(
        scales=tuple(float(x) for x in bm["local_scales"]),
        gaps=tuple(float(x) for x in bm["gap_ratios"]),
        p_plus=tuple(float(x) for x in bm["p_plus"]),
        p_minus=tuple(float(x) for x in bm["p_minus"]),
        e_plus=(float(bm["e_plus"][0]), float(bm["e_plus"][1])),
        e_minus=(float(bm["e_minus"][0]), float(bm["e_minus"][1])),
        target_oversplit=float(bm["target_oversplit"]),
        decay_y=l_cfg.decay_y,
        min_margin_delta=l_cfg.min_margin_delta,
        default_ring_share=float(bm["default_ring_share"]),
    )
    _write_json(output_dir / "boundary_model.json", result)
    return result


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, allow_nan=False)


def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--only",
        choices=(
            "main",
            "distance",
            "matched",
            "half-life",
            "repeated",
            "news2013",
            "sensitivity",
            "so-probe",
            "boundary",
            "all",
        ),
        default="all",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    target = args.only
    if target == "main":
        run_main_comparison(args.data_dir, args.output_dir, cfg)
    elif target == "distance":
        run_distance_comparison(args.data_dir, args.output_dir, cfg)
    elif target == "matched":
        run_matched_controls(args.data_dir, args.output_dir, cfg)
    elif target == "half-life":
        run_time_scale_comparison(args.data_dir, args.output_dir, cfg)
    elif target == "repeated":
        run_repeated_subsampling(args.data_dir, args.output_dir, cfg)
    elif target == "news2013":
        run_news2013(args.data_dir, args.output_dir, cfg)
    elif target == "sensitivity":
        run_sensitivity(args.data_dir, args.output_dir, cfg)
    elif target == "so-probe":
        run_so_probe(args.data_dir, args.output_dir, cfg)
    elif target == "boundary":
        run_boundary_analysis(args.output_dir, cfg)
    else:
        main_res = run_main_comparison(args.data_dir, args.output_dir, cfg)
        run_distance_comparison(args.data_dir, args.output_dir, cfg, main_res)
        run_matched_controls(args.data_dir, args.output_dir, cfg, main_res)
        run_time_scale_comparison(args.data_dir, args.output_dir, cfg)
        run_repeated_subsampling(args.data_dir, args.output_dir, cfg)
        run_news2013(args.data_dir, args.output_dir, cfg)
        run_sensitivity(args.data_dir, args.output_dir, cfg)
        run_so_probe(args.data_dir, args.output_dir, cfg)
        run_boundary_analysis(args.output_dir, cfg)


if __name__ == "__main__":
    main()
