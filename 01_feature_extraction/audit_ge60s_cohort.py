#!/usr/bin/env python3
"""Read-only audit of measurement support in the >=60 s V1 cohort.

This script never imports or calls the frozen feature implementations, never
reads clinical/outcome data, never retracks a video, and never modifies V1
outputs. It summarizes only artifacts already written by the frozen pipeline.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


S_RANGE = (0.2, 0.8)
EPS = 1e-6
IGNORED_OUTPUT_COMPONENTS = {"outputs", "figures", "reports_private", "cache", "tracking_outputs"}


def text(value: Any) -> str:
    if value is None:
        return ""
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and bool(missing):
            return ""
    except Exception:
        pass
    return str(value).strip()


def finite_float(value: Any, default: float = math.nan) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return False
    return text(value).lower() in {"1", "true", "yes", "y", "t"}


def json_load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
    return obj if isinstance(obj, dict) else {}


def read_csv_ids(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    data = pd.read_csv(path, dtype={"case_id": str})
    if "case_id" in data.columns:
        data["case_id"] = data["case_id"].astype("string").str.strip()
    return data


def resolve_manifest_path(raw: Any, manifest_dir: Path) -> Path | None:
    value = text(raw)
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = manifest_dir / path
    return path.resolve()


def load_npz(path: Path | None) -> dict[str, np.ndarray]:
    if path is None or not path.is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}
    except Exception:
        return {}


def normalized_time_factor(raw: Any) -> tuple[float, bool, bool]:
    if not text(raw):
        return 1.0, False, False
    value = finite_float(raw)
    if not math.isfinite(value) or value <= 0:
        return math.nan, False, True
    return value, abs(value - 1.0) > EPS, False


def _interval_blocks(mask: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> list[tuple[int, int]]:
    mask = np.asarray(mask, bool)
    starts = np.asarray(starts, float)
    ends = np.asarray(ends, float)
    if mask.ndim != 1 or starts.shape != mask.shape or ends.shape != mask.shape:
        raise ValueError("mask/start/end shape mismatch")
    blocks: list[tuple[int, int]] = []
    begin: int | None = None
    previous: int | None = None
    for index, keep in enumerate(mask):
        if not keep:
            if begin is not None and previous is not None:
                blocks.append((begin, previous + 1))
            begin = previous = None
            continue
        if begin is None:
            begin = previous = index
            continue
        assert previous is not None
        if starts[index] > ends[previous] + EPS:
            blocks.append((begin, previous + 1))
            begin = index
        previous = index
    if begin is not None and previous is not None:
        blocks.append((begin, previous + 1))
    return blocks


def longest_run_seconds(mask: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> float:
    blocks = _interval_blocks(mask, starts, ends)
    if not blocks:
        return math.nan
    return float(max(ends[stop - 1] - starts[begin] for begin, stop in blocks))


def union_seconds(mask: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> float:
    intervals = [(float(starts[a]), float(ends[b - 1])) for a, b in _interval_blocks(mask, starts, ends)]
    if not intervals:
        return math.nan
    intervals.sort()
    left, right = intervals[0]
    total = 0.0
    for next_left, next_right in intervals[1:]:
        if next_left <= right + EPS:
            right = max(right, next_right)
        else:
            total += right - left
            left, right = next_left, next_right
    return float(total + right - left)


def greedy_nonoverlap_count(windows: Iterable[tuple[float, float]]) -> int:
    unique = sorted({
        (float(a), float(b))
        for a, b in windows
        if math.isfinite(float(a)) and math.isfinite(float(b)) and b > a
    })
    count = 0
    last_end = -math.inf
    for start, end in unique:
        if start >= last_end - EPS:
            count += 1
            last_end = end
    return count


def mode_int(values: Iterable[Any]) -> tuple[float, bool]:
    cleaned = [int(v) for v in values if math.isfinite(finite_float(v))]
    if not cleaned:
        return math.nan, False
    counts = Counter(cleaned)
    maximum = max(counts.values())
    candidates = sorted(value for value, count in counts.items() if count == maximum)
    return float(candidates[0]), len(counts) > 1


def parity_label(value: Any) -> str:
    number = finite_float(value)
    if not math.isfinite(number):
        return ""
    return "even" if int(round(number)) % 2 == 0 else "odd"


def boundary_hit(values: Iterable[Any], boundary: float) -> bool | None:
    finite = [finite_float(v) for v in values]
    finite = [v for v in finite if math.isfinite(v)]
    if not finite:
        return None
    return bool(any(abs(v - boundary) < EPS for v in finite))


def quantile(values: Iterable[Any], q: float) -> float:
    arr = np.asarray([finite_float(v) for v in values], float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, q)) if len(arr) else math.nan


def numeric_summary(values: Iterable[Any]) -> dict[str, Any]:
    arr = np.asarray([finite_float(v) for v in values], float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return {"n": 0, "p10": None, "p25": None, "p50": None, "p75": None, "p90": None, "min": None, "max": None}
    return {
        "n": int(len(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "p25": float(np.quantile(arr, 0.25)),
        "p50": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "p90": float(np.quantile(arr, 0.90)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def spearman(x: Iterable[Any], y: Iterable[Any]) -> float | None:
    pairs = [(finite_float(a), finite_float(b)) for a, b in zip(x, y)]
    pairs = [(a, b) for a, b in pairs if math.isfinite(a) and math.isfinite(b)]
    if len(pairs) < 3:
        return None
    xa = pd.Series([a for a, _ in pairs], dtype=float).rank(method="average")
    ya = pd.Series([b for _, b in pairs], dtype=float).rank(method="average")
    if xa.nunique() < 2 or ya.nunique() < 2:
        return None
    value = xa.corr(ya)
    return float(value) if pd.notna(value) else None


def proportion(mask: Iterable[Any]) -> dict[str, Any]:
    vals = [bool(v) for v in mask]
    return {"n": len(vals), "count": int(sum(vals)), "proportion": (float(np.mean(vals)) if vals else None)}


def safe_divide(numerator: Any, denominator: Any) -> float:
    a, b = finite_float(numerator), finite_float(denominator)
    if not math.isfinite(a) or not math.isfinite(b) or abs(b) <= 1e-15:
        return math.nan
    return float(a / b)


def load_manifest(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, dtype={"case_id": str})
    if "case_id" not in data.columns:
        raise ValueError("manifest.csv must contain case_id")
    data["case_id"] = data["case_id"].astype("string").str.strip()
    if data["case_id"].isna().any() or data["case_id"].eq("").any():
        raise ValueError("manifest contains empty case_id")
    if data["case_id"].duplicated().any():
        raise ValueError("manifest contains duplicate case_id")
    return data


def load_final_features(work_dir: Path) -> pd.DataFrame:
    path = work_dir / "FINAL_DYNAMIC_FEATURES.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return read_csv_ids(path)


def load_r2_artifacts(work_dir: Path) -> dict[str, pd.DataFrame]:
    r2 = work_dir / "r2"
    out = {
        "validation": read_csv_ids(r2 / "input_validation.csv"),
        "longitudinal": pd.DataFrame(),
        "consensus": pd.DataFrame(),
        "main": pd.DataFrame(),
    }
    lock = r2 / "r2_successful_inputs.sha256"
    if not lock.is_file():
        return out
    fingerprint = lock.read_text(encoding="ascii").strip()
    if not fingerprint:
        return out
    downstream = r2 / "downstream" / fingerprint
    out["longitudinal"] = read_csv_ids(downstream / "longitudinal_run" / "longitudinal_region_frequency.csv")
    out["consensus"] = read_csv_ids(downstream / "medium_consensus_run" / "medium_consensus_details.csv")
    out["main"] = read_csv_ids(downstream / "frozen_model_inputs" / "main.csv")
    return out


def row_for_case(data: pd.DataFrame, case_id: str) -> dict[str, Any]:
    if data.empty or "case_id" not in data.columns:
        return {}
    matched = data.loc[data["case_id"].astype(str) == case_id]
    return {} if matched.empty else matched.iloc[0].to_dict()


def subset_case(data: pd.DataFrame, case_id: str) -> pd.DataFrame:
    if data.empty or "case_id" not in data.columns:
        return pd.DataFrame(columns=data.columns)
    return data.loc[data["case_id"].astype(str) == case_id].copy()


def locate_spacetime(case_dir: Path, final_row: dict[str, Any], manifest_row: dict[str, Any], manifest_dir: Path) -> Path | None:
    candidates: list[Path | None] = [case_dir / "a0" / "spacetime_2s.npz"]
    cached = text(final_row.get("a0_cache_path"))
    candidates.append(Path(cached) if cached else None)
    candidates.append(resolve_manifest_path(manifest_row.get("a0_spacetime_cache"), manifest_dir))
    for path in candidates:
        if path is not None and path.is_file():
            return path.resolve()
    return None


def duration_from_video_metadata(path: Path | None, factor: float) -> float:
    if path is None or not path.is_file() or not math.isfinite(factor):
        return math.nan
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                return math.nan
            frames = finite_float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = finite_float(cap.get(cv2.CAP_PROP_FPS))
        finally:
            cap.release()
        if frames >= 2 and fps > 0:
            return float((frames - 1) / fps * factor)
    except Exception:
        pass
    return math.nan


def raw_duration(final_row: dict[str, Any], r2_validation_row: dict[str, Any], maps: dict[str, np.ndarray], video: Path | None, factor: float) -> tuple[float, str]:
    decoded = finite_float(final_row.get("decoded_video_span_s"))
    if decoded > 0:
        return decoded, "final_dynamic_row.decoded_video_span_s"
    frames = finite_float(r2_validation_row.get("frame_count"))
    fps = finite_float(r2_validation_row.get("fps"))
    if frames >= 2 and fps > 0 and math.isfinite(factor):
        return float((frames - 1) / fps * factor), "r2_input_validation.frame_count_fps_time_factor"
    if "interval_start_s" in maps and "interval_end_s" in maps:
        starts = np.asarray(maps["interval_start_s"], float)
        ends = np.asarray(maps["interval_end_s"], float)
        if len(starts) and starts.shape == ends.shape and np.isfinite(starts).all() and np.isfinite(ends).all():
            span = float(ends[-1] - starts[0])
            if span > 0:
                return span, "spacetime_2s.interval_span"
    meta = duration_from_video_metadata(video, factor)
    if math.isfinite(meta) and meta > 0:
        return meta, "video_metadata.frame_count_fps_time_factor"
    return math.nan, "unavailable"


def audit_a0(maps: dict[str, np.ndarray]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "a0_section_median_longest_run_s": math.nan,
        "a0_ant_complete_longest_run_s": math.nan,
        "a0_post_complete_longest_run_s": math.nan,
        "a0_bilateral_complete_longest_run_s": math.nan,
        "a0_bilateral_complete_union_s": math.nan,
        "a0_raw_valid_fraction": math.nan,
    }
    needed = {"A", "valid_mask", "s", "interval_start_s", "interval_end_s"}
    if not needed.issubset(maps):
        return result
    a = np.asarray(maps["A"], float)
    valid = np.asarray(maps["valid_mask"], bool)
    s = np.asarray(maps["s"], float)
    starts = np.asarray(maps["interval_start_s"], float)
    ends = np.asarray(maps["interval_end_s"], float)
    if a.shape != valid.shape or a.ndim != 3 or a.shape[1] != 2 or a.shape[2] != len(s) or a.shape[0] != len(starts) or starts.shape != ends.shape:
        return result
    ids = np.flatnonzero((s >= S_RANGE[0]) & (s <= S_RANGE[1]))
    if len(ids) == 0:
        return result
    good = valid[:, :, ids] & np.isfinite(a[:, :, ids])
    result["a0_raw_valid_fraction"] = float(good.mean())
    per_section = [
        longest_run_seconds(good[:, wall, section], starts, ends)
        for wall in (0, 1) for section in range(good.shape[2])
    ]
    finite_runs = [v for v in per_section if math.isfinite(v)]
    result["a0_section_median_longest_run_s"] = float(np.median(finite_runs)) if finite_runs else math.nan
    ant = good[:, 0, :].all(axis=1)
    post = good[:, 1, :].all(axis=1)
    bilateral = good.all(axis=(1, 2))
    result["a0_ant_complete_longest_run_s"] = longest_run_seconds(ant, starts, ends)
    result["a0_post_complete_longest_run_s"] = longest_run_seconds(post, starts, ends)
    result["a0_bilateral_complete_longest_run_s"] = longest_run_seconds(bilateral, starts, ends)
    result["a0_bilateral_complete_union_s"] = union_seconds(bilateral, starts, ends)
    return result


def amplitude_audit(features: dict[str, Any], final_row: dict[str, Any]) -> dict[str, Any]:
    walls = features.get("walls") if isinstance(features.get("walls"), list) else []
    out: dict[str, Any] = {}
    for index, name in enumerate(("anterior", "posterior")):
        wall = walls[index] if index < len(walls) and isinstance(walls[index], dict) else {}
        status = text(final_row.get(f"{name}_amplitude_status")) or text(wall.get("amplitude_status"))
        analyzed = finite_float(wall.get("analyzed_sections"))
        requested = finite_float(wall.get("requested_sections"))
        out[f"{name}_amplitude_status"] = status
        out[f"{name}_analyzed_section_fraction"] = safe_divide(analyzed, requested)
        out[f"{name}_analyzed_sections"] = analyzed
        out[f"{name}_requested_sections"] = requested
    statuses = [out["anterior_amplitude_status"], out["posterior_amplitude_status"]]
    lost: bool | None = None if not any(statuses) else False
    for name in ("anterior", "posterior"):
        status = out[f"{name}_amplitude_status"]
        fraction = finite_float(out[f"{name}_analyzed_section_fraction"])
        analyzed = finite_float(out[f"{name}_analyzed_sections"])
        if status == "insufficient_section_support" and fraction >= 0.6 and analyzed >= 3:
            lost = True
    out["amp_lost_by_strict_100pct_rule"] = lost
    return out


def _window_key(row: dict[str, Any], wall: int) -> tuple[Any, ...]:
    start, end = finite_float(row.get("window_start_s")), finite_float(row.get("window_end_s"))
    first, last = finite_float(row.get("first_section")), finite_float(row.get("last_section"))
    return (
        round(start, 6) if math.isfinite(start) else None,
        round(end, 6) if math.isfinite(end) else None,
        int(first) if math.isfinite(first) else None,
        int(last) if math.isfinite(last) else None,
        wall,
    )


def er_mse_audit(features: dict[str, Any], mse: dict[str, Any], final_row: dict[str, Any]) -> dict[str, Any]:
    modes = features.get("modes") if isinstance(features.get("modes"), dict) else {}
    paired = modes.get("paired_ER_windows") if isinstance(modes.get("paired_ER_windows"), list) else []
    windows = modes.get("windows") if isinstance(modes.get("windows"), list) else []
    sizes = []
    unique_windows = []
    for row in paired:
        first, last = finite_float(row.get("first_section")), finite_float(row.get("last_section"))
        if math.isfinite(first) and math.isfinite(last) and last >= first:
            sizes.append(int(last - first + 1))
        start, end = finite_float(row.get("window_start_s")), finite_float(row.get("window_end_s"))
        if math.isfinite(start) and math.isfinite(end) and end > start:
            unique_windows.append((start, end))
    m, varies = mode_int(sizes)
    lookup: dict[tuple[Any, ...], float] = {}
    for row in windows:
        wall = int(finite_float(row.get("wall"), -1))
        rms = finite_float(row.get("directional_rms"))
        if wall in (0, 1) and math.isfinite(rms):
            lookup[_window_key(row, wall)] = rms
    paired_rms = []
    for row in paired:
        ant, post = lookup.get(_window_key(row, 0), math.nan), lookup.get(_window_key(row, 1), math.nan)
        if math.isfinite(ant) and math.isfinite(post):
            paired_rms.append(min(ant, post))
    mse_value = finite_float(mse.get("record_MSE_time_equal", final_row.get("record_MSE_time_equal")))
    bias = finite_float(mse.get("record_mean_bias_sq", final_row.get("record_mean_bias_sq")))
    scale = finite_float(mse.get("record_sd_scale_sq", final_row.get("record_sd_scale_sq")))
    shape = finite_float(mse.get("record_time_shape_term", final_row.get("record_time_shape_term")))
    paired_count = finite_float(mse.get("unique_window_count", final_row.get("unique_window_count")))
    if not math.isfinite(paired_count) and unique_windows:
        paired_count = float(len({(round(a, 6), round(b, 6)) for a, b in unique_windows}))
    return {
        "er_spatial_columns_M": m,
        "er_M_varies": (bool(varies) if math.isfinite(m) else None),
        "er_M_parity": parity_label(m),
        "paired_20s_window_count": paired_count,
        "independent_nonoverlapping_20s_blocks": int(greedy_nonoverlap_count(unique_windows)) if unique_windows else math.nan,
        "paired_window_dir_rms_p10": quantile(paired_rms, 0.10),
        "paired_window_dir_rms_p50": quantile(paired_rms, 0.50),
        "paired_window_dir_rms_p90": quantile(paired_rms, 0.90),
        "record_MSE_time_equal": mse_value,
        "mse_bias_share": safe_divide(bias, mse_value),
        "mse_scale_share": safe_divide(scale, mse_value),
        "mse_shape_share": safe_divide(shape, mse_value),
    }


def m1_audit(m1: dict[str, Any], final_row: dict[str, Any]) -> dict[str, Any]:
    norm = m1.get("normalization") if isinstance(m1.get("normalization"), dict) else {}
    count_min = finite_float(final_row.get("m1_prop_count_min", m1.get("significant_propagation_activity_count_min")))
    count_max = finite_float(final_row.get("m1_prop_count_max", m1.get("significant_propagation_activity_count_max")))
    cutoff = finite_float(final_row.get("m1_minmax_physical_cutoff", norm.get("physical_cutoff")))
    ambiguous = final_row.get("ambiguous_cross_wall_prop_pairs", m1.get("ambiguous_cross_wall_propagation_pairs"))
    return {
        "m1_status": text(final_row.get("m1_status")) or text(m1.get("status")),
        "effective_observation_seconds": finite_float(final_row.get("effective_observation_seconds", m1.get("effective_observation_seconds"))),
        "m1_minmax_physical_cutoff": cutoff,
        "m1_prop_count_min": count_min,
        "m1_prop_count_max": count_max,
        "m1_count_is_ambiguous": (bool(count_min < count_max) if math.isfinite(count_min) and math.isfinite(count_max) else None),
        "ambiguous_cross_wall_prop_pairs": finite_float(ambiguous),
    }


def r2_audit(case_id: str, final_row: dict[str, Any], r2: dict[str, pd.DataFrame]) -> dict[str, Any]:
    long = subset_case(r2["longitudinal"], case_id)
    main = subset_case(r2["main"], case_id)
    if not long.empty and "wall" in long.columns:
        long = long.loc[long["wall"].astype(str).str.lower().eq("posterior")].copy()
    if not main.empty and "wall" in main.columns:
        main = main.loc[main["wall"].astype(str).str.lower().eq("posterior")].copy()
    durations = pd.to_numeric(long.get("segment_duration_s", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(float)
    retained = pd.DataFrame(columns=main.columns)
    if not main.empty and "retained_for_patient_model" in main.columns:
        retained = main.loc[main["retained_for_patient_model"].map(as_bool)].copy()
    retained_durations = pd.to_numeric(retained.get("segment_duration_s", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(float)
    retained_median = float(np.median(retained_durations)) if len(retained_durations) else math.nan
    confidence_col = "technical_confidence" if "technical_confidence" in main.columns else "longitudinal_technical_confidence"
    confidence = main[confidence_col].astype(str).str.lower() if confidence_col in main.columns else pd.Series(index=main.index, dtype=str)
    high = retained.index.intersection(main.index[confidence.eq("high")]) if not main.empty else []
    stable_mask = main.get("validated_stable_medium", pd.Series(False, index=main.index)).map(as_bool) if not main.empty else pd.Series(dtype=bool)
    stable = retained.index.intersection(main.index[stable_mask]) if not main.empty else []
    usable = long
    if not long.empty and "frequency_usable" in long.columns:
        usable = long.loc[long["frequency_usable"].map(as_bool)].copy()
    usable_freq = pd.to_numeric(usable.get("longitudinal_frequency_cpm", pd.Series(dtype=float)), errors="coerce").dropna().to_list()
    retained_freq = pd.to_numeric(retained.get("optimized_candidate_frequency_cpm", pd.Series(dtype=float)), errors="coerce").dropna().to_list()
    reasons: list[str] = []
    if not main.empty:
        excluded = main.drop(index=retained.index, errors="ignore")
        for _, row in excluded.iterrows():
            region = text(row.get("region")) or "region"
            chunks = [text(row.get(key)) for key in ("frequency_usability_reason", "evidence_reason") if text(row.get(key))]
            if chunks:
                reasons.append(region + ":" + ";".join(chunks))
    elif not long.empty:
        for _, row in long.iterrows():
            if as_bool(row.get("retained_for_longitudinal_model")):
                continue
            region = text(row.get("region")) or "region"
            chunks = [text(row.get(k)) for k in ("frequency_usability_reason", "evidence_reason") if text(row.get(k))]
            if chunks:
                reasons.append(region + ":" + ";".join(chunks))
    total_regions = int(len(long)) if not long.empty else (int(len(main)) if not main.empty else 0)
    return {
        "r2_status": text(final_row.get("R2_status")),
        "R2_frequency_cpm": finite_float(final_row.get("R2_frequency_cpm")),
        "R2_retained_posterior_region_count": finite_float(final_row.get("R2_retained_posterior_region_count")),
        "r2_post_selected_dur_min_s": float(np.min(durations)) if len(durations) else math.nan,
        "r2_post_selected_dur_median_s": float(np.median(durations)) if len(durations) else math.nan,
        "r2_post_selected_dur_max_s": float(np.max(durations)) if len(durations) else math.nan,
        "r2_retained_dur_min_s": float(np.min(retained_durations)) if len(retained_durations) else math.nan,
        "r2_retained_dur_median_s": retained_median,
        "r2_eff_min_cpm_full_1cycle": (60.0 / retained_median if retained_median > 0 else math.nan),
        "r2_eff_min_cpm_holdout_1cycle": (60.0 / (0.8 * retained_median) if retained_median > 0 else math.nan),
        "r2_post_high_region_count": int(len(high)),
        "r2_post_stable_medium_region_count": int(len(stable)),
        "r2_post_excluded_region_count": max(0, total_regions - int(len(retained))),
        "r2_post_retained_any_0p50_boundary_hit": boundary_hit(retained_freq, 0.50),
        "r2_post_retained_any_5p00_boundary_hit": boundary_hit(retained_freq, 5.00),
        "r2_post_usable_any_0p50_boundary_hit": boundary_hit(usable_freq, 0.50),
        "r2_post_usable_any_5p00_boundary_hit": boundary_hit(usable_freq, 5.00),
        "r2_post_any_0p50_boundary_hit": boundary_hit(usable_freq, 0.50),
        "r2_post_any_5p00_boundary_hit": boundary_hit(usable_freq, 5.00),
        "r2_post_exclusion_reasons": " || ".join(reasons),
    }


def audit_case(manifest_row: dict[str, Any], manifest_dir: Path, work_dir: Path, final: pd.DataFrame, r2: dict[str, pd.DataFrame], min_duration_s: float) -> dict[str, Any]:
    case_id = text(manifest_row.get("case_id"))
    case_dir = work_dir / "cases" / case_id
    final_disk = json_load(case_dir / "final_dynamic_row.json")
    final_table = row_for_case(final, case_id)
    final_row = dict(final_disk)
    final_row.update({k: v for k, v in final_table.items() if pd.notna(v)})
    factor, nonunit, invalid_factor = normalized_time_factor(manifest_row.get("time_factor"))
    spacetime_path = locate_spacetime(case_dir, final_row, manifest_row, manifest_dir)
    maps = load_npz(spacetime_path)
    video = resolve_manifest_path(manifest_row.get("video"), manifest_dir)
    validation_row = row_for_case(r2["validation"], case_id)
    duration, duration_source = raw_duration(final_row, validation_row, maps, video, factor)
    features = json_load(case_dir / "a0_mse_features.json")
    mse = json_load(case_dir / "mse_record.json")
    m1 = json_load(case_dir / "m1_record.json")
    row: dict[str, Any] = {
        "case_id": case_id,
        "raw_video_duration_s": duration,
        "duration_source": duration_source,
        "is_ge60s": (bool(duration >= min_duration_s) if math.isfinite(duration) else None),
        "time_factor": factor,
        "time_factor_is_nonunit": nonunit,
        "time_factor_invalid": invalid_factor,
    }
    row.update(audit_a0(maps))
    row["effective_to_raw_duration_ratio"] = safe_divide(row.get("a0_bilateral_complete_longest_run_s"), duration)
    row.update(amplitude_audit(features, final_row))
    row.update(er_mse_audit(features, mse, final_row))
    row.update(m1_audit(m1, final_row))
    row.update(r2_audit(case_id, final_row, r2))
    return row


def _bool_available(series: pd.Series) -> list[bool]:
    return [as_bool(v) for v in series if text(v) != ""]


def exclusion_reason_counts(series: pd.Series) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for value in series.dropna().astype(str):
        for region_reason in [x.strip() for x in value.split("||") if x.strip()]:
            reason = region_reason.split(":", 1)[1] if ":" in region_reason else region_reason
            for token in [x.strip() for x in reason.split(";") if x.strip()]:
                counts[token] += 1
    return dict(counts.most_common())


def build_summary(all_cases: pd.DataFrame, min_duration_s: float) -> dict[str, Any]:
    ge_mask = all_cases["is_ge60s"].map(as_bool)
    duration_missing = pd.to_numeric(all_cases["raw_video_duration_s"], errors="coerce").isna()
    ge = all_cases.loc[ge_mask].copy()
    lt = all_cases.loc[~ge_mask & ~duration_missing].copy()
    summary: dict[str, Any] = {
        "audit_version": "GE60S_READONLY_SUPPORT_AUDIT_V1",
        "outcomes_read": False,
        "min_duration_s": float(min_duration_s),
        "cohort": {
            "all_cases": int(len(all_cases)),
            "ge_min_duration_cases": int(len(ge)),
            "below_min_duration_cases": int(len(lt)),
            "duration_missing_cases": int(duration_missing.sum()),
            "below_min_duration_or_duration_missing_cases": int(len(lt) + duration_missing.sum()),
            "time_factor_nonunit_all": int(all_cases["time_factor_is_nonunit"].map(as_bool).sum()),
            "time_factor_nonunit_ge60": int(ge["time_factor_is_nonunit"].map(as_bool).sum()),
            "time_factor_invalid_all": int(all_cases["time_factor_invalid"].map(as_bool).sum()),
            "duration_source_counts_ge60": {str(k): int(v) for k, v in ge["duration_source"].fillna("unavailable").astype(str).value_counts().items()},
        },
        "duration_support": {}, "amplitude": {}, "er_mse": {}, "m1": {}, "r2": {},
    }
    if ge.empty:
        return summary
    for col in [
        "raw_video_duration_s", "a0_section_median_longest_run_s", "a0_ant_complete_longest_run_s",
        "a0_post_complete_longest_run_s", "a0_bilateral_complete_longest_run_s",
        "a0_bilateral_complete_union_s", "a0_raw_valid_fraction", "effective_to_raw_duration_ratio",
    ]:
        summary["duration_support"][col] = numeric_summary(ge[col])
    for col, label in [
        ("a0_bilateral_complete_longest_run_s", "a0_bilateral_complete"),
        ("r2_retained_dur_median_s", "r2_retained_median"),
    ]:
        vals = pd.to_numeric(ge[col], errors="coerce")
        valid = vals.notna()
        summary["duration_support"][f"{label}_lt45s"] = proportion((vals.loc[valid] < 45.0).tolist())
        summary["duration_support"][f"{label}_lt60s"] = proportion((vals.loc[valid] < 60.0).tolist())
    amp_available = ge["amp_lost_by_strict_100pct_rule"].dropna()
    summary["amplitude"] = {
        "strict_100pct_loss": proportion(amp_available.map(as_bool).tolist()),
        "anterior_section_fraction": numeric_summary(ge["anterior_analyzed_section_fraction"]),
        "posterior_section_fraction": numeric_summary(ge["posterior_analyzed_section_fraction"]),
    }
    available_parity = ge.loc[ge["er_M_parity"].astype(str).isin(["even", "odd"]), "er_M_parity"]
    even = int((available_parity == "even").sum())
    er_varies = ge["er_M_varies"].dropna()
    summary["er_mse"] = {
        "er_spatial_columns_M": numeric_summary(ge["er_spatial_columns_M"]),
        "er_M_varies": proportion(er_varies.map(as_bool).tolist()),
        "er_M_even_count": even,
        "er_M_odd_count": int((available_parity == "odd").sum()),
        "er_M_even_proportion": (even / len(available_parity) if len(available_parity) else None),
        "paired_20s_window_count": numeric_summary(ge["paired_20s_window_count"]),
        "independent_nonoverlapping_20s_blocks": numeric_summary(ge["independent_nonoverlapping_20s_blocks"]),
        "paired_window_dir_rms_p10": numeric_summary(ge["paired_window_dir_rms_p10"]),
        "paired_window_dir_rms_p50": numeric_summary(ge["paired_window_dir_rms_p50"]),
        "paired_window_dir_rms_p90": numeric_summary(ge["paired_window_dir_rms_p90"]),
        "record_MSE_time_equal": numeric_summary(ge["record_MSE_time_equal"]),
        "mse_bias_share": numeric_summary(ge["mse_bias_share"]),
        "mse_scale_share": numeric_summary(ge["mse_scale_share"]),
        "mse_shape_share": numeric_summary(ge["mse_shape_share"]),
    }
    cutoff = pd.to_numeric(ge["m1_minmax_physical_cutoff"], errors="coerce")
    p10, p90 = cutoff.quantile(0.10), cutoff.quantile(0.90)
    amplitude_mean = []
    for _, row in ge.iterrows():
        a, p = finite_float(row.get("anterior_amplitude")), finite_float(row.get("posterior_amplitude"))
        amplitude_mean.append((a + p) / 2.0 if math.isfinite(a) and math.isfinite(p) else math.nan)
    ambiguity_available = ge["m1_count_is_ambiguous"].dropna()
    summary["m1"] = {
        "m1_minmax_physical_cutoff": numeric_summary(cutoff),
        "cutoff_p90_to_p10_ratio": (float(p90 / p10) if pd.notna(p10) and pd.notna(p90) and p10 > 0 else None),
        "effective_observation_seconds": numeric_summary(ge["effective_observation_seconds"]),
        "count_ambiguity": proportion(ambiguity_available.map(as_bool).tolist()),
        "ambiguous_cross_wall_prop_pairs": numeric_summary(ge["ambiguous_cross_wall_prop_pairs"]),
        "spearman_cutoff_vs_effective_observation_seconds": spearman(ge["m1_minmax_physical_cutoff"], ge["effective_observation_seconds"]),
        "spearman_cutoff_vs_mean_v1_amplitude": spearman(ge["m1_minmax_physical_cutoff"], amplitude_mean),
    }
    def bool_rate(col: str) -> dict[str, Any]:
        return proportion(_bool_available(ge[col]))
    summary["r2"] = {
        "selected_duration_min_s": numeric_summary(ge["r2_post_selected_dur_min_s"]),
        "selected_duration_median_s": numeric_summary(ge["r2_post_selected_dur_median_s"]),
        "selected_duration_max_s": numeric_summary(ge["r2_post_selected_dur_max_s"]),
        "retained_duration_min_s": numeric_summary(ge["r2_retained_dur_min_s"]),
        "retained_duration_median_s": numeric_summary(ge["r2_retained_dur_median_s"]),
        "effective_min_cpm_full_1cycle": numeric_summary(ge["r2_eff_min_cpm_full_1cycle"]),
        "effective_min_cpm_holdout_1cycle": numeric_summary(ge["r2_eff_min_cpm_holdout_1cycle"]),
        "high_region_count": numeric_summary(ge["r2_post_high_region_count"]),
        "stable_medium_region_count": numeric_summary(ge["r2_post_stable_medium_region_count"]),
        "excluded_region_count": numeric_summary(ge["r2_post_excluded_region_count"]),
        "retained_0p50_boundary_hit": bool_rate("r2_post_retained_any_0p50_boundary_hit"),
        "retained_5p00_boundary_hit": bool_rate("r2_post_retained_any_5p00_boundary_hit"),
        "usable_0p50_boundary_hit": bool_rate("r2_post_usable_any_0p50_boundary_hit"),
        "usable_5p00_boundary_hit": bool_rate("r2_post_usable_any_5p00_boundary_hit"),
        "exclusion_reason_counts": exclusion_reason_counts(ge["r2_post_exclusion_reasons"]),
    }
    return summary


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "NA"
    number = finite_float(value)
    return f"{number:.{digits}f}" if math.isfinite(number) else (text(value) or "NA")


def fmt_prop(item: dict[str, Any]) -> str:
    p = item.get("proportion")
    return f"{item.get('count', 0)}/{item.get('n', 0)} ({'NA' if p is None else f'{100*p:.1f}%'})"


def report_markdown(summary: dict[str, Any]) -> str:
    c, d, a, e, m, r = (
        summary["cohort"], summary["duration_support"], summary["amplitude"],
        summary["er_mse"], summary["m1"], summary["r2"]
    )
    conclusions = []
    if c.get("time_factor_nonunit_ge60", 0):
        conclusions.append(f"确认存在 {c['time_factor_nonunit_ge60']} 例 >=60 s 病例 time_factor != 1；R2 时间轴安全隐患需要单独处理。")
    else:
        conclusions.append(">=60 s 子集中未检出 time_factor != 1；若 manifest 完整，当前 R2 历史结果未显示该时间轴风险暴露。")
    a0_lt60 = d.get("a0_bilateral_complete_lt60s", {})
    if a0_lt60.get("n"):
        conclusions.append(f"原视频 >=60 s 后，仍有 {fmt_prop(a0_lt60)} 的可评估病例其双壁完整共同连续支持 <60 s；视频总时长不能替代实际测量支持时长。")
    blocks = e.get("independent_nonoverlapping_20s_blocks", {})
    conclusions.append(f"ER/MSE 每例独立非重叠 20 s 配对块中位数为 {fmt(blocks.get('p50'))}（P10–P90 {fmt(blocks.get('p10'))}–{fmt(blocks.get('p90'))}）；该结果用于判断 >=60 s 条件下 ER/MSE 的实际独立信息量。")
    cutoff = m.get("m1_minmax_physical_cutoff", {})
    conclusions.append(f"M1 病例内 Min-Max 物理 cutoff 的 P10–P90 为 {fmt(cutoff.get('p10'),6)}–{fmt(cutoff.get('p90'),6)}，P90:P10={fmt(m.get('cutoff_p90_to_p10_ratio'))}；同时需结合与观测时长的 Spearman={fmt(m.get('spearman_cutoff_vs_effective_observation_seconds'))} 判断阈值漂移。")
    r2min = r.get("effective_min_cpm_holdout_1cycle", {})
    conclusions.append(f"R2 保留后壁区按 medium 80% holdout 推算的一周期最低可支持频率中位数为 {fmt(r2min.get('p50'))} cpm（P10–P90 {fmt(r2min.get('p10'))}–{fmt(r2min.get('p90'))}）；因此即使原视频 >=60 s，极低频仍可能受有效段长度限制。")
    lines = [
        "# >=60 s 队列 V1 测量支持度只读审计", "",
        "> 本报告只读取既有 V1 产物，不读取临床表或妊娠结局，不重新追踪、不重算任何 V1 特征。", "",
        "## 1. 队列筛选概览", "",
        f"- manifest 总例数：{c['all_cases']}",
        f"- >= {summary['min_duration_s']:.1f} s：{c['ge_min_duration_cases']}",
        f"- <阈值：{c['below_min_duration_cases']}",
        f"- 时长不可得：{c['duration_missing_cases']}",
        f"- >=60 s 中 time_factor != 1：{c['time_factor_nonunit_ge60']}",
        f"- time_factor 非法值（全体）：{c['time_factor_invalid_all']}", "",
        "## 2. 原始时长 vs 实际有效连续时长", "",
        "| 指标 | P10 | P50 | P90 |", "|---|---:|---:|---:|",
        f"| raw video duration (s) | {fmt(d['raw_video_duration_s']['p10'])} | {fmt(d['raw_video_duration_s']['p50'])} | {fmt(d['raw_video_duration_s']['p90'])} |",
        f"| A0 双壁完整最长连续段 (s) | {fmt(d['a0_bilateral_complete_longest_run_s']['p10'])} | {fmt(d['a0_bilateral_complete_longest_run_s']['p50'])} | {fmt(d['a0_bilateral_complete_longest_run_s']['p90'])} |",
        f"| R2 保留区时长中位数 (s) | {fmt(r['retained_duration_median_s']['p10'])} | {fmt(r['retained_duration_median_s']['p50'])} | {fmt(r['retained_duration_median_s']['p90'])} |", "",
        f"- 原视频 >=60 s 但 A0 双壁完整最长连续段 <45 s：{fmt_prop(d['a0_bilateral_complete_lt45s'])}",
        f"- 原视频 >=60 s 但 A0 双壁完整最长连续段 <60 s：{fmt_prop(d['a0_bilateral_complete_lt60s'])}",
        f"- 有 R2 保留区者中保留区时长中位数 <45 s：{fmt_prop(d['r2_retained_median_lt45s'])}",
        f"- 有 R2 保留区者中保留区时长中位数 <60 s：{fmt_prop(d['r2_retained_median_lt60s'])}", "",
        "## 3. ER / MSE 诊断", "",
        f"- ER 实际空间列数 M：P10/P50/P90 = {fmt(e['er_spatial_columns_M']['p10'])}/{fmt(e['er_spatial_columns_M']['p50'])}/{fmt(e['er_spatial_columns_M']['p90'])}",
        f"- M 偶数：{e['er_M_even_count']}；奇数：{e['er_M_odd_count']}；偶数比例：{fmt(e['er_M_even_proportion'])}",
        f"- 20 s 配对窗数：P10/P50/P90 = {fmt(e['paired_20s_window_count']['p10'])}/{fmt(e['paired_20s_window_count']['p50'])}/{fmt(e['paired_20s_window_count']['p90'])}",
        f"- 独立非重叠 20 s 块数：P10/P50/P90 = {fmt(e['independent_nonoverlapping_20s_blocks']['p10'])}/{fmt(e['independent_nonoverlapping_20s_blocks']['p50'])}/{fmt(e['independent_nonoverlapping_20s_blocks']['p90'])}",
        f"- 配对窗 min(direction RMS) 的病例内 P50 分布：P10/P50/P90 = {fmt(e['paired_window_dir_rms_p50']['p10'],6)}/{fmt(e['paired_window_dir_rms_p50']['p50'],6)}/{fmt(e['paired_window_dir_rms_p50']['p90'],6)}",
        f"- MSE bias/scale/shape share 中位数：{fmt(e['mse_bias_share']['p50'])} / {fmt(e['mse_scale_share']['p50'])} / {fmt(e['mse_shape_share']['p50'])}", "",
        "## 4. R2 诊断", "",
        f"- 后壁 selected segment 时长中位数：{fmt(r['selected_duration_median_s']['p50'])} s",
        f"- full 1-cycle 最低支持频率中位数：{fmt(r['effective_min_cpm_full_1cycle']['p50'])} cpm",
        f"- 80% holdout 1-cycle 最低支持频率中位数：{fmt(r['effective_min_cpm_holdout_1cycle']['p50'])} cpm",
        f"- retained 0.50 cpm 边界命中：{fmt_prop(r['retained_0p50_boundary_hit'])}",
        f"- retained 5.00 cpm 边界命中：{fmt_prop(r['retained_5p00_boundary_hit'])}",
        f"- usable 0.50 cpm 边界命中：{fmt_prop(r['usable_0p50_boundary_hit'])}",
        f"- usable 5.00 cpm 边界命中：{fmt_prop(r['usable_5p00_boundary_hit'])}", "",
        "### 后壁排除原因频次", ""
    ]
    reasons = r.get("exclusion_reason_counts", {})
    if reasons:
        lines.extend(["| reason | count |", "|---|---:|"])
        lines.extend([f"| {reason.replace('|', '/')} | {count} |" for reason, count in reasons.items()])
    else:
        lines.append("无可汇总排除原因。")
    lines.extend([
        "", "## 5. Amplitude 与 M1 诊断", "",
        f"- Amplitude 因 100% 截面规则损失但仍有 >=60% 且 >=3 截面可分析：{fmt_prop(a['strict_100pct_loss'])}",
        f"- M1 physical cutoff：P10/P50/P90 = {fmt(m['m1_minmax_physical_cutoff']['p10'],6)}/{fmt(m['m1_minmax_physical_cutoff']['p50'],6)}/{fmt(m['m1_minmax_physical_cutoff']['p90'],6)}",
        f"- M1 cutoff P90:P10 = {fmt(m['cutoff_p90_to_p10_ratio'])}",
        f"- cutoff vs effective observation seconds Spearman = {fmt(m['spearman_cutoff_vs_effective_observation_seconds'])}",
        f"- cutoff vs mean V1 amplitude Spearman = {fmt(m['spearman_cutoff_vs_mean_v1_amplitude'])}",
        f"- M1 min/max count ambiguity：{fmt_prop(m['count_ambiguity'])}", "",
        "## 6. 客观结论清单", ""
    ])
    lines.extend([f"- {item}" for item in conclusions])
    lines.extend(["", "> 本审计不根据妊娠结局判断任何特征优劣，也不自动修改阈值。是否进入 V2 shadow 应依据这些支持度结果及后续无结局测量学验证。", ""])
    return "\n".join(lines)


def assert_safe_out_dir(out_dir: Path, overwrite: bool) -> None:
    out_dir = out_dir.resolve()
    repo_root = Path(__file__).resolve().parents[1]
    try:
        relative = out_dir.relative_to(repo_root)
    except ValueError:
        relative = None
    if relative is not None and not any(part in IGNORED_OUTPUT_COMPONENTS for part in relative.parts):
        raise ValueError(
            "When --out-dir is inside the repository it must live under an ignored output/cache directory "
            f"({sorted(IGNORED_OUTPUT_COMPONENTS)})."
        )
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Refusing non-empty --out-dir without --overwrite: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)


def self_test() -> int:
    tests: list[tuple[str, bool]] = []
    tests.append(("greedy_nonoverlap", greedy_nonoverlap_count([(0, 20), (1, 21), (20, 40), (41, 61)]) == 3))
    starts = np.array([0.0, 1.0, 10.0, 11.0])
    ends = np.array([2.0, 3.0, 12.0, 13.0])
    tests.append(("longest_run_gap", abs(longest_run_seconds(np.array([True, True, True, True]), starts, ends) - 3.0) < EPS))
    tests.append(("M_parity", parity_label(6) == "even" and parity_label(5) == "odd"))
    tests.append(("time_factor", normalized_time_factor("") == (1.0, False, False) and normalized_time_factor("3") == (3.0, True, False)))
    tests.append(("r2_boundaries", boundary_hit([0.50, 2.0], 0.50) is True and boundary_hit([2.0, 5.0], 5.0) is True and boundary_hit([2.0], 0.50) is False))
    failed = [name for name, ok in tests if not ok]
    for name, ok in tests:
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
    if failed:
        print("SELF-TEST FAILED:", ", ".join(failed))
        return 1
    print(f"SELF-TEST: {len(tests)}/{len(tests)} PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--min-duration-s", type=float, default=60.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.manifest is None or args.work_dir is None or args.out_dir is None:
        parser.error("--manifest, --work-dir and --out-dir are required unless --self-test is used")
    if not math.isfinite(args.min_duration_s) or args.min_duration_s <= 0:
        parser.error("--min-duration-s must be finite and positive")
    if not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)
    if not args.work_dir.is_dir():
        raise NotADirectoryError(args.work_dir)
    assert_safe_out_dir(args.out_dir, args.overwrite)
    manifest = load_manifest(args.manifest)
    final = load_final_features(args.work_dir)
    r2 = load_r2_artifacts(args.work_dir)
    manifest_dir = args.manifest.resolve().parent
    rows = [
        audit_case(manifest_row, manifest_dir, args.work_dir.resolve(), final, r2, args.min_duration_s)
        for manifest_row in manifest.to_dict("records")
    ]
    all_cases = pd.DataFrame(rows)
    ge60 = all_cases.loc[all_cases["is_ge60s"].map(as_bool)].copy()
    all_cases.to_csv(args.out_dir / "audit_all_cases.csv", index=False, encoding="utf-8-sig")
    ge60.to_csv(args.out_dir / "audit_ge60s_cases.csv", index=False, encoding="utf-8-sig")
    summary = build_summary(all_cases, args.min_duration_s)
    (args.out_dir / "audit_ge60s_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    (args.out_dir / "GE60S_AUDIT_REPORT.md").write_text(report_markdown(summary), encoding="utf-8")
    print(json.dumps({
        "outcomes_read": False,
        "all_cases": len(all_cases),
        "ge_min_duration_cases": len(ge60),
        "out_dir": str(args.out_dir.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
