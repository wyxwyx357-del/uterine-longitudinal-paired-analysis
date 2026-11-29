from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

RUNTIME_ROOT = Path(__file__).resolve().parent
if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))

from analysis.mse_pregnancy_association.code.measurement.io import read_video, jsonable
from analysis.mse_pregnancy_association.code.measurement.geometry import read_labelme, layout
from analysis.mse_pregnancy_association.code.measurement.tracking import track_segments
from analysis.mse_pregnancy_association.code.measurement.deformation import compute_spacetime
from analysis.mse_pregnancy_association.code.measurement.patient import summarize_patient
from analysis.mse_pregnancy_association.code.record_mse_core import summarize_paired_windows
from analysis.mse_pregnancy_association.code.batch_wave_counts import count_map
from experiments.step2_salience_sandbox.mechanism_2x2.mechanisms import intervention

PIPELINE_VERSION = "UTERINE_DYNAMIC_FINAL_BATCH_20261126_V1"
M1_VERSION = "m1-global-pairing-unseen-v1"
M1_NOISE_FLOOR = 0.0007509593468916695
MSE_S_RANGE = (0.2, 0.8)
R2_VERSION = "R2_LONGITUDINAL_POSTERIOR_FROZEN_CANDIDATE_V1_1_20261106"
MANIFEST_PATH_FIELDS = (
    "video",
    "annotation",
    "pose",
    "a0_spacetime_cache",
    "a0_tracks_cache",
    "a0_layout_cache",
    "r2_tracking",
    "r2_nodes",
)

A0_FAILURE_NULL_FIELDS = (
    "anterior_common_region_duration_s",
    "posterior_common_region_duration_s",
    "anterior_directional_rms_mean",
    "posterior_directional_rms_mean",
    "unique_window_count",
    "paired_window_count",
    "mean_spatial_columns",
    "m1_other_significant_activity_count",
    "ambiguous_cross_wall_prop_pairs",
    "m1_minmax_physical_cutoff",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def text(v):
    return "" if v is None else str(v).strip()


def optional_path(v):
    s = text(v)
    return Path(s) if s else None


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def validate_spacetime(maps: dict):
    needed = {"A", "epsilon", "valid_mask", "s", "interval_start_s", "interval_end_s", "interval_center_s", "interval_dt_s"}
    missing = needed - set(maps)
    if missing:
        raise ValueError("A0 spacetime cache missing keys: " + ",".join(sorted(missing)))
    a = np.asarray(maps["A"], float)
    v = np.asarray(maps["valid_mask"], bool)
    s = np.asarray(maps["s"], float)
    t = np.asarray(maps["interval_center_s"], float)
    if a.shape != v.shape or a.shape != (len(t), 2, len(s)):
        raise ValueError("A0 spacetime cache shape mismatch")
    if len(t) < 3 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("A0 spacetime cache invalid timeline")
    nominal = float(np.asarray(maps.get("nominal_interval_s", 2.0)).reshape(-1)[0])
    if abs(nominal - 2.0) > 1e-6:
        raise ValueError(f"Expected frozen nominal_interval_s=2.0, got {nominal}")


class ResumeMismatchError(ValueError):
    """Existing outputs cannot safely be reused with the current inputs."""


def a0_input_fingerprint(row):
    if text(row.get("a0_spacetime_cache")):
        branch, keys = "spacetime", ["a0_spacetime_cache"]
    elif text(row.get("a0_tracks_cache")) or text(row.get("a0_layout_cache")):
        branch, keys = "tracks_layout", ["a0_tracks_cache", "a0_layout_cache"]
    else:
        branch, keys = "fresh", ["video", "annotation", "pose"]
    inputs = {}
    for key in keys:
        path = optional_path(row.get(key))
        inputs[key] = None if path is None else {
            "path": str(path.resolve()),
            "sha256": sha256(path) if path.is_file() else None,
        }
    return {"branch": branch, "inputs": inputs, "time_factor": text(row.get("time_factor")) or "1.0"}


def checked_saved_row(saved, row):
    previous = json.loads(saved.read_text(encoding="utf-8"))
    if previous.get("a0_input_fingerprint") != a0_input_fingerprint(row):
        raise ResumeMismatchError("A0 input fingerprint missing or changed; use a new --output / --work-dir")
    return previous


def run_or_load_a0(row: dict, case_dir: Path):
    cache = optional_path(row.get("a0_spacetime_cache"))
    if cache is not None:
        if not cache.is_file():
            raise FileNotFoundError(f"a0_spacetime_cache not found: {cache}")
        maps = load_npz(cache)
        validate_spacetime(maps)
        return maps, {"a0_source": "external_spacetime_cache", "a0_cache_path": str(cache), "a0_cache_sha256": sha256(cache)}

    tracks_path = optional_path(row.get("a0_tracks_cache"))
    layout_path = optional_path(row.get("a0_layout_cache"))
    if tracks_path is not None or layout_path is not None:
        if tracks_path is None or layout_path is None:
            raise ValueError("a0_tracks_cache and a0_layout_cache must be supplied together")
        for path in (tracks_path, layout_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        maps = compute_spacetime(load_npz(tracks_path), load_npz(layout_path), interval_s=2.0)
        validate_spacetime(maps)
        folder = case_dir / "a0"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "spacetime_2s.npz", **maps)
        meta = {"a0_source": "external_tracks_layout_cache",
                "a0_tracks_cache_sha256": sha256(tracks_path),
                "a0_layout_cache_sha256": sha256(layout_path)}
        save_json(folder / "input_provenance.json", meta)
        return maps, meta

    video = optional_path(row.get("video")); annotation = optional_path(row.get("annotation")); pose_path = optional_path(row.get("pose"))
    for name, p in (("video", video), ("annotation", annotation), ("pose", pose_path)):
        if p is None or not p.is_file():
            raise FileNotFoundError(f"missing_{name}_input")
    time_factor = float(text(row.get("time_factor")) or "1.0")
    frames, t = read_video(video, time_factor=time_factor, coordinate_scale=.5)
    grid = layout(read_labelme(annotation, coordinate_scale=.5))
    pose = load_npz(pose_path)
    for key in ("time_s", "poses", "pose_epoch"):
        if key not in pose:
            raise ValueError(f"pose cache missing {key}")
    if pose["time_s"].shape != t.shape or not np.allclose(pose["time_s"], t, atol=1e-6, rtol=0):
        raise ValueError("pose_timeline_mismatch")
    tracks = track_segments(
        frames, np.vstack((grid["A_points"], grid["B_points"])), t, pose["poses"],
        pose_epoch=pose["pose_epoch"], pose_valid=pose.get("pose_valid"), recover=True
    )
    maps = compute_spacetime(tracks, grid, interval_s=2.0)
    validate_spacetime(maps)
    a0_dir = case_dir / "a0"
    a0_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a0_dir / "tracks.npz", **tracks)
    np.savez_compressed(a0_dir / "layout.npz", **grid)
    np.savez_compressed(a0_dir / "spacetime_2s.npz", **maps)
    meta = {
        "a0_source": "fresh_frozen_A0",
        "video": str(video), "annotation": str(annotation), "pose": str(pose_path),
        "time_factor": time_factor, "decoded_frame_count": len(t),
        "decoded_video_span_s": float(t[-1] - t[0]),
        "video_sha256": sha256(video), "annotation_sha256": sha256(annotation), "pose_sha256": sha256(pose_path),
    }
    save_json(a0_dir / "input_provenance.json", meta)
    return maps, meta


def mean_or_none(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def summarize_maps(case_id: str, maps: dict, case_dir: Path):
    validate_spacetime(maps)
    features = summarize_patient(maps, s_range=MSE_S_RANGE, include_mode_velocity=False)
    paired = features["modes"]["paired_ER_windows"]
    mse = summarize_paired_windows(paired)
    with intervention("M1"):
        m1 = count_map(maps, M1_NOISE_FLOOR)

    m1_seconds = float(m1.get("effective_observation_seconds") or 0.0)
    if m1.get("status") == "completed" and m1_seconds > 0:
        m1_status = "completed"
        count_min = m1.get("significant_propagation_activity_count_min")
        count_max = m1.get("significant_propagation_activity_count_max")
        rate_min = m1.get("significant_propagation_activity_frequency_cpm_min")
        rate_max = m1.get("significant_propagation_activity_frequency_cpm_max")
        m1_reason = ""
    else:
        m1_status = "no_effective_support" if m1.get("status") == "no_analyzable_event_support" else str(m1.get("status") or "failed")
        count_min = count_max = rate_min = rate_max = None
        m1_reason = str(m1.get("failure_reason") or "")

    windows = features["modes"]["windows"]
    ant_windows = [r for r in windows if int(r["wall"]) == 0]
    post_windows = [r for r in windows if int(r["wall"]) == 1]
    mean_cols = mean_or_none([(int(r["last_section"]) - int(r["first_section"]) + 1) for r in paired])
    raw_valid = np.asarray(maps["valid_mask"], bool) & np.isfinite(np.asarray(maps["A"], float))
    walls = features["walls"]

    row = {
        "case_id": case_id,
        "pipeline_version": PIPELINE_VERSION,
        "a0_status": "completed",
        "raw_valid_fraction": float(raw_valid.mean()),
        "anterior_amplitude": walls[0].get("radial_stretch_activity_amplitude"),
        "posterior_amplitude": walls[1].get("radial_stretch_activity_amplitude"),
        "anterior_amplitude_status": walls[0].get("amplitude_status"),
        "posterior_amplitude_status": walls[1].get("amplitude_status"),
        "anterior_common_region_duration_s": walls[0].get("common_region_duration_s"),
        "posterior_common_region_duration_s": walls[1].get("common_region_duration_s"),
        "anterior_ER_mean_paired": mean_or_none([r.get("anterior_ER") for r in paired]),
        "posterior_ER_mean_paired": mean_or_none([r.get("posterior_ER") for r in paired]),
        "anterior_directional_rms_mean": mean_or_none([r.get("directional_rms") for r in ant_windows]),
        "posterior_directional_rms_mean": mean_or_none([r.get("directional_rms") for r in post_windows]),
        "record_MSE_time_equal": mse.get("record_MSE_time_equal"),
        "record_MSE_z": mse.get("record_MSE_z"),
        "record_mean_bias_sq": mse.get("record_mean_bias_sq"),
        "record_sd_scale_sq": mse.get("record_sd_scale_sq"),
        "record_time_shape_term": mse.get("record_time_shape_term"),
        "mse_status": mse.get("status"),
        "mse_decomposition_status": mse.get("decomposition_status"),
        "unique_window_count": mse.get("unique_window_count"),
        "paired_window_count": mse.get("paired_window_count"),
        "mean_spatial_columns": mean_cols,
        "m1_status": m1_status,
        "m1_failure_reason": m1_reason,
        "m1_algorithm_version": M1_VERSION,
        "m1_prop_count_min": count_min,
        "m1_prop_count_max": count_max,
        "effective_observation_seconds": (m1_seconds if m1_seconds > 0 else None),
        "effective_observation_minutes": (m1_seconds / 60.0 if m1_seconds > 0 else None),
        "m1_prop_rate_min_per_min": rate_min,
        "m1_prop_rate_max_per_min": rate_max,
        "m1_other_significant_activity_count": m1.get("other_significant_activity_count") if m1_status == "completed" else None,
        "ambiguous_cross_wall_prop_pairs": m1.get("ambiguous_cross_wall_propagation_pairs") if m1_status == "completed" else None,
        "m1_minmax_physical_cutoff": (m1.get("normalization") or {}).get("physical_cutoff") if m1_status == "completed" else None,
    }
    save_json(case_dir / "a0_mse_features.json", features)
    save_json(case_dir / "mse_record.json", mse)
    save_json(case_dir / "m1_record.json", m1)
    return row


def run_a0_m1_mse(rows: list[dict], output: Path, resume: bool):
    case_root = output / "cases"
    case_root.mkdir(parents=True, exist_ok=True)
    results = []
    for index, row in enumerate(rows, 1):
        case_id = text(row.get("case_id"))
        if not case_id:
            raise ValueError("Every manifest row needs case_id")
        folder = case_root / case_id
        folder.mkdir(parents=True, exist_ok=True)
        saved = folder / "final_dynamic_row.json"
        if resume and saved.is_file():
            results.append(checked_saved_row(saved, row))
            print(f"[{index}/{len(rows)}] {case_id}: reuse completed row", flush=True)
            continue
        print(f"[{index}/{len(rows)}] {case_id}: A0/M1/MSE", flush=True)
        base = {"case_id": case_id, "pipeline_version": PIPELINE_VERSION,
                "a0_input_fingerprint": a0_input_fingerprint(row)}
        try:
            maps, meta = run_or_load_a0(row, folder)
            base.update(meta)
            base.update(summarize_maps(case_id, maps, folder))
            base["a0_failure_reason"] = ""
        except Exception as e:
            base.update(
                a0_status="failed",
                a0_failure_reason=f"{type(e).__name__}: {e}",
                raw_valid_fraction=None,
                anterior_amplitude=None,
                posterior_amplitude=None,
                anterior_amplitude_status="unavailable_a0_failure",
                posterior_amplitude_status="unavailable_a0_failure",
                anterior_ER_mean_paired=None,
                posterior_ER_mean_paired=None,
                record_MSE_time_equal=None,
                record_MSE_z=None,
                record_mean_bias_sq=None,
                record_sd_scale_sq=None,
                record_time_shape_term=None,
                mse_status="unavailable_a0_failure",
                mse_decomposition_status="unavailable_a0_failure",
                m1_status="unavailable_a0_failure",
                m1_failure_reason="a0_failure",
                m1_algorithm_version=M1_VERSION,
                m1_prop_count_min=None,
                m1_prop_count_max=None,
                effective_observation_seconds=None,
                effective_observation_minutes=None,
                m1_prop_rate_min_per_min=None,
                m1_prop_rate_max_per_min=None,
            )
            for field in A0_FAILURE_NULL_FIELDS:
                base.setdefault(field, None)
            (folder / "ERROR.txt").write_text(traceback.format_exc(), encoding="utf-8")
        save_json(saved, base)
        results.append(base)
    return results


def write_csv(path: Path, rows: list[dict]):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def run_command(
    cmd: list[str],
    cwd: Path,
    log: Path,
    *,
    allow_failure: bool = False,
) -> int:
    print("RUN:", " ".join(cmd), flush=True)
    with log.open("w", encoding="utf-8") as out:
        p = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=out,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if p.returncode and not allow_failure:
        raise RuntimeError(f"Command failed ({p.returncode}); see {log}")
    return int(p.returncode)


def completed_tracking_source(work, case_status, successful_ids):
    """Copy successful attempt outputs and merge the runner's native tables.

    Downstream steps read optimized_region_frequency.csv in merged_results,
    resumable_status.json, and cases/case_*/trajectory_cache/*.npz. Each case
    directory preserves its entire successful attempt, including all cache data.
    Failed attempts are never copied. Immutable snapshots prevent stale resume.
    """
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("frozen_runner_io", RUNTIME_ROOT / "r2_frozen/run_tracking_batch.py")
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    sources = []
    fingerprint = []
    for case_id in sorted(successful_ids):
        folder = Path(case_status[case_id]["output"]).resolve()
        if not folder.is_dir():
            raise RuntimeError("Completed R2 attempt directory missing")
        case_root = folder.parent if folder.name.startswith("attempt_") else folder
        files = sorted(path for path in case_root.rglob("*") if path.is_file())
        fingerprint.append((case_id, str(folder), [(path.relative_to(case_root).as_posix(), sha256(path)) for path in files]))
        sources.append((case_id, folder, case_root))
    digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    snapshot = work / "tracking_run_completed" / digest
    if not snapshot.is_dir():
        snapshot.mkdir(parents=True)
        records = {}
        tables = {name: ([], []) for name in runner.NATIVE_TABLES}
        for index, (case_id, folder, case_root) in enumerate(sources, 1):
            destination = snapshot / "cases" / f"case_{index:03d}"
            destination.parent.mkdir(exist_ok=True)
            shutil.copytree(case_root, destination)
            records[case_id] = {"state": "complete", "output": str(destination / folder.relative_to(case_root))}
            for name in runner.NATIVE_TABLES:
                fields, rows = runner.read_csv(folder / name)
                columns, combined = tables[name]
                columns.extend(field for field in fields if field not in columns)
                combined.extend(row for row in rows if row.get("case_id", "").strip() == case_id)
        merged = snapshot / "merged_results"
        merged.mkdir()
        for name, (fields, rows) in tables.items():
            runner.write_csv(merged / name, fields, rows)
        save_json(snapshot / "resumable_status.json", {"state": "complete", "cases": records})
        (snapshot / "snapshot_complete").write_text(digest, encoding="ascii")
    if not (snapshot / "snapshot_complete").is_file():
        raise RuntimeError("Incomplete R2 snapshot; use a new output directory")
    return snapshot, digest


def run_r2(rows: list[dict], output: Path, workers: int, resume: bool):
    r2_root = Path(__file__).resolve().parent / "r2_frozen"
    work = output / "r2"
    work.mkdir(parents=True, exist_ok=True)

    eligible: list[dict[str, str]] = []
    unavailable: dict[str, dict[str, str]] = {}

    for row in rows:
        case = text(row.get("case_id"))
        video = optional_path(row.get("video"))
        tr = optional_path(row.get("r2_tracking"))
        nodes = optional_path(row.get("r2_nodes"))
        if (
            video
            and video.is_file()
            and tr
            and tr.is_file()
            and nodes
            and nodes.is_file()
        ):
            eligible.append(
                {
                    "case_id": case,
                    "video": str(video.resolve()),
                    "tracking": str(tr.resolve()),
                    "nodes": str(nodes.resolve()),
                    "mm_per_processed_pixel": text(
                        row.get("mm_per_processed_pixel")
                    ),
                }
            )
        else:
            unavailable[case] = {
                "status": "missing_input",
                "reason": "missing_r2_video_tracking_or_nodes",
            }

    input_fingerprint = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    input_lock = work / "r2_input_manifest.sha256"
    if resume and (not input_lock.is_file() or input_lock.read_text().strip() != input_fingerprint):
        raise ResumeMismatchError("R2 input manifest changed or fingerprint missing; use a new --output / --work-dir")
    input_lock.write_text(input_fingerprint + "\n", encoding="ascii")
    if not eligible:
        return {}, unavailable

    all_manifest = work / "r2_manifest_all_candidates.csv"
    manifest = work / "r2_manifest.csv"
    write_csv(all_manifest, eligible)
    write_csv(manifest, eligible)

    validate_report = work / "input_validation.csv"
    tracking_run = work / "tracking_run"
    longitudinal = work / "longitudinal_run"
    reproducibility = work / "reproducibility_run"
    consensus = work / "medium_consensus_run"
    frozen_inputs = work / "frozen_model_inputs"

    if not (resume and validate_report.is_file()):
        validation_code = run_command(
            [
                sys.executable,
                str(r2_root / "verify_tracking_inputs.py"),
                "--manifest",
                str(all_manifest),
                "--report",
                str(validate_report),
            ],
            r2_root,
            work / "01_verify.log",
            allow_failure=True,
        )
        if validation_code not in (0, 2):
            raise RuntimeError(f"R2 input validation failed ({validation_code})")

    if not validate_report.is_file():
        raise RuntimeError("R2 input validation did not produce a report")

    validation_data = pd.read_csv(validate_report, dtype={"case_id": str})
    if "case_id" in validation_data:
        validation_data["case_id"] = validation_data["case_id"].astype("string").str.strip()
    validation = {row["case_id"]: row for row in validation_data.to_dict("records")
                  if pd.notna(row.get("case_id")) and str(row["case_id"]).strip()}
    ready = []
    for row in eligible:
        case_id = row["case_id"]
        checked = validation.get(case_id)
        reason = "missing_input_validation_row"
        if checked is not None:
            reason = text(checked.get("status"))
            if reason == "ready":
                width = pd.to_numeric(checked.get("width"), errors="coerce")
                height = pd.to_numeric(checked.get("height"), errors="coerce")
                if width == 1260 and height == 910:
                    ready.append(row)
                    continue
                reason += f";unsupported_resolution:{width}x{height}_expected_1260x910"
        unavailable[case_id] = {"status": "failed_input_validation", "reason": reason}
    eligible = ready
    manifest = work / "r2_manifest_ready.csv"
    write_csv(manifest, eligible)
    fingerprint_file = work / "r2_manifest_ready.sha256"
    ready_hash = sha256(manifest)
    if resume and (not fingerprint_file.is_file() or fingerprint_file.read_text().strip() != ready_hash):
        raise ResumeMismatchError("R2 ready manifest fingerprint missing or changed; use a new --output / --work-dir")
    fingerprint_file.write_text(ready_hash + "\n", encoding="ascii")
    if not eligible:
        return {}, unavailable

    tracking_code = run_command(
        [
            sys.executable,
            str(r2_root / "run_tracking_batch.py"),
            "--manifest",
            str(manifest),
            "--run-dir",
            str(tracking_run),
            "--workers",
            str(workers),
        ],
        r2_root,
        work / "02_tracking.log",
        allow_failure=True,
    )

    if tracking_code not in (0, 2):
        raise RuntimeError(f"R2 tracking failed ({tracking_code})")
    tracking_status_path = tracking_run / "resumable_status.json"
    if not tracking_status_path.is_file():
        raise RuntimeError("R2 tracking did not produce resumable_status.json")
    tracking_status = json.loads(
        tracking_status_path.read_text(encoding="utf-8")
    )
    case_status = tracking_status.get("cases", {})
    successful_ids = {
        case_id
        for case_id, record in case_status.items()
        if record.get("state") == "complete"
    }
    for row in eligible:
        case_id = row["case_id"]
        if case_id not in successful_ids:
            record = case_status.get(case_id, {})
            unavailable[case_id] = {
                "status": "failed_tracking",
                "reason": (
                    "r2_tracking_failed"
                    f";return_code={record.get('return_code')}"
                ),
            }

    for case_id in set(unavailable) & {row["case_id"] for row in eligible}:
        output_path = case_status.get(case_id, {}).get("output")
        if output_path:
            reason_file = Path(output_path) / "case_status.csv"
            if reason_file.is_file():
                details = pd.read_csv(reason_file, dtype={"case_id": str})
                if "reason" in details and details["reason"].notna().any():
                    unavailable[case_id]["reason"] += ";" + ";".join(details["reason"].dropna().astype(str))
    if not successful_ids:
        return {}, unavailable
    tracking_run, success_fingerprint = completed_tracking_source(work, case_status, successful_ids)
    success_lock = work / "r2_successful_inputs.sha256"
    same_success = success_lock.is_file() and success_lock.read_text().strip() == success_fingerprint
    # Successful-set or attempt-output changes select fresh downstream directories.
    # Earlier runs remain available for audit; no stale table can be reused.
    revision = work / "downstream" / success_fingerprint
    revision.mkdir(parents=True, exist_ok=True)
    longitudinal = revision / "longitudinal_run"
    reproducibility = revision / "reproducibility_run"
    consensus = revision / "medium_consensus_run"
    frozen_inputs = revision / "frozen_model_inputs"
    success_lock.write_text(success_fingerprint + "\n", encoding="ascii")
    resume = resume and same_success

    if not (
        resume
        and (longitudinal / "longitudinal_region_frequency.csv").is_file()
    ):
        run_command(
            [
                sys.executable,
                str(r2_root / "extract_longitudinal_frequency.py"),
                "--source-run",
                str(tracking_run),
                "--output",
                str(longitudinal),
            ],
            r2_root,
            work / "03_longitudinal.log",
        )

    if not (
        resume
        and (
            reproducibility / "region_reproducibility_details.csv"
        ).is_file()
    ):
        run_command(
            [
                sys.executable,
                str(r2_root / "validate_reproducibility.py"),
                "--source-run",
                str(tracking_run),
                "--longitudinal-run",
                str(longitudinal),
                "--output",
                str(reproducibility),
            ],
            r2_root,
            work / "04_reproducibility.log",
        )

    if not (
        resume and (consensus / "medium_consensus_details.csv").is_file()
    ):
        run_command(
            [
                sys.executable,
                str(r2_root / "build_medium_consensus.py"),
                "--source-run",
                str(tracking_run),
                "--longitudinal-run",
                str(longitudinal),
                "--reproducibility-run",
                str(reproducibility),
                "--output",
                str(consensus),
            ],
            r2_root,
            work / "05_consensus.log",
        )

    if not (resume and (frozen_inputs / "main.csv").is_file()):
        if frozen_inputs.exists():
            shutil.rmtree(frozen_inputs)
        run_command(
            [
                sys.executable,
                str(r2_root / "prepare_frozen_inputs.py"),
                "--longitudinal-regions",
                str(longitudinal / "longitudinal_region_frequency.csv"),
                "--medium-consensus",
                str(consensus / "medium_consensus_details.csv"),
                "--output",
                str(frozen_inputs),
            ],
            r2_root,
            work / "06_prepare.log",
        )

    data = pd.read_csv(
        frozen_inputs / "main.csv",
        dtype={"case_id": str},
    )
    if "case_id" in data:
        data["case_id"] = data["case_id"].astype("string").str.strip()
    retain = (
        data["retained_for_patient_model"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    )
    posterior = data.loc[
        retain & data["wall"].eq("posterior")
    ].copy()
    posterior["frequency"] = pd.to_numeric(
        posterior["optimized_candidate_frequency_cpm"],
        errors="coerce",
    )
    posterior = posterior[np.isfinite(posterior["frequency"])]

    out: dict[str, dict[str, object]] = {}
    for case, group in posterior.groupby("case_id", sort=False):
        case_id = str(case)
        out[case_id] = {
            "R2_frequency_cpm": float(group["frequency"].mean()),
            "R2_retained_posterior_region_count": int(len(group)),
            "R2_status": "completed",
            "R2_failure_reason": "",
            "R2_version": R2_VERSION,
        }

    for case_id in successful_ids:
        if case_id not in out:
            out[case_id] = {
                "R2_frequency_cpm": None,
                "R2_retained_posterior_region_count": 0,
                "R2_status": "no_retained_posterior_region",
                "R2_failure_reason": (
                    "no_eligible_posterior_region_after_frozen_rules"
                ),
                "R2_version": R2_VERSION,
            }

    return out, unavailable


def load_manifest(path: Path):
    manifest_path = path.resolve()
    manifest_dir = manifest_path.parent
    with manifest_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Manifest is empty")

    ids = []
    for row in rows:
        case_id = text(row.get("case_id"))
        row["case_id"] = case_id
        ids.append(case_id)
        for key in MANIFEST_PATH_FIELDS:
            raw = text(row.get(key))
            if not raw:
                continue
            value = Path(raw)
            if not value.is_absolute():
                value = manifest_dir / value
            row[key] = str(value.resolve())

    if any(not case_id for case_id in ids):
        raise ValueError("case_id must be nonempty")
    if len(ids) != len(set(ids)):
        raise ValueError("case_id must be unique")
    return rows


def main():
    p = argparse.ArgumentParser(description="Outcome-blind frozen R2 + M1 + MSE batch pipeline")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--r2-workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-r2", action="store_true")
    p.add_argument("--skip-a0", action="store_true", help="Only useful when final_dynamic_row.json already exists and --resume is used")
    args = p.parse_args()
    if args.r2_workers < 1:
        p.error("--r2-workers must be >=1")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(
            f"Output directory is not empty: {args.output}. "
            "Use a fresh --output directory, or --resume only for the exact same inputs."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(args.manifest)
    if args.skip_a0:
        a0_rows = []
        for row in rows:
            saved = args.output / "cases" / text(row["case_id"]) / "final_dynamic_row.json"
            if not saved.is_file():
                raise FileNotFoundError(f"--skip-a0 requires existing {saved}")
            a0_rows.append(checked_saved_row(saved, row))
    else:
        a0_rows = run_a0_m1_mse(rows, args.output, args.resume)
    if args.skip_r2:
        r2_map, r2_unavailable = {}, {}
    else:
        try:
            r2_map, r2_unavailable = run_r2(
                rows,
                args.output,
                args.r2_workers,
                args.resume,
            )
        except ResumeMismatchError:
            raise
        except Exception as exc:
            r2_map = {}
            r2_unavailable = {
                text(row["case_id"]): {
                    "status": "failed",
                    "reason": f"r2_stage_failed:{type(exc).__name__}:{exc}",
                }
                for row in rows
            }
            r2_error = args.output / "r2" / "R2_STAGE_ERROR.txt"
            r2_error.parent.mkdir(parents=True, exist_ok=True)
            r2_error.write_text(traceback.format_exc(), encoding="utf-8")
    by_id = {r["case_id"]: dict(r) for r in a0_rows}
    final = []
    for src in rows:
        case = text(src["case_id"])
        row = by_id.get(case, {"case_id": case, "pipeline_version": PIPELINE_VERSION})
        if args.skip_r2:
            row.update(
                R2_frequency_cpm=None,
                R2_retained_posterior_region_count=None,
                R2_status="skipped",
                R2_failure_reason="skip_r2_requested",
                R2_version=R2_VERSION,
            )
        elif case in r2_map:
            row.update(r2_map[case])
        else:
            unavailable = r2_unavailable.get(
                case,
                {
                    "status": "failed",
                    "reason": "missing_r2_result",
                },
            )
            row.update(
                R2_frequency_cpm=None,
                R2_retained_posterior_region_count=None,
                R2_status=unavailable["status"],
                R2_failure_reason=unavailable["reason"],
                R2_version=R2_VERSION,
            )
        row.pop("a0_input_fingerprint", None)
        final.append(row)
    table = args.output / "FINAL_DYNAMIC_FEATURES.csv"
    write_csv(table, final)
    summary = {
        "pipeline_version": PIPELINE_VERSION, "outcomes_read": False,
        "case_count": len(final),
        "R2_valid": sum(r.get("R2_frequency_cpm") not in (None, "") for r in final),
        "M1_valid": sum(r.get("m1_prop_rate_min_per_min") not in (None, "") for r in final),
        "MSE_valid": sum(r.get("record_MSE_time_equal") not in (None, "") for r in final),
        "missing_values_are_zero": False,
        "main_dynamic_candidates": ["R2_frequency_cpm", "m1_prop_rate_min_per_min", "record_MSE_time_equal"],
        "final_table": str(table),
    }
    save_json(args.output / "FINAL_RUN_SUMMARY.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
