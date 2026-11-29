#!/usr/bin/env python3
"""Thin orchestrator for the two existing V1 chains.

This file contains no tracking, feature, or statistical implementation.
Feature extraction never receives the clinical workbook path or longitudinal
environment variables.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
FEATURE_ENTRY = ROOT / "01_feature_extraction" / "run_feature_extraction.py"
LONGITUDINAL_ROOT = ROOT / "02_longitudinal_analysis"
LONGITUDINAL_STAGES = (
    "01_build_master_table.py",
    "02_delta_and_qc.py",
    "03_module_comovement.py",
)
OUTCOME_STAGE = "04_outcome_self_control.py"
LONGITUDINAL_ENV_KEYS = (
    "UTERINE_CLINICAL_EXCEL",
    "UTERINE_FINAL_DYNAMIC_FEATURES_CSV",
    "UTERINE_LONGITUDINAL_OUTPUTS_DIR",
)


def run_checked(command: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    completed = subprocess.run(command, cwd=cwd, env=env, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(command)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run V1 feature extraction and optional longitudinal analysis."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--clinical", type=Path)
    parser.add_argument("--r2-workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-r2", action="store_true")
    parser.add_argument("--replace-published-output", action="store_true")
    parser.add_argument("--run-outcome-self-control", action="store_true")
    args = parser.parse_args()

    if args.run_outcome_self_control and args.clinical is None:
        parser.error("--run-outcome-self-control requires --clinical")
    if not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)
    if args.clinical is not None and not args.clinical.is_file():
        raise FileNotFoundError(args.clinical)
    if args.r2_workers < 1:
        parser.error("--r2-workers must be >= 1")

    work_dir = args.work_dir.resolve()
    extraction_work = work_dir / "01_extraction"
    longitudinal_work = work_dir / "02_longitudinal"
    final_features = work_dir / "FINAL_DYNAMIC_FEATURES.csv"
    work_dir.mkdir(parents=True, exist_ok=True)

    extraction_env = os.environ.copy()
    for key in LONGITUDINAL_ENV_KEYS:
        extraction_env.pop(key, None)

    feature_command = [
        sys.executable,
        str(FEATURE_ENTRY),
        "--manifest",
        str(args.manifest.resolve()),
        "--work-dir",
        str(extraction_work),
        "--final-features",
        str(final_features),
        "--no-compat-auto-features",
        "--r2-workers",
        str(args.r2_workers),
    ]
    if args.resume:
        feature_command.append("--resume")
    if args.skip_r2:
        feature_command.append("--skip-r2")
    if args.replace_published_output:
        feature_command.append("--replace-published-output")

    run_checked(feature_command, cwd=ROOT, env=extraction_env)

    if args.clinical is None:
        print(f"final_features={final_features}")
        return 0

    longitudinal_env = os.environ.copy()
    longitudinal_env["UTERINE_CLINICAL_EXCEL"] = str(args.clinical.resolve())
    longitudinal_env["UTERINE_FINAL_DYNAMIC_FEATURES_CSV"] = str(final_features)
    longitudinal_env["UTERINE_LONGITUDINAL_OUTPUTS_DIR"] = str(longitudinal_work)

    for stage in LONGITUDINAL_STAGES:
        run_checked(
            [sys.executable, str(LONGITUDINAL_ROOT / stage)],
            cwd=LONGITUDINAL_ROOT,
            env=longitudinal_env,
        )

    if args.run_outcome_self_control:
        run_checked(
            [sys.executable, str(LONGITUDINAL_ROOT / OUTCOME_STAGE)],
            cwd=LONGITUDINAL_ROOT,
            env=longitudinal_env,
        )

    print(f"final_features={final_features}")
    print(f"longitudinal_outputs={longitudinal_work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
