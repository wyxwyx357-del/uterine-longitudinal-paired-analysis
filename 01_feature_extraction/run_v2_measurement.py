#!/usr/bin/env python3
"""Formal outcome-blind V2 measurement orchestrator.

This module contains no tracking or feature mathematics. It only validates the
measurement input contract, runs the frozen V1/A0 executor with R2 skipped, and
then runs the frozen V2 batch exporter.

Formal chain:
    manifest
      -> frozen V1/A0 execution (--skip-r2)
      -> run_v2_frozen_batch.py
      -> FINAL_DYNAMIC_FEATURES_V2.csv

Pregnancy outcomes and clinical-analysis inputs are never accepted or read.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
V1_ENTRY = ROOT / "run_feature_extraction.py"
V2_ENTRY = ROOT / "v2_shadow" / "run_v2_frozen_batch.py"
V2_SEMANTIC_SPEC = ROOT / "v2_shadow" / "V2_FROZEN_SEMANTIC_SPEC.json"


def _text(value: object) -> str:
    return "" if value is None else str(value).strip()


def _resolve(value: object, base: Path) -> Path | None:
    raw = _text(value)
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else base / path


def _require_file(path: Path | None, label: str, case_id: str) -> None:
    if path is None or not path.is_file():
        raise FileNotFoundError(f"{case_id}: missing_{label}_input")


def validate_manifest(manifest: Path) -> int:
    """Validate only the input contract; never inspect patient outcomes.

    Path A (fresh A0): video + annotation + pose.
    Path B (cached A0): a0_tracks_cache + a0_layout_cache, with optional
    a0_spacetime_cache.

    A spacetime cache by itself is deliberately rejected because frozen V2 also
    requires the matching tracks/layout pair.
    """
    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    base = manifest.resolve().parent
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "case_id" not in reader.fieldnames:
            raise ValueError("manifest must contain case_id")
        rows = list(reader)

    if not rows:
        raise ValueError("manifest contains no cases")

    seen: set[str] = set()
    for row in rows:
        case_id = _text(row.get("case_id"))
        if not case_id:
            raise ValueError("manifest contains blank case_id")
        if case_id in seen:
            raise ValueError(f"duplicate case_id: {case_id}")
        seen.add(case_id)

        tracks = _resolve(row.get("a0_tracks_cache"), base)
        layout = _resolve(row.get("a0_layout_cache"), base)
        spacetime = _resolve(row.get("a0_spacetime_cache"), base)

        has_tracks = tracks is not None
        has_layout = layout is not None
        has_spacetime = spacetime is not None

        if has_tracks or has_layout:
            if not (has_tracks and has_layout):
                raise ValueError(
                    f"{case_id}: a0_tracks_cache and a0_layout_cache must be supplied together"
                )
            _require_file(tracks, "a0_tracks_cache", case_id)
            _require_file(layout, "a0_layout_cache", case_id)
            if has_spacetime:
                _require_file(spacetime, "a0_spacetime_cache", case_id)
            continue

        if has_spacetime:
            raise ValueError(
                f"{case_id}: a0_spacetime_cache alone is insufficient for frozen V2; "
                "matching a0_tracks_cache and a0_layout_cache are required"
            )

        # Fresh frozen A0 path.
        _require_file(_resolve(row.get("video"), base), "video", case_id)
        _require_file(_resolve(row.get("annotation"), base), "annotation", case_id)
        _require_file(_resolve(row.get("pose"), base), "pose", case_id)

    return len(rows)


def build_v1_command(manifest: Path, work_dir: Path) -> list[str]:
    v1_work = work_dir / "v1"
    v1_final = work_dir / "v1" / "V1_FINAL_DYNAMIC_FEATURES.csv"
    return [
        sys.executable,
        str(V1_ENTRY),
        "--manifest",
        str(manifest.resolve()),
        "--work-dir",
        str(v1_work.resolve()),
        "--final-features",
        str(v1_final.resolve()),
        "--skip-r2",
        "--no-compat-auto-features",
    ]


def build_v2_command(manifest: Path, work_dir: Path) -> list[str]:
    v1_final = work_dir / "v1" / "V1_FINAL_DYNAMIC_FEATURES.csv"
    v2_dir = work_dir / "v2"
    return [
        sys.executable,
        str(V2_ENTRY),
        "--manifest",
        str(manifest.resolve()),
        "--v1-csv",
        str(v1_final.resolve()),
        "--output-dir",
        str(v2_dir.resolve()),
    ]


def run_checked(command: list[str]) -> None:
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run frozen A0/V1 then frozen V2 primary measurement export."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="New output directory for this formal V2 measurement run.",
    )
    args = parser.parse_args()

    if not V1_ENTRY.is_file():
        raise FileNotFoundError(V1_ENTRY)
    if not V2_ENTRY.is_file():
        raise FileNotFoundError(V2_ENTRY)
    if not V2_SEMANTIC_SPEC.is_file():
        raise FileNotFoundError(V2_SEMANTIC_SPEC)

    case_count = validate_manifest(args.manifest)

    work_dir = args.work_dir.resolve()
    if work_dir.exists():
        if any(work_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to use non-empty work directory: {work_dir}. "
                "Use a new directory for a formal run."
            )
    else:
        work_dir.mkdir(parents=True)

    v1_final = work_dir / "v1" / "V1_FINAL_DYNAMIC_FEATURES.csv"
    v2_dir = work_dir / "v2"
    final_v2 = v2_dir / "FINAL_DYNAMIC_FEATURES_V2.csv"

    run_checked(build_v1_command(args.manifest, work_dir))
    if not v1_final.is_file():
        raise FileNotFoundError(
            f"Frozen V1 stage completed without expected table: {v1_final}"
        )

    run_checked(build_v2_command(args.manifest, work_dir))
    if not final_v2.is_file():
        raise FileNotFoundError(
            f"Frozen V2 stage completed without expected table: {final_v2}"
        )

    print(f"case_count={case_count}")
    print(f"formal_v2_features={final_v2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
