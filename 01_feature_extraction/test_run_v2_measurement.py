"""Engineering-only tests for the formal V2 measurement entrypoint.

No patient data, video decoding, tracking, R2, clinical input, or outcome access.
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


MODULE_PATH = Path(__file__).with_name("run_v2_measurement.py")
spec = importlib.util.spec_from_file_location("run_v2_measurement", MODULE_PATH)
entry = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(entry)


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic")
    return path


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    fields = [
        "case_id",
        "video",
        "annotation",
        "pose",
        "a0_tracks_cache",
        "a0_layout_cache",
        "a0_spacetime_cache",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class V2MeasurementEntryTests(unittest.TestCase):
    def test_commands_use_frozen_v1_and_generic_v2_without_cohort_locks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.csv"
            write_manifest(manifest, [{
                "case_id": "SYNTH_001",
                "a0_tracks_cache": str(touch(root / "tracks.npz")),
                "a0_layout_cache": str(touch(root / "layout.npz")),
            }])
            entry.validate_manifest(manifest)
            v1 = entry.build_v1_command(manifest, root / "run")
            v2 = entry.build_v2_command(manifest, root / "run")

        self.assertIn("--skip-r2", v1)
        self.assertIn("--no-compat-auto-features", v1)
        self.assertNotIn("--stage-b-r2", v2)
        self.assertNotIn("--expected-total", v2)
        self.assertNotIn("--expected-pilot-overlap", v2)
        self.assertNotIn("--clinical", v1 + v2)
        self.assertIn("run_v2_frozen_batch.py", Path(v2[1]).name)
        final_index = v1.index("--final-features") + 1
        work_index = v1.index("--work-dir") + 1
        v2_csv_index = v2.index("--v1-csv") + 1
        v1_work = Path(v1[work_index])
        v1_final = Path(v1[final_index])
        self.assertNotEqual(v1_final, v1_work / "FINAL_DYNAMIC_FEATURES.csv")
        self.assertEqual(v1_final.parent, v1_work)
        self.assertEqual(Path(v2[v2_csv_index]), v1_final)

    def test_patient_count_is_dynamic(self):
        for count in (1, 3):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rows = []
                for i in range(count):
                    rows.append({
                        "case_id": f"SYNTH_{i:03d}",
                        "a0_tracks_cache": str(touch(root / f"tracks_{i}.npz")),
                        "a0_layout_cache": str(touch(root / f"layout_{i}.npz")),
                    })
                manifest = root / "manifest.csv"
                write_manifest(manifest, rows)
                self.assertEqual(entry.validate_manifest(manifest), count)

    def test_generic_v2_export_is_self_contained_and_cohort_agnostic(self):
        v2_dir = MODULE_PATH.parent / "v2_shadow"
        semantic_path = v2_dir / "V2_FROZEN_SEMANTIC_SPEC.json"
        batch_path = v2_dir / "run_v2_frozen_batch.py"
        self.assertTrue(semantic_path.is_file())
        self.assertTrue(batch_path.is_file())
        semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
        self.assertEqual(semantic["primary_measurements"], [
            "v2_anterior_robust_amplitude",
            "v2_posterior_robust_amplitude",
            "v2_bilateral_corr_zero",
            "anterior_ER_mean_paired",
            "posterior_ER_mean_paired",
            "record_MSE_time_equal",
        ])
        self.assertEqual(
            semantic["excluded_from_final_primary_analysis"],
            ["R2_frequency_cpm"],
        )
        source = batch_path.read_text(encoding="utf-8")
        self.assertNotIn("outputs/v2_frozen_20261130/V2_FEATURE_SPEC.json", source)
        for value in ("counts['total']==273", "pilot_40_manifest"):
            self.assertNotIn(value, source)

    def test_spacetime_without_tracks_layout_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.csv"
            write_manifest(manifest, [{
                "case_id": "SYNTH_001",
                "a0_spacetime_cache": str(touch(root / "spacetime_2s.npz")),
            }])
            with self.assertRaisesRegex(ValueError, "spacetime_cache alone is insufficient"):
                entry.validate_manifest(manifest)

    def test_fresh_path_requires_video_annotation_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = touch(root / "video.mp4")
            annotation = touch(root / "annotation.json")
            pose = touch(root / "pose.npz")
            manifest = root / "manifest.csv"
            write_manifest(manifest, [{
                "case_id": "SYNTH_001",
                "video": str(video),
                "annotation": str(annotation),
                "pose": str(pose),
            }])
            self.assertEqual(entry.validate_manifest(manifest), 1)

    def test_main_reports_v2_output_and_never_adds_clinical_or_r2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.csv"
            write_manifest(manifest, [{
                "case_id": "SYNTH_001",
                "a0_tracks_cache": str(touch(root / "tracks.npz")),
                "a0_layout_cache": str(touch(root / "layout.npz")),
            }])
            work = root / "work"
            calls = []

            def fake_run(command):
                calls.append(command)
                if "run_feature_extraction.py" in Path(command[1]).name:
                    touch(work / "v1" / "V1_FINAL_DYNAMIC_FEATURES.csv")
                elif "run_v2_frozen_batch.py" in Path(command[1]).name:
                    touch(work / "v2" / "FINAL_DYNAMIC_FEATURES_V2.csv")

            v1_entry = touch(root / "run_feature_extraction.py")
            v2_entry = touch(root / "run_v2_frozen_batch.py")
            argv = ["run_v2_measurement.py", "--manifest", str(manifest), "--work-dir", str(work)]
            with patch.object(entry, "run_checked", side_effect=fake_run), \
                 patch.object(entry, "V1_ENTRY", v1_entry), \
                 patch.object(entry, "V2_ENTRY", v2_entry), \
                 patch.object(sys, "argv", argv):
                self.assertEqual(entry.main(), 0)

            flat = [part for command in calls for part in command]
            self.assertIn("--skip-r2", flat)
            self.assertNotIn("--stage-b-r2", flat)
            self.assertNotIn("--expected-total", flat)
            self.assertFalse(any("clinical" in part.lower() for part in flat))


if __name__ == "__main__":
    unittest.main(verbosity=2)
