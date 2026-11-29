"""Synthetic tests for the thin root-level pipeline orchestrator."""
from pathlib import Path
import importlib.util
import os
import subprocess
import sys
import tempfile
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent


def load_pipeline():
    spec = importlib.util.spec_from_file_location("pipeline_entry", ROOT / "run_pipeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def invoke(module, argv):
    with patch.object(sys, "argv", ["run_pipeline.py"] + list(map(str, argv))):
        return module.main()


def test_manifest_only():
    module = load_pipeline()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        manifest = p / "manifest.csv"
        manifest.write_text("case_id\n00123\n", encoding="utf-8")
        calls = []

        def fake(command, *, cwd, env):
            calls.append((list(command), cwd, dict(env)))
            (p / "work" / "FINAL_DYNAMIC_FEATURES.csv").parent.mkdir(parents=True, exist_ok=True)
            (p / "work" / "FINAL_DYNAMIC_FEATURES.csv").write_text("case_id\n00123\n", encoding="utf-8")

        os.environ["UTERINE_CLINICAL_EXCEL"] = "SHOULD_NOT_LEAK.xlsx"
        try:
            with patch.object(module, "run_checked", fake):
                assert invoke(module, ["--manifest", manifest, "--work-dir", p / "work"]) == 0
        finally:
            os.environ.pop("UTERINE_CLINICAL_EXCEL", None)
        assert len(calls) == 1
        assert calls[0][0][1].endswith("run_feature_extraction.py")
        assert "UTERINE_CLINICAL_EXCEL" not in calls[0][2]


def test_manifest_plus_clinical_order_and_isolation():
    module = load_pipeline()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        manifest = p / "manifest.csv"
        clinical = p / "clinical.xlsx"
        manifest.write_text("case_id\n00123\n", encoding="utf-8")
        clinical.write_bytes(b"synthetic")
        calls = []

        def fake(command, *, cwd, env):
            calls.append((list(command), cwd, dict(env)))
            if command[1].endswith("run_feature_extraction.py"):
                target = Path(command[command.index("--final-features") + 1])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("case_id\n00123\n", encoding="utf-8")

        with patch.object(module, "run_checked", fake):
            assert invoke(module, ["--manifest", manifest, "--clinical", clinical, "--work-dir", p / "work"]) == 0

        names = [Path(call[0][1]).name for call in calls]
        assert names == [
            "run_feature_extraction.py",
            "01_build_master_table.py",
            "02_delta_and_qc.py",
            "03_module_comovement.py",
        ]
        assert "UTERINE_CLINICAL_EXCEL" not in calls[0][2]
        assert str(clinical.resolve()) not in " ".join(calls[0][0])
        for _, _, env in calls[1:]:
            assert env["UTERINE_CLINICAL_EXCEL"] == str(clinical.resolve())


def test_outcome_requires_explicit_flag_and_clinical():
    module = load_pipeline()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        manifest = p / "manifest.csv"
        clinical = p / "clinical.xlsx"
        manifest.write_text("case_id\n00123\n", encoding="utf-8")
        clinical.write_bytes(b"synthetic")
        calls = []

        def fake(command, *, cwd, env):
            calls.append(Path(command[1]).name)
            if command[1].endswith("run_feature_extraction.py"):
                target = Path(command[command.index("--final-features") + 1])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("case_id\n00123\n", encoding="utf-8")

        with patch.object(module, "run_checked", fake):
            assert invoke(module, [
                "--manifest", manifest,
                "--clinical", clinical,
                "--work-dir", p / "work",
                "--run-outcome-self-control",
            ]) == 0
        assert calls[-1] == "04_outcome_self_control.py"

        try:
            invoke(module, [
                "--manifest", manifest,
                "--work-dir", p / "work2",
                "--run-outcome-self-control",
            ])
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("Expected parser error without --clinical")


def main():
    test_manifest_only()
    print("test_manifest_only: PASS")
    test_manifest_plus_clinical_order_and_isolation()
    print("test_manifest_plus_clinical_order_and_isolation: PASS")
    test_outcome_requires_explicit_flag_and_clinical()
    print("test_outcome_requires_explicit_flag_and_clinical: PASS")
    print("PIPELINE ENTRYPOINT: 3/3 PASS")


if __name__ == "__main__":
    main()
