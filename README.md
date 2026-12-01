# Uterine dynamic measurements and prespecified clinical analysis

This repository contains frozen measurement code, synthetic tests and analysis
entry points. Clinical tables, videos, annotations, trajectories, patient-level
features, private selection rules and generated results are local-only inputs.

## Final primary measurements

The locked measurement specification is v2-frozen-20261130-cov70-span70.
The six primary columns are:

- v2_anterior_robust_amplitude
- v2_posterior_robust_amplitude
- v2_bilateral_corr_zero
- anterior_ER_mean_paired
- posterior_ER_mean_paired
- record_MSE_time_equal

The publication name of the last variable is Inter-wall Energy-Ratio Mean Squared
Difference (ER-MSD; internal field: record_MSE_time_equal). It is not multiscale
entropy. See docs/FINAL_FEATURE_DEFINITIONS.md for interpretation and limits.

Measurement development and V2 feature freezing do not use pregnancy outcomes.
Stage A and downstream clinical analyses read authorized outcomes separately.
R2_frequency_cpm is outside final primary analysis on source-based construct
validity grounds; docs/R2_MEASUREMENT_SCOPE_AND_EXCLUSION.md states the precise
blinding scope and timing. M1 and centered pair-length variables are exploratory.

## Formal measurement entry

The single formal V2 measurement entrypoint is:

    python 01_feature_extraction/run_v2_measurement.py --manifest <manifest.csv> --work-dir <new_work_dir>

It runs the unchanged frozen V1/A0 executor with R2 skipped, then calls the
generic frozen V2 batch exporter. Patient count is read from the manifest and is
not hard-coded. `01_feature_extraction/run_feature_extraction.py` remains the
underlying V1 executor and is not the final V2 publication-feature entrypoint.

Two outcome-blind input paths are supported:

- Fresh A0: `video + annotation + pose.npz`.
- Cached A0: `a0_tracks_cache + a0_layout_cache` with optional
  `a0_spacetime_cache`.

A spacetime cache alone is insufficient for frozen V2 because the matching
tracks/layout pair is required for the V2 measurements. Clinical inputs are not
accepted by the formal measurement entrypoint. The generic exporter does not
require a previously generated local `outputs/.../V2_FEATURE_SPEC.json`.

## Layout

- 01_feature_extraction/run_v2_measurement.py: formal outcome-blind V2 measurement entry.
- 01_feature_extraction/frozen_runtime_20261126/: unchanged tracked V1/A0 baseline.
- 01_feature_extraction/v2_shadow/: frozen V2 numerical implementation, generic
  batch export and synthetic validation tests.
- 01_feature_extraction/v2_shadow/V2_FROZEN_SEMANTIC_SPEC.json: tracked V2
  semantic contract used by the generic exporter; no local outputs are required.
- 02_longitudinal_analysis/: optional downstream clinical analysis; it is not
  called by the formal measurement pipeline.
- docs/: public measurement definitions and scope decisions.
- data_raw/, outputs/, private/ and _private/: local-only ignored locations.

## Environment

Use the validated Python environment recorded with the sealed local analysis.
Root requirements and 02_longitudinal_analysis/requirements.txt declare direct
scientific dependencies. Exact reproduction retains the original environment,
random sources, split seeds and fixed model parameters.

Fresh A0 tracking from video requires CUDA-enabled OpenCV with CUDA Sparse PyrLK.
Do not replace it with opencv-python or opencv-contrib-python. Reusing complete
A0 caches and running the V2 feature/export layer does not invoke video tracking,
so those paths and the synthetic V2 tests do not require a CUDA tracking run.
Clinical analysis does not substitute a tracking algorithm. In a source archive
without `.git` metadata, ordinary V2 export records Git provenance as unavailable;
explicit integrity-baseline runs retain the strict Git/SHA checks.

## Explicit clinical-analysis inputs

All three analysis scripts require --features, --spec, --clinical-excel and
--out-dir. They do not search a desktop or guess a clinical filename. Duplicate
examinations additionally require --dedup-override with explicit local selection
rules; no study identifier is embedded as a fallback.

Example with neutral paths:

    python 02_longitudinal_analysis/eval_final_publication_tables.py --features data_raw/features.csv --spec data_raw/feature_spec.json --clinical-excel data_raw/clinical.xlsx --out-dir outputs/final_tables --dedup-override _private/dedup_override.json

The other entry points are eval_stage_a_classifier.py and stage_a_hq_embryo.py
with the same path arguments. Distribute the shared parsing and cohort helpers
and their tests together.

A synthetic-only duplicate-rule example:

    {"expected_raw_rows": 3, "expected_unique_exams": 2, "duplicates": [{"case_id": "SYNTH_CASE_01", "data_row_positions": [1, 3], "keep_data_row": 1}]}

Positions count data rows, excluding the header. Rules must match all duplicates,
their positions and the selected row. Missing or stale rules fail. Actual rules
remain in an ignored private location.

Final prediction fixes L2 logistic models at C=1.0 and C=0.1, unweighted as primary
and balanced as sensitivity. Preprocessing and two prespecified interactions are
fitted within training folds. Discrimination, calibration, decision curves and
adjusted association are separate outputs. Unweighted probabilities are not
automatically calibrated. Nonconvergent sparse-pathology estimates remain
missing; there is no undisclosed replacement estimator.

## Synthetic tests

    python 01_feature_extraction/v2_shadow/test_shadow.py
    python 01_feature_extraction/v2_shadow/test_v2_frozen_export.py
    python 01_feature_extraction/v2_shadow/test_v2_frozen_batch.py
    python 01_feature_extraction/test_run_v2_measurement.py
    python 02_longitudinal_analysis/test_eval_stage_a_classifier.py
    python 02_longitudinal_analysis/test_eval_final_publication_tables.py

Tests use synthetic identifiers and inputs. Private cohort reproduction is an
additional local check, not a reason to expose patient data in CI.

## Data and release boundaries

Do not commit clinical workbooks, videos, NPZ/CSV features, images, private JSON,
patient rows, reports, logs or caches. Existing single-row CSV templates in the
tracked frozen runtime are synthetic interface examples and remain unchanged.
Ignoring files does not remove earlier Git history.

Release checks compare scientific CSV rows, columns, categories, missing
positions and numbers exactly with sealed local results. Runtime metadata,
output paths and release-source hashes may differ. Numerical tolerances and
random seeds are not changed to force agreement. Frozen originals and sealed
outputs remain untouched. Publication does not imply external validation or
causal interpretation of observational associations.
