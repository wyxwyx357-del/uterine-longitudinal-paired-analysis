# Final frozen primary measurements

The measurement specification is v2-frozen-20261130-cov70-span70.
Measurement development and feature freezing do not use pregnancy outcomes.
Clinical association and prediction are separate, explicitly outcome-reading analyses.

| Internal column | Interpretation | Status |
| --- | --- | --- |
| v2_anterior_robust_amplitude | Anterior spatial mean of frozen section-level, band-limited interval radial strain variability | Primary |
| v2_posterior_robust_amplitude | Posterior counterpart under the same fixed measurement and support rules | Primary |
| v2_bilateral_corr_zero | Zero-lag correlation of the aligned filtered interval-strain wall signals, with frozen Fisher aggregation | Primary |
| anterior_ER_mean_paired | Anterior energy-ratio summary over paired supported windows from frozen V1 | Primary |
| posterior_ER_mean_paired | Posterior energy-ratio summary over the same paired support from frozen V1 | Primary |
| record_MSE_time_equal | Inter-wall Energy-Ratio Mean Squared Difference (ER-MSD; internal field: record_MSE_time_equal) | Primary |

V2 amplitude uses the native interval epsilon map, the locked 0.5-5 cpm band,
within-continuous-block SD pooling and the prescribed spatial aggregation.
The spatial rule requires coverage at least 0.70 and longitudinal span at least
0.70 of the prescribed region. These are locked measurement rules, not
outcome-selected thresholds. V1 two-second measurement intervals, twenty-second
paired windows, masks, continuity boundaries and formulas remain unchanged.
Refer to v2_shadow/protocol.py, features.py and export_v2_frozen.py for exact
aggregation and QC; the numerical source is authoritative.

ER-MSD is not multiscale entropy, an event frequency, a contraction count, or
proof that two walls participate in one propagating event. Zero-lag correlation
alone does not establish physiological coordination. Interval-strain amplitude
is not a validated amplitude of an individual wave.

Missing measurements remain missing, never zero-filled. V1 amplitudes are legacy
references and must not enter a model with their corresponding V2 amplitudes.
M1 and centered pair-length measurements are exploratory. R2_frequency_cpm is
outside the final primary feature set.

Release cleanup changes input plumbing, synthetic test aliases and documentation
only. Tracked frozen V1 files are not edited. New release-source hashes must not
be represented as the original source-byte hashes.
