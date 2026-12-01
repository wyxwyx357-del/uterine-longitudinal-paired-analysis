"""Prespecified experiment grid; no data-driven selection or patient settings."""
SEEDS = tuple(range(202601, 202611))
COVERAGES = (1.0, .8, .7, .6)
SPANS = (0., .7)
STATS = ('SD', 'MAD', 'P90')
POOLS = ('mean', 'median')
S_RANGE = (.2, .8)
JITTER_PX = (.1, .25, .5)
DURATIONS = (60, 80, 120)
FREQUENCIES_CPM = (.8, 1.5, 3.)
STRAINS = (.005, .02, .05)
CALIBRATION_TEXTURES = (8101,)
VALIDATION_TEXTURES = (8102, 8103)
SYNTHETIC_DT_S = .2
NEGATIVES = ('static', 'brightness_global', 'brightness_focal',
             'rigid_motion_perfect', 'rigid_motion_0p25px')
THRESHOLD_RULES = ('P95', 'P99', 'P99.5', '3MAD', '4MAD', '3RMS')
PRELOCKED = dict(
    version='V2_SHADOW_3_PLUS_1_20261130', outcomes_read=False,
    seeds=SEEDS, coverages=COVERAGES, minimum_sections=3,
    span_constraints=SPANS, time_statistics=STATS, spatial_pools=POOLS,
    s_range=S_RANGE, jitter_px=JITTER_PX, synthetic_duration_s=DURATIONS,
    sync_frequency_cpm=FREQUENCIES_CPM, strain_amplitudes=STRAINS,
    calibration_textures=CALIBRATION_TEXTURES, validation_textures=VALIDATION_TEXTURES,
    synthetic_dt_s=SYNTHETIC_DT_S, negatives=NEGATIVES,
    travelling_wave=dict(frequency_cpm=1.5, strain=.02, directions=['C2F','F2C'],
                         coupling=['in_phase','anti_phase','independent'],
                         independent_posterior_frequency_cpm=2.3, posterior_phase_rad=.7),
    rigid_motion=dict(translation_amplitude_px=3, rotation_amplitude_deg=2,
                      residual_translation_amplitude_px=.25, frequency_cpm=2),
    brightness=dict(global_amplitude_fraction=.1, focal_amplitude_fraction=.1,
                    frequency_cpm=2, tested_separately=True),
    calibration='Only frozen-CUDA-tracker measured rigid A_filt; pool native samples across 60/80/120 s within each rigid condition separately; texture 8101 only',
    truth='Known material coordinates only for reference/error; never used as a noise bank',
    min_common_run_s=15, min_pair_length_run_s=15,
    filter='Unmodified frozen V1 band_limited_signal / filtered_runs; 0.5-5 cpm; native V1 >=12 s sample-count rule',
    bilateral_common_duration='Equal-pair mean of common supported interval-union seconds; also output sum of pair-seconds',
    bilateral_activity='Median across analyzable pairs of minimum wall MAD on common filtered samples',
    active_time='Per-section active/native-supported fraction then equal-section wall mean; bilateral overlap=both active/common support; Jaccard also reported',
    complete_stress_subset='Original published V1 both-wall amplitudes and MSE finite; no outcome selection',
    temporal_tests=['trim_both_10pct','start_plus_5s','end_minus_5s','truncate_30s_aux'],
    temporal_seed_rule='Deterministic boundaries: one unique realization, explicitly repeated seed summaries have identical min/max',
    ICC='ICC(A,1): two-way random absolute-agreement single measurement; negative values retained',
    no_threshold_selection=True, no_roi_subset_search=True,
    real_tracking_rerun=False, real_denominator=26, input_inventory_denominator=40)
