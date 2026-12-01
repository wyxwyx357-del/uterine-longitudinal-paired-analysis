# R2 measurement scope and exclusion from primary analysis

R2_outcomes_read = false denotes that patient-level R2 results were not jointly
read with pregnancy outcomes for the measurement-scope decision. This document
does not report R2 associations, discrimination, frequency distributions or
outcome-based feature selection.

Timing must be described accurately: stage A had already evaluated clinical
outcomes. The later R2 source review cannot be presented as an original
preregistration made before anyone had seen those outcomes. The source-review
step precedes clinical input loading in the final table runner, which reads no
R2 result directory.

## Source-based reasons

1. extract_longitudinal_frequency.py projects corrected displacement relative to
   initial positions onto fixed local cervix-to-fundus tangents, then averages
   selected points. It does not measure local inter-point strain. Upstream
   selection requires at least two points; code alone does not establish that
   every recording uses exactly two or three points.
2. The fixed search band is 0.50-5.00 cpm. There is a numerical nearly-constant
   energy check, but no independently validated physiological movement-amplitude
   threshold or explicit zero-cpm stationary-state output. Missing is not zero.
3. Earlier radial code includes paired_deformation_support. Longitudinal
   retention does not call that check. Coherent point displacement and
   same-frequency background warnings cannot alone distinguish local
   peristaltic deformation from residual whole-wall motion. This does not prove
   that every previously calculated R2 measurement is an artifact.
4. Search-boundary hits are recorded, not independently excluded; target fit
   score has no absolute minimum gate. Existing duration, cycle,
   periodic-versus-quadratic-trend and tracking-quality requirements still apply.
   Patient aggregation in run_final_batch.py explicitly selects posterior
   regions, excluding the anterior wall from that patient frequency.

R2_frequency_cpm is therefore excluded from final primary predictors, forest
tables and pathology sensitivity models on construct-validity grounds.
Engineering runs may be archived separately. No frozen source, quality
threshold, frequency bound, tolerance or random seed changes with this decision.

The private dated audit and original frozen outputs remain local. This public
method document contains no patient identifiers, cohort rows or local inputs.
