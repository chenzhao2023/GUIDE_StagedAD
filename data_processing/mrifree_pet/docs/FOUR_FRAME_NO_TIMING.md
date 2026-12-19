# Four-frame processing without phase or timing eligibility checks

Add `--frame-policy four-frame-no-timing` to a raw streaming command. The default `protocol` policy is retained for existing workflows.

This explicit mode requires exactly four complete spatial volumes. It ignores early/late descriptions, injection-to-scan timing, overall acquisition duration and frame contiguity as eligibility criteria. Timing tags may still identify/order distinct volumes; the adapter cannot invent four volumes if neither geometry plus reference tags nor timestamps unambiguously separate them. One, two, three or sixteen frames fail this policy.

Subject/date ownership, file identity, quantitative corrections and units, supported/known orientation, spatial consistency, slice completeness and image coverage checks remain active. Unequal-duration CNTS frames still require count-rate calibration. Interfile lacking verified orientation/byte order/scaling and ECAT unknown orientation remain unsupported.

Motion averaging uses valid recorded durations as weights when available; if unavailable/inconsistent, all four frames get equal weights. Source metadata and weighting basis remain in input_provenance.json. No original scan files are modified.

New output rows include:

- `frame_policy = four-frame-no-timing`
- `timing_verification = not_evaluated_four_frame`
- `suvr_interpretation = timing_unchecked_research_ratio`
- Actual and nominal acquisition-window columns remain blank; no late-phase timing is fabricated.

These are exploratory uptake ratios and must not be presented as validated late-phase amyloid measurements or used with an unvalidated Centiloid/Aβ threshold. Existing successful rows remain untouched/skipped; they are not relabelled as this policy. New results are appended to the chosen aggregate, with policy metadata distinguishing them.

Example: reuse the prior ADNI2 failed-scan command, add `--frame-policy four-frame-no-timing`, and keep `--retry-failed-from reports/adni2_failed_retry_20261116/failed_scans_initial_1038.csv --output outputs/ADNI2_FBP_full_run`. Failure attempts continue to append to the failure history. The previous protocol-based 555-eligible audit does not describe eligibility under this different four-frame policy.
