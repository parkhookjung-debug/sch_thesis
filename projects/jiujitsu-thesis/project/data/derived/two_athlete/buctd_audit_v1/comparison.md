# CTD Comparison: Descriptive Diagnostics Only

No independent accuracy, injury recall or verified ownership is measured.

| Configuration | Seated knee/head flags / 76 | Inverted flags / 76 | Seated upper delta px | Inverted upper delta px |
|---|---:|---:|---:|---:|
| coam/rtmo_all | 29 | 6 | 101.19 | 26.13 |
| coam/rtmo_upper | 16 | 5 | 21.37 | 18.08 |
| coam/pmpose_all | 10 | 6 | 160.93 | 38.48 |
| coam/rtmo_iter3 | 20 | 8 | 91.49 | 25.49 |
| coam/rtmo_all_upright | 17 | 15 | 146.94 | 42.97 |
| coam/rtmo_upper_upright | 12 | 2 | 22.52 | 38.10 |
| prenet/rtmo_all | 12 | 1 | 4.74 | 6.10 |
| prenet/rtmo_upper | 14 | 2 | 4.85 | 6.09 |
| prenet/pmpose_all | 1 | 1 | 4.82 | 5.72 |
| prenet/rtmo_all_upright | 7 | 3 | 6.41 | 7.84 |
| prenet/rtmo_upper_upright | 9 | 0 | 6.57 | 8.88 |
| prior_pmpose/no_mask | 0 | 0 | 4.61 | 5.67 |
| prior_pmpose/upper_mask | 3 | 0 | 4.70 | 5.96 |
| prior_pmpose/visibility_mask | 3 | 0 | 4.67 | 5.89 |

912 actual batch forwards; two people per batch; 11 new configurations, 2 architectures.
Recomputed current RGB/condition tensor hashes for every pass. No model loaded by this audit.

Two short correlated clip segments, not 42 independent trials
Upper consistency uses RTMO predictions, not independent identity ground truth
Knee-head proximity can occur in real grappling; it is not a labelled error rate
Upright changes context/scale as well as orientation and uses unverified current hips
GPU times exclude detection, tracking, preprocessing and I/O; prior PMPose is not comparable
