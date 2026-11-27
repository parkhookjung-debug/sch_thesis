# RTMW Whole-Body Feasibility v66

Fixed 32 center frames, four per operational source group. No labels, manual boxes, fits or model promotion.
Counters are availability/geometry diagnostics, NOT pose/contact/ownership accuracy.

| Group | Frames | Auto box pairs | Raw candidate frames | Gated candidate frames | Unknown |
| --- | ---: | ---: | ---: | ---: | ---: |
| battlebeetle_penco_session | 4 | 1 | 0 | 0 | 4 |
| cobrinha_footlock_7v9t | 4 | 2 | 1 | 1 | 3 |
| strong_for_life_demo_OB5Z | 4 | 2 | 2 | 1 | 3 |
| v50_EQxraY_GIkQ_publisher_session_pending | 4 | 2 | 1 | 1 | 3 |
| v50_EfBYDWe4SRE_publisher_session_pending | 4 | 1 | 1 | 1 | 3 |
| v50_Yg3-k-tEaxI_publisher_session_pending | 4 | 3 | 1 | 0 | 4 |
| v50_otCtiQDiP1c_publisher_session_pending | 4 | 2 | 1 | 1 | 3 |
| v50_xnsPymfgZu4_publisher_session_pending | 4 | 3 | 1 | 1 | 3 |

## Interpretation

Slots are frame-local detector hypotheses, not persistent athlete IDs. Torso agreement can preserve shared errors.
A confidence score is not visibility. Geometric continuity cannot prove physical ownership or heel grip.
Missing/rejected proposals remain unknown, never negative labels. Near-coincident heels can also be real contact.
No torque, injury probability, tap/release latency, real-time or classifier improvement is established.
The model/resolution differ from RTMO: overlays are diagnostic, not a controlled pose accuracy comparison.
Sources are reused development videos; operational source groups need not be independent athletes/sessions.
Existing human answers, feature banks, weights and production behavior are protected and unchanged.

[RTMW paper](https://arxiv.org/abs/2407.08634)
[Official joint mapping](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/coco_wholebody.py)
