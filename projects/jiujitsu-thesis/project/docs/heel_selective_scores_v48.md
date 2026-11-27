# Source-Held Selective Diagnosis v48

Exploratory development comparison, NOT independent confirmation or clinical validation.
Abstention means human review needed, NEVER non-target or safe. All scores are overlapping centers, not seconds.

| Variant | Seed | Auto coverage | Accepted error | FP | FN | Positive abstentions | Positive auto recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| teacher | 2701 | 100.00% | 33.33% | 60 | 12 | 0 | 91.18% |
| confidence_080 | 2701 | 0.00% | NA | 0 | 0 | 136 | 0.00% |
| confidence_090 | 2701 | 0.00% | NA | 0 | 0 | 136 | 0.00% |
| confidence_095 | 2701 | 0.00% | NA | 0 | 0 | 136 | 0.00% |
| source_specialist_agreement | 2701 | 3.24% | 100.00% | 1 | 6 | 130 | 0.00% |
| inner_source_threshold | 2701 | 0.00% | NA | 0 | 0 | 136 | 0.00% |
| teacher | 2702 | 100.00% | 33.33% | 60 | 12 | 0 | 91.18% |
| confidence_080 | 2702 | 0.00% | NA | 0 | 0 | 136 | 0.00% |
| confidence_090 | 2702 | 0.00% | NA | 0 | 0 | 136 | 0.00% |
| confidence_095 | 2702 | 0.00% | NA | 0 | 0 | 136 | 0.00% |
| source_specialist_agreement | 2702 | 3.24% | 100.00% | 1 | 6 | 130 | 0.00% |
| inner_source_threshold | 2702 | 0.00% | NA | 0 | 0 | 136 | 0.00% |
| teacher | 2703 | 100.00% | 33.33% | 60 | 12 | 0 | 91.18% |
| confidence_080 | 2703 | 0.00% | NA | 0 | 0 | 136 | 0.00% |
| confidence_090 | 2703 | 0.00% | NA | 0 | 0 | 136 | 0.00% |
| confidence_095 | 2703 | 0.00% | NA | 0 | 0 | 136 | 0.00% |
| source_specialist_agreement | 2703 | 3.24% | 100.00% | 1 | 6 | 130 | 0.00% |
| inner_source_threshold | 2703 | 0.00% | NA | 0 | 0 | 136 | 0.00% |

## Per Source (Seed 2701)

| Source | Variant | Coverage | Accepted error | Negative/positive auto coverage |
| --- | --- | --- | --- | --- |
| battlebeetle_penco_session | teacher | 100.00% | 13.73% | 100.00%/100.00% |
| cobrinha_footlock_7v9t | teacher | 100.00% | 54.55% | 100.00%/100.00% |
| strong_for_life_demo_OB5Z | teacher | 100.00% | 29.29% | 100.00%/100.00% |
| battlebeetle_penco_session | confidence_080 | 0.00% | NA | 0.00%/0.00% |
| cobrinha_footlock_7v9t | confidence_080 | 0.00% | NA | 0.00%/0.00% |
| strong_for_life_demo_OB5Z | confidence_080 | 0.00% | NA | 0.00%/0.00% |
| battlebeetle_penco_session | confidence_090 | 0.00% | NA | 0.00%/0.00% |
| cobrinha_footlock_7v9t | confidence_090 | 0.00% | NA | 0.00%/0.00% |
| strong_for_life_demo_OB5Z | confidence_090 | 0.00% | NA | 0.00%/0.00% |
| battlebeetle_penco_session | confidence_095 | 0.00% | NA | 0.00%/0.00% |
| cobrinha_footlock_7v9t | confidence_095 | 0.00% | NA | 0.00%/0.00% |
| strong_for_life_demo_OB5Z | confidence_095 | 0.00% | NA | 0.00%/0.00% |
| battlebeetle_penco_session | source_specialist_agreement | 11.76% | 100.00% | 0.00%/12.00% |
| cobrinha_footlock_7v9t | source_specialist_agreement | 1.52% | 100.00% | 2.00%/0.00% |
| strong_for_life_demo_OB5Z | source_specialist_agreement | 0.00% | NA | 0.00%/0.00% |
| battlebeetle_penco_session | inner_source_threshold | 0.00% | NA | 0.00%/0.00% |
| cobrinha_footlock_7v9t | inner_source_threshold | 0.00% | NA | 0.00%/0.00% |
| strong_for_life_demo_OB5Z | inner_source_threshold | 0.00% | NA | 0.00%/0.00% |

## Nested Gate Decisions

- Seed 2701, held battlebeetle_penco_session: threshold=None; all-abstain fallback=True.
- Seed 2701, held cobrinha_footlock_7v9t: threshold=None; all-abstain fallback=True.
- Seed 2701, held strong_for_life_demo_OB5Z: threshold=None; all-abstain fallback=True.
- Seed 2702, held battlebeetle_penco_session: threshold=None; all-abstain fallback=True.
- Seed 2702, held cobrinha_footlock_7v9t: threshold=None; all-abstain fallback=True.
- Seed 2702, held strong_for_life_demo_OB5Z: threshold=None; all-abstain fallback=True.
- Seed 2703, held battlebeetle_penco_session: threshold=None; all-abstain fallback=True.
- Seed 2703, held cobrinha_footlock_7v9t: threshold=None; all-abstain fallback=True.
- Seed 2703, held strong_for_life_demo_OB5Z: threshold=None; all-abstain fallback=True.

## Validity Limits

Source class counts [non-target, target]: `{'battlebeetle_penco_session': [1, 50], 'cobrinha_footlock_7v9t': [50, 16], 'strong_for_life_demo_OB5Z': [29, 70]}`.
Only three original source groups, one model-assisted human reviewer, no independent test. No second-reviewer reliability.
Do not infer injury, torque, tap, release, athlete ID or limb ownership accuracy from these results.
Fixed 0.8/0.9/0.95 are uncalibrated softmax gates, NOT 80/90/95 percent reliable.
Nested gate uses inner single-source specialists only; no outer answer enters threshold selection.
The final two-source teacher differs from inner one-source models; threshold transfer is not established.
Inner empirical error limits have no statistical safety guarantee: overlapping windows and source shift violate naive independent-sample interpretations.
Abstaining every example yields NA error and zero coverage, NOT perfect accuracy.
All variants are reported. No winning threshold or model is selected from outer results.
900 actual head optimizer steps; zero encoder/teacher updates; human revisions preserved.

## Primary References

- [Geifman and El-Yaniv, Selective Classification (2017)](https://arxiv.org/abs/1705.08500): reject option motivates joint error/coverage reporting; not a reproduction of its risk-bound algorithm.
- [Guo et al., Calibration (2017)](https://proceedings.mlr.press/v70/guo17a.html): motivates distinguishing softmax confidence from calibration; temperature scaling is NOT implemented here.
- [Ovadia et al., Dataset Shift (2019)](https://arxiv.org/abs/1906.02530): motivates source-shift uncertainty audit; no conformal or clinical guarantee.
