# Pose-guided instance segmentation and lower-candidate regeneration v70

Same 12 repeatedly used development frames, 26 visible lower points; owner+position on four eligible frames /10 points only. Not an independent benchmark.

| Method | Position10 /26 | Position20 /26 | Owner+position10 /10 | Owner+position20 /10 | Candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| input_rtmw | 19 | 21 | 3 | 4 | 80 |
| maskpose_no_mask | 17 | 21 | 2 | 5 | 80 |
| appearance_history_025 | 17 | 21 | 3 | 6 | 80 |
| rtmo_upper | 17 | 21 | 3 | 5 | 80 |
| pmpose_upper | 16 | 20 | 2 | 5 | 80 |
| pmpose_all | 15 | 20 | 1 | 4 | 80 |
| pmpose_upper_negative | 18 | 21 | 3 | 6 | 80 |
| pmpose_no_mask | 17 | 21 | 2 | 5 | 80 |

## Protocol and limits

Four mask conditions share the same SAM-pose2seg weights, image encoder, current RGB, boxes and MaskPose model at alpha=0.25. RTMO upper response prompts are not visibility probabilities.
PMPose provides actual presence and visibility fields. Upper-only selection uses COCO indices 0..12; all-body uses merged 23. Select <=3 finite in-image points, with PM probabilities >=0.5. This differs from the paper benchmark and is not a reproduction.
The negative-prompt arm adds <=3 rival upper points separated >=12px from all selected own positives. Negative prompts are a context-dependent ablation, not assumed superior.
SAM receives no box or human prompt. Independent masks may overlap or select the same person. SAM model scores, prompt coverage and pair IoU are not segmentation accuracy.
Missing automatic prompts or masks with <16 pixels abstain for that condition without unmasked fallback. References remain in all denominators. Four no-pair frames keep the old unassigned singleton candidates.
PMPose unmasked lower points are scored separately, to distinguish a pose-model change from a mask effect. Reused RTMW, unmasked MaskPose and DINO-mask baselines are exact unchanged v69 predictions.
PMPose examples: 16 + 2 repeats; MaskPose examples: 64 + 2 repeats; each uses official flip test (2x backbone examples).
SAM image examples: 8 + 1 repeats; mask decoder queries: 64 + 8 repeats.
Frozen weights, zero training/annotation writes, existing human torso mapping for scoring only, no new DINO inference. No method promotion, no verified persistent IDs, no joint torque/injury/clinical claim.
[SAM-pose2seg](https://arxiv.org/abs/2601.08982), [BMPv2](https://arxiv.org/abs/2601.15200), [official code](https://github.com/MiraPurkrabek/BBoxMaskPose).
Bounded component chaining only: not full iterative BMPv2, not official AP reproduction, no 3D model executed. Old diagnostic data contain mixed scene types and background people; do not generalize to a strictly two-athlete BJJ dataset.
