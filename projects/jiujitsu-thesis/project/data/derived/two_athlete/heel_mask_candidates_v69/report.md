# Automatic-mask-conditioned candidate regeneration v69

Same 12 development frames /26 visible reference points; owner+position only on four frames /10 points. Single reviewer, repeatedly used reference, not independent accuracy.

| Method | Position 10px /26 | Position 20px /26 | Owner+position 10px /10 | Owner+position 20px /10 | Candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| input_rtmw | 19 | 21 | 3 | 4 | 80 |
| no_mask | 17 | 21 | 2 | 5 | 80 |
| geometry_025 | 17 | 21 | 3 | 5 | 80 |
| appearance_current_025 | 17 | 21 | 3 | 6 | 80 |
| appearance_history_025 | 17 | 21 | 3 | 6 | 80 |
| geometry_050 | 17 | 19 | 3 | 3 | 80 |
| appearance_history_050 | 17 | 20 | 3 | 4 | 80 |
| appearance_history_025_torso_gate | 14 | 18 | 2 | 4 | 68 |

## Controls and limits

Six new conditions use the same frozen MaskPose, unchanged current detector boxes, RGB, native frame, input resolution and official horizontal flip test.
input_rtmw is the preserved historical baseline, not a same-architecture control. Mask effect must be compared against no_mask and the geometric cost control at the same alpha.
Automatic DINO/geometry costs suppress only rival-preferred cells by relative margin >=0.10. Unreachable and ambiguous cells are unchanged. No ground-truth masks or coordinates enter predictions.
This mask is NOT foreground segmentation. It can suppress the wrong athlete/body part, including mat or clothing. Stronger alpha 0.50 is an explicit exploratory override; official MaskPose config uses 0.25.
New poses change coordinates. They still use input box slots, not a verified tracker. Torso gating checks agreement with automatic anchors, not physical identity.
Four no-pair frames retain the old unassigned singleton candidates exactly. A second athlete is not invented.
All denominators and the old evaluation-only human torso mapping are fixed. No model-dependent reference exclusions or new labels.
Original pose examples: 96; repeat verification: 2; each uses two backbone evaluations due to flip test.
Frozen weights, zero training steps, no whole-output precision or injury/torque/clinical prevention estimate. No method is promoted by this exploratory comparison.
[MaskPose/BMP paper](https://openaccess.thecvf.com/content/ICCV2025/html/Purkrabek_Detection_Pose_Estimation_and_Segmentation_for_Multiple_Bodies_Closing_the_ICCV_2025_paper.html), [official code](https://github.com/MiraPurkrabek/BBoxMaskPose), [DINOv2](https://arxiv.org/abs/2304.07193).
The full iterative BMP/BMPv2 or SAM-pose2seg system is not executed. This is a bounded DINO-cost-mask -> MaskPose component experiment.
