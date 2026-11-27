# Scoring-only revision

Training reached the predeclared 240 steps with the original frozen training code.
An early evaluation attempt was rejected by the incomplete-checkpoint guard and
did not evaluate validation images.

The first completed-checkpoint scoring attempt evaluated one validation example,
then failed in record construction: metric count `baseline_available` and an array
keyword of the same name collided. No scored result artifacts were written.

The original runner is retained unchanged, including this historical scorer.
Use heel_pose_refiner_score_v72.py for scoring. It separates the existing count
`baseline_available` from the flags `baseline_input_available`. Model weights,
training code, data splits, corruptions, distances and checkpoint selection are
unchanged. The new scorer records its own source hash.
