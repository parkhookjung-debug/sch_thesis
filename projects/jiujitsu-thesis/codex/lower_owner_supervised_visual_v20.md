# v20 Visual QA

Four same-frame comparisons show reviewer 1, original RGB, the input-slot
baseline, the zero-update local head, and both source-held-out trained heads.
All lower coordinates and kinds are identical; only owner hypotheses change.
No human annotations were corrected to agree with a model.

Case04_sample1: baseline hits 0/2; the zero-update local control hits 2/2;
both trained heads hit 1/2. The trained improvement over the input-slot
baseline is not proof that learning beats the same untrained decoder.
Case03_sample2: competing lower candidates remain mixed; one illustrated
frame must not replace the aggregate conditional/end-to-end comparison.
Case03_sample1 and case04_sample2 are included regardless of outcome.

Yellow/cyan mean A/B under the frozen v16 input-to-human torso association.
They are proposed ownership, not verified persistent athlete IDs or leg sides.
Leader lines in labels are label pointers, never reconstructed body chains.
The inspection is a developer visual check, not a second expert review.

New supervised development use is explicitly separate from the unchanged
evaluation-only source annotation. Media training/redistribution permissions
are not certified. No paper-level accuracy, clinical safety, or deployment
claim follows from this four-frame pilot.
