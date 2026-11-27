# Segmentation startup failure preserved

PMPose completed 16 original pose examples +2 exact-repeat examples.
The subsequent GPU segmentation command failed before loading a model or
supplying an image. New SAM image examples/decoder queries in that command: 0.

```text
heel_instance_masks_probe_v70 -> heel_instance_masks_v70 ->
heel_mask_candidates_v69 -> lower_owner_evaluate_v16 -> scipy.optimize
ModuleNotFoundError: No module named 'scipy'
```

The mask-prompt core unnecessarily imported the CPU-only scoring dependency.
v70-r2 moves lower-point extraction into the CPU combination function; prompt
rules, masks, thresholds and model weights do not change. Original code and
plan are retained here. Completed PMPose JSON/input arrays are reused through
hash-checked records with original-source provenance; no PMPose inference is
repeated in r2. The final experiment output is `../heel_instance_masks_v70_r2`.
