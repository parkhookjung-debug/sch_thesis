# First output-fusion scoring attempt

The first outer scoring call stopped with `NameError: name 'score' is not defined`.
The scoring function import was missing. No comparison scores were exported.
Completed inner training artifacts, first selection and training-only outer scales
are retained here with the originally sealed code in `attempt_code.py`.

A separate compatible output adds the missing import without changing the fitting,
feature, split, fusion, or selection method. Recovery checks matching plans and
hashes before copying completed inner heads into the new namespace with explicit
reuse provenance. The original failed directory is not overwritten.
