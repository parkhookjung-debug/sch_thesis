# v20 Technical Failures

- The tool host closed its stdout after parity/report source creation. The
  new source files existed; no parity receipt or report had been produced.
- The initial parity check conflated a strict 1e-5 numeric tolerance with a
  changed decision. The revised diagnostic records numeric/sign/rank
  differences separately. Main zero-update logits are recomputed using
  the same PyTorch 2.11 CPU runtime as the trained predictions, so the
  primary control does not depend on cross-version equivalence.
- The first report parser had an unmatched parenthesis and produced no
  figures or report. This is repaired before generating those artifacts.
- A read-only CIM process query was unavailable in the sandbox. No
  process termination was attempted. All returned feature/training/audit
  sessions completed; there is no required live training job.

The original labels, fixed training settings, learned checkpoints, and
first trained score remain unchanged. These repairs add no optimizer
updates and do not select a better-performing model or threshold.
