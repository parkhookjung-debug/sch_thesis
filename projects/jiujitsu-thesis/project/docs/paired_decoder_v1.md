# Paired decoder v1: fixed protocol

Protocol registered before feature preparation and optimization, 2026-10-04.

## Question

Does an aligned opponent-conditioned feature block improve unordered knee/ankle
evidence compared with a matched appearance-independent decoder?

## Fixed comparison

- Frozen existing BUCTD/upper-robust RGB encoder; no backbone updates.
- Two arms, 28,034 nominal trainable parameters each, identical initialization.
- Control: own features and masked duplicate own features. Paired: own features
  and aligned opponent features. Both receive the same crop-coverage indicator.
- The duplicated control has redundant information: equal parameter counts do
  not imply equal effective expressive capacity.
- Affine image-coordinate alignment, bilinear sampling, zero evidence outside
  the peer crop. Crop coverage is not a visibility or segmentation estimate.
- Same 18 licensed AI-weak frames, original/flip = 36 training inputs; same
  old/new 60/20 update schedule; 80 updates each, final checkpoint fixed at 80.
- Identical partial-region MSE, teacher anchor and weak ownership hinge.
- Fixed six previous gym development frames and two existing demonstration
  frames, each original/flip. No development input enters optimization.
- Initial arms must match exactly. Widened vs legacy convolution may differ by
  at most 1e-6 absolute FP32 map error; no post-result tolerance adjustment.
- Primary descriptive outcomes: weak partial-region loss by old/new group,
  ownership hinge, peer substitution sensitivity and all eight visual panels.
- No new source video, expert annotations, independent ground truth or clinical
  labels. These are not independent accuracy, ID continuity, joint-angle or
  injury-warning measurements. No automatic operating-model promotion.

## Literature Context

[MIPNet (ICCV 2021)](https://openaccess.thecvf.com/content/ICCV2021/papers/Khirodkar_Multi-Instance_Pose_Networks_Rethinking_Top-Down_Pose_Estimation_ICCV_2021_paper.pdf)
motivates questioning one-person-per-box assumptions in overlap.
[Associative Embedding (NeurIPS 2017)](https://proceedings.neurips.cc/paper/2017/hash/8edd72158ccd2a879f79cb2538568fdc-Abstract.html)
motivates learning detection and grouping together. This small paired residual
decoder is neither a MIPNet nor an Associative Embedding reproduction.

## Attribution

Development demonstration frames derive from Ahbeall's
[Brazilian Jiu-Jitsu Demonstration](https://commons.wikimedia.org/wiki/File:Brazilian_Jiu-Jitsu_Demonstration.ogv),
CC BY-SA 4.0; overlays/crops are adaptations, retain attribution and share-alike.
Training frames retain the existing ViCoS CC BY-NC-SA 4.0 noncommercial scope.

## Results

Both arms completed 80 updates. Values below are fit to the same AI-weak training
regions, not independent recognition accuracy. The old group has 14 frames and
the new group four; flips are not additional independent observations.

| Decoder | Old partial MSE | New partial MSE | Old ownership hinge | New ownership hinge |
| --- | ---: | ---: | ---: | ---: |
| Initial frozen robust | 0.05778572 | 0.05953258 | 0.01329552 | 0.02737422 |
| Independent 80 | 0.05625149 | 0.05873118 | 0.01336531 | 0.02479195 |
| Paired 80 | 0.05638566 | 0.05876751 | 0.01312819 | 0.02492368 |

Paired vs independent partial MSE is slightly worse in both groups (about
0.239% and 0.062%). Ownership hinge improves in the old group but worsens in the
new group. Therefore this experiment does not demonstrate paired superiority.
Both improve training-region fit relative to initialization; neither establishes
improved real-video localization or ownership.

Replacing peer features with own features changes paired maps by mean RMS
0.00286318; independent maps remain exactly unchanged. This demonstrates use of
peer appearance, not correct assignment. All 80 added-block gradient norms are
nonzero in both arms. The control block learns from duplicated own appearance.

All eight four-panel JPGs were inspected. Old002/011 retain face-as-knee and
wrist-as-ankle candidates. Old020 adds or relocates invalid upper/background
candidates. Old023/032 have small changes but no resolved ownership evidence.
Old041 still has facial/hand errors and a new distant background knee candidate.
Demo300 retains waist/torso and mixed-owner evidence; demo1379 retains upper-body
candidates. These are developer observations, not expert ground truth.

Staging audit verifies all 52 fresh RGB feature captures exactly, both 20-to-40
weight/AdamW/history continuations exactly, 48 assembled RGB forwards for all
three decoders on eight cases exactly, and report/map/JSON/JPG reproduction.
Frozen backbone/BN and protected original models/annotations are unchanged.
The project-D audit independently passed the same checks and has its own receipt.
The 301 selected regression tests passed in both locations without skips after
resolving the actual official runtime for the D test harness. Preparation plus
both audits completed 252 full RGB forwards. Main optimization was 160 updates;
disposable resume audits added 40 per location (240 total decoder updates).
Cached report inference was 228 calls per main/C-audit/D-audit pass, with 104
separate preparation initialization checks. No real-time latency was measured.

The previous upper-prompt diagnostic's D replay is still unverified: two bounded
attempts this phase, including a four-thread wrapper, entered an observed
suspended state and were stopped after checking process identity. Exact partial
forward counts are unknown and excluded from completed counts. Previous report
artifact hashes are intact; old receipts/configs have not been retroactively
rewritten to suggest success. All required execution sessions ended.

## Interpretation And Next Boundary

Adding peer features to the last layer did not fix the upstream ambiguous
conditions or missing negative supervision. The teacher anchor preserves
unlabelled evidence, including possible hallucinations. This is a plausible
bottleneck, not proven causation. Simply training longer on the same AI labels
does not demonstrate progress.

Next proposed experiment, pending user approval: investigate owner-conditioned
negative evidence and temporally supported visible joints, preserve uncertain
areas as unknown, then compare an anatomically constrained loss with the same
baseline. Do not globally suppress head/hand pixels: a different athlete's leg
may genuinely project onto them. Automatic consensus is still weak supervision,
not independent truth. Validate a small blinded, athlete/source-separated expert
sample rather than requiring a full manually drawn answer sheet. No causal
injury threshold, clinical alert, global ID-switch rate, left/right measurement,
joint angle or ROM is claimed here.

## Reproduction

From the project tools directory, use the existing tracking Python environment:

```powershell
& 'D:\Assign\JIUJITSU\.venv-tracking\Scripts\python.exe' -B paired_decoder_experiment_v1.py --stage report --pair-stage all --pair-output 'D:\Assign\JIUJITSU\data\derived\two_athlete\paired_decoder_v1'
```

Complete caches and training checkpoints are hash-verified and skipped; this
command does not perform additional optimization on a completed run. The stored
80-step decoder needs the official BUCTD model, earlier MSE module checkpoint and
upper-robust conditional checkpoint; it is not a standalone full-body model.
