# Condition reliability supervision: predeclared experiment

2026-10-04, registered before preparation and optimization.

## Question And Boundaries

Can selective release of uncertain teacher evidence and soft weighting of weak
regions improve the same baseline? We do not invent negative labels, change
coordinates, fix athlete IDs by fiat, or treat unknown/occluded joints as absent.
All labels remain AI-weak approximate visible regions, not independent truth.
The existing 18 training images are isolated frames: no valid temporal training
sequence is claimed. This phase uses condition perturbation, not temporal flow.

The frozen upper-robust model is evaluated with the existing clean/noisy/stress
upper-only conditions. Noisy/stress use pre-existing bounded jitter/dropout;
RGB, crop, target and athlete condition-row order remain unchanged. Synthetic
stability cannot certify a correctly connected upper body. Stable wrong evidence
may retain high reliability; unstable correct evidence may receive lower weight.

## Four Fixed Arms

1. Control: previous independent decoder, unchanged loss.
2. Uniform release: multiply the teacher anchor by the per-input mean reliability.
3. Selective release: spatial reliability weights the teacher anchor. Its effective
   weight mass matches uniform release; no renormalization to full anchor strength.
4. Selective label: selective release plus soft weights for existing positive
   regions and ownership hinge; normalize by retained positive weight mass.

All arms start from the same initial decoder, not the previous trained decoder.
Same nominal 28,034 parameters, 80-step old/new 60/20 order, seed10031, AdamW1e-4,
gradient clip1, final checkpoint fixed80. Encoder/BN/base remain frozen. Main
optimization budget320; no development-based checkpoint selection or deployment.

Anchor reliability is exp(-population variance / 0.05^2) across the three frozen
map views. Weak-point reliability uses the local (radius6 heatmap pixels) peak
position mean squared spread across those views: 0.25 + 0.75 exp(-spread / 3^2).
The 0.25 floor avoids removing hard weak positive regions. Overlapping same-kind
regions take the lower reliability. Original targets, masks and points stay intact.
These constants are exploratory fixed settings, not calibrated probabilities.

## Outcomes

Report raw common partial-region MSE and ownership hinge on all 18 training frames,
not just trusted subsets, along with retained anchor mass and point weight range.
Compare all six previously used gym and two demonstration development frames in
panels, with no output filtering: fewer visible markers are not an accuracy score.
Control must reproduce previous independent80 weights/history exactly. Check
resume20-to40 weights/AdamW/history, confidence reconstruction and report replay.
No independent accuracy, clinical injury warning, joint angle or real-time FPS.

## Primary Sources

[SSPCM, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Huang_Semi-Supervised_2D_Human_Pose_Estimation_Driven_by_Position_Inconsistency_Pseudo_CVPR_2023_paper.html)
motivates identifying unstable pseudo labels. [Soft Teacher, ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Xu_End-to-End_Semi-Supervised_Object_Detection_With_Soft_Teacher_ICCV_2021_paper.html)
motivates reliability-weighted supervision. This experiment has one frozen teacher
with condition variants; it does not reproduce either full method, independent
teachers, EMA, pseudo-label correction, or reported benchmark performance.

## Attribution

Existing noncommercial ViCoS CC BY-NC-SA 4.0 training scope is retained. Development
demonstration adaptations retain Ahbeall's attribution and CC BY-SA 4.0:
[Brazilian Jiu-Jitsu Demonstration](https://commons.wikimedia.org/wiki/File:Brazilian_Jiu-Jitsu_Demonstration.ogv).
Existing YouTube development frames remain excluded from optimization.

## Results

All four arms completed 80 updates. All values are raw fit to the same AI-weak
labels across all training inputs, not a trusted-subset score or recognition rate.
Old = 14 frames; new = four previously added training frames, not the held-out
demonstration. Original/flip inputs and point exposures are correlated.

| Arm | Old raw partial MSE | New raw partial MSE | Change vs control old / new |
| --- | ---: | ---: | ---: |
| Control | 0.0562514890 | 0.0587311760 | Reference |
| Uniform release | 0.0562514991 | 0.0587309492 | +0.000018% / -0.000386% |
| Selective release | 0.0562503333 | 0.0587316207 | -0.002055% / +0.000757% |
| Selective label | 0.0562410909 | 0.0588149503 | -0.018485% / +0.142640% |

Selective-label ownership hinge also worsens in both groups: old control0.01336531
to0.01339949; new control0.02479195 to0.02500016. No consistent advantage is found.
The old/new retained anchor mass is 0.991658 / 0.995928. The existing 75 AI weak
markers, counted with flips as 150 exposures, have reliability min0.429105,
max1, mean0.934433. Stable maps are not calibrated high-confidence correct maps.
The perturbations release little total teacher weight under these fixed settings.
Stronger settings have not been tested and should not be tuned to these reused
development images to claim independent improvement.

All eight six-panel comparisons were visually inspected. Face-as-knee and
wrist-as-ankle errors remain in old002/011/020. Old023/032 retain overlap and owner
ambiguity. Old041 retains face/hand errors and a distant background candidate.
Demo300 still contains waist/torso evidence; the selective-label point relocation
does not establish correct ownership. Demo1379 remains nearly unchanged.
These are developer observations, not expert anatomical ground truth.

## Verification

C and D each pass 325 selected regression tests without skips, including 24 new
trust tests. Each audit independently reconstructs all 36 three-view trust inputs
with 108 actual RGB forwards and matches all fields exactly. Each also replays
20-to40 weights/AdamW/history for four arms (80 disposable updates), and matches
80 assembled RGB forwards to the cached-feature outputs exactly. The entire
report, maps, candidate JSON and JPGs reproduce exactly.

Control80 matches previous independent80 weights, AdamW, legacy history fields
and output maps exactly. Encoder/BN, original target coordinates/masks/labels,
official model and protected expert annotation heads are unchanged. Summary
SHA256: 0b03f3be395d8982fd561e526203a60911c5ccf76244231cf947d02683e0bf19.

Completed counts: 72 preparation + 188 C audit + 188 D audit = 448 full RGB
forwards; 320 main + 80 C + 80 D = 480 decoder optimizer updates; cached report
calls260 per main/C/D pass = 780. No optimizer touches development images.
One verification-wrapper syntax typo was fixed before installation and any test
execution; that failed invocation had zero neural forwards/updates. The older
upper-prompt D replay remains unverified and was not retried in this phase.

## Research Decision

No operating-model promotion. This technique did not correct upstream athlete
connections, add anatomical left/right structure, or establish injury-risk
warning ability. It selectively changes training pressure only. The experiment
shows that condition stability alone is insufficient for the current observed
failures, not that all uncertainty methods fail.

Do not repeat small variations of the same teacher and 18 AI-labelled images as
evidence of progress. A next approved phase should seek genuinely different
evidence: another pose/part model and validated continuous-frame associations,
plus a small source/athlete-separated blinded expert sample. Different automatic
models are not independent truth, and the heavily reused eight development
frames cannot become a blind test retrospectively. Dense manual answer sheets
are not necessary, but some independent validation is necessary for a paper's
recognition-performance conclusion.

## Reproduction

```powershell
& 'D:\Assign\JIUJITSU\.venv-tracking\Scripts\python.exe' -B supervision_trust_experiment_v1.py --stage report --trust-stage all --trust-output 'D:\Assign\JIUJITSU\data\derived\two_athlete\supervision_trust_v1'
```

Complete trust evidence and checkpoints are hash-verified and skip further
optimization. Use `supervision_trust_audit_v1.py` with `--trust-audit-stage evidence`,
`models`, then `finalize` for bounded verification stages. The decoder checkpoints
are not standalone models: retain the official BUCTD, earlier MSE/upper-robust
checkpoints and paired feature-cache provenance. No new package or download.
