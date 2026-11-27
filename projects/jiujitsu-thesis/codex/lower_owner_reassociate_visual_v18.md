# v18 Visual QA

Initial report figures had crowded labels near coincident model joints.
They remain frozen in `report/`. The separate `report_readable/` revision
places lower-joint labels in nonoverlapping candidate positions with leader
lines. Lines connect a point to its label, never to another anatomical joint.
No coordinates, ownership proposals, match results, or human labels changed.

Developer image inspection is not another expert review or a new reference.
Case03_sample2: baseline retains one owner+position hit; the selective
policies withhold that hit. Same-owner hip proposals collide across outputs.
Case04_sample2: the whole-body policy preserves the existing pose slots,
while the hip policy withholds three colliding chains. Neither improves GT.

Four full-resolution figures are generated. Yellow/cyan lower points are
ownership hypotheses A/B; gray means unassigned. The upper-anchor panel
uses explicitly named RTMO input slots s0/s1, not new human identity labels.
Metrics come from the fixed programmatic evaluation, not visual guessing.
