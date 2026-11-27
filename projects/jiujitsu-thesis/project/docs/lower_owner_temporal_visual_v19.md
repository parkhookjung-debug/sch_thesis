# v19 Visual QA

Four comparison figures show the human reference, oldest past model seeds,
current baseline, surviving CoTracker pixel queries, LK+RGB fallback, and
CoTracker+RGB selective ownership. No labels or metric decisions are made
from this developer inspection.

Pink/green in the old-frame panel are input crop slots, not human A/B IDs.
Yellow/cyan on current model panels are A/B hypotheses under the same v16
input-slot mapping. Gray is unknown. Pixel-query panels do not assert that
their tracked points are anatomical joints. Repeated past queries can track
the same visible feature, so their counts are not independent joints.

Case03_sample1: several tracked lower queries survive, but upper-body
association is unavailable; current ownership is not inferred from them.
Case04_sample1: tracked queries can land near the same leg with competing
model seed owners. Tracking that region does not resolve the human-owned
knee/ankle classification. Selective output still misses both GT points.
Case03_sample2 and case04_sample2 are also retained, without selecting only
successful examples. Existing baseline coordinates are preserved throughout.

No new expert reference, anatomical left/right, limb pairing, persistent
athlete ID, clinical injury warning, or confirmed safety claim is added.
