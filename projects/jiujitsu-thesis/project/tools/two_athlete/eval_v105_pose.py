"""v105 (.venv-maskpose): re-run the frozen v103 Track->MaskPose inference on the plan-B mask sets (rules docs/followup6_protocol_v105.md).
Same code as eval_v103_maskpose (E1/E2 fallback logic unchanged; scoring uses E1), masks from followup6_v105/masks/<variant>.
Output: followup6_v105/pose/<variant>/<subset>/<group>.json"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v103_maskpose as P

F6 = P.D/'followup6_v105'
_orig = P.athlete_mask
P.athlete_mask = lambda lab, src, a: _orig(lab, 'D', a)      # plan-B mask sets use the DAM4SAM bit encoding (bit0 A, bit1 B)
for variant in ('AB-t', 'AB-all'):
    P.MASKS = {variant: {s: F6/'masks'/variant/s for s in P.PROMPTS}}
    P.OUT = F6/'pose'
    sys.argv = ['x', variant, 'holdout,dev,harmony']
    P.main()
