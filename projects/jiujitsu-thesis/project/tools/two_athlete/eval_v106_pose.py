"""v106 (.venv-maskpose): plan-A Track->MaskPose (frozen eval_v103_maskpose code, E1 scored) on the v106 DAM4SAM masks.
Output followup7_v106/pose/D/<subset>/<group>.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v103_maskpose as P

F7 = P.D/'followup7_v106'
P.MASKS = {'D': {s: F7/'dam4sam'/s for s in P.PROMPTS}}
P.PROMPTS = {s: F7/'prompts'/s for s in P.PROMPTS}
P.OUT = F7/'pose'
sys.argv = ['x', 'D', 'holdout,dev,harmony']
P.main()
