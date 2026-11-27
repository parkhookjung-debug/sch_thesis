"""v106 (.venv-dam4sam): DAM4SAM (same code/weights/settings as v102, DRM on) started from the v106 manual first-frame pick boxes.
Output followup7_v106/dam4sam/<subset>/<group>/ (per-group, resumable). Usage: eval_v106_dam4sam.py <subset>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v102_dam4sam as R

F7 = R.D/'followup7_v106'
R.PROMPTS = {s: F7/'prompts'/s for s in ('dev', 'holdout', 'harmony')}
R.OUT = F7          # run_group writes OUT/<variant>/<subset>/<g>
sys.argv = ['x', 'dam4sam', sys.argv[1]]
R.main()
