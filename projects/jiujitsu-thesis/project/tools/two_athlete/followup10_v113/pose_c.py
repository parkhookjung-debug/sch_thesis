"""v113 pose (.venv-maskpose): the frozen v111 pose.py (P1 = mask-conditioned PMPose-S) on the T1c tracks."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent))
import pose as PV

PV.F9 = PV.D/'followup10_v113'
sys.argv = ['pose.py', 'P1', 'T1c', 'dev,holdout']
PV.main()
