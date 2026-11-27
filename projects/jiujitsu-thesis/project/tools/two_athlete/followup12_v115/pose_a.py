"""v115 pose (.venv-maskpose): frozen v111 pose.py (P1, mask-conditioned PMPose-S) on the renamed T1a tracks."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent))
import pose as PV

PV.F9 = PV.D/'followup12_v115'
sys.argv = ['pose.py', 'P1', 'T1a', 'dev,holdout']
PV.main()
