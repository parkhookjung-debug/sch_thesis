"""v116 pose (.venv-maskpose): frozen v111 pose.py (P1) on the T1n1/T1n3/T1n5 tracks."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent))
import pose as PV

PV.F9 = PV.D/'followup13_v116'
sys.argv = ['pose.py', 'P1', 'T1n1,T1n3,T1n5', 'dev,holdout']
PV.main()
