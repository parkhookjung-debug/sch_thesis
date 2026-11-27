"""Wait until the next 02:00 local time, then launch run_v114.py (user asked to resume the v114 pipeline from 02:00)."""
import datetime as dt
from pathlib import Path
import subprocess
import time

R = Path('D:/Assign/JIUJITSU'); LOG = R/'data/derived/two_athlete/followup11_v114/pipeline.log'
now = dt.datetime.now(); at = now.replace(hour=2, minute=0, second=0, microsecond=0)
if at <= now: at += dt.timedelta(days=1)
with LOG.open('a', encoding='utf-8') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + f'PAUSED by user request; resume scheduled {at:%Y-%m-%d %H:%M}\n')
time.sleep((at - now).total_seconds())
subprocess.run([str(R/'.venv/Scripts/python.exe'), str(R/'tools/two_athlete/followup11_v114/run_v114.py')], cwd=str(R))
