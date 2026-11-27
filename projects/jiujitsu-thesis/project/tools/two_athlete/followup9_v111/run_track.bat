@echo off
rem v111 tracking runner (resumable: finished groups are skipped). Runs detached so it survives the Claude session.
cd /d D:\Assign\JIUJITSU
set L=data\derived\two_athlete\followup9_v111\track.log
for %%T in (T2 T1 T3) do (
  for %%S in (holdout dev) do (
    .venv-dam4sam\Scripts\python.exe tools\two_athlete\followup9_v111\track.py %%T %%S >> %L% 2>&1
  )
)
echo ALL_TRACK_DONE >> %L%
