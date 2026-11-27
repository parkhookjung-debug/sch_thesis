@echo off
chcp 65001 > nul
cd /d D:\Assign\JIUJITSU
.venv\Scripts\python.exe -B tools\two_athlete\launch_eval_all_v81.py
pause
