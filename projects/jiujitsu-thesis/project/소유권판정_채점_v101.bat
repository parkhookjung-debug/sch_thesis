@echo off
chcp 65001 > nul
cd /d D:\Assign\JIUJITSU
echo 소유권 판정 채점 v101 (1회만 실행됩니다)
.venv\Scripts\python.exe -B tools\two_athlete\eval_v101_judge_score.py
pause
