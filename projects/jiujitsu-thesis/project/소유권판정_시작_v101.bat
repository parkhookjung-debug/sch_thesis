@echo off
chcp 65001 > nul
cd /d D:\Assign\JIUJITSU
echo 소유권 판정 도구 v101 - 브라우저가 열립니다. 작업 중에는 이 창을 닫지 마세요.
.venv\Scripts\python.exe -B tools\two_athlete\judge_app_v101\server.py
pause
