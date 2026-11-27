@echo off
chcp 65001 > nul
cd /d D:\Assign\JIUJITSU
echo 시작 보정 클릭 도구 v114 - 브라우저가 열립니다. 첫 마스크는 10초쯤 걸립니다. 작업 중에는 이 창을 닫지 마세요.
.venv-dam4sam\Scripts\python.exe -B tools\two_athlete\startfix_v114\server.py
pause
