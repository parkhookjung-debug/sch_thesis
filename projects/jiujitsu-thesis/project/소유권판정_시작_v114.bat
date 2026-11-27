@echo off
chcp 65001 > nul
cd /d D:\Assign\JIUJITSU
echo 소유권 판정 도구 v114 - 브라우저가 열립니다. 작업 중에는 이 창을 닫지 마세요.
set JUDGE_V114_ITEMS=D:\Assign\JIUJITSU\data\derived\two_athlete\followup11_v114\judge_640
if not exist data\derived\two_athlete\followup11_v114\judge_640\items.json (echo 아직 판정 문항이 준비되지 않았습니다. 시작 보정 클릭을 모두 저장한 뒤 자동 처리가 끝나면 다시 실행하세요. & pause & exit /b)
.venv\Scripts\python.exe -B tools\two_athlete\judge_app_v114\server.py
pause
