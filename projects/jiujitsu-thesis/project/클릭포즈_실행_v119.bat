@echo off
chcp 65001 > nul
cd /d D:\Assign\JIUJITSU
set O=data\derived\two_athlete\followup16_v119
echo Click-Pose 실험 v119b - 약 20분. 끝나면 이 창을 닫아도 됩니다. 판정 앱과 같이 켜 두어도 됩니다.
.venv-clickpose\Scripts\python.exe -u tools\two_athlete\followup16_v119\stage_a1.py > %O%\a1.log 2>&1 || goto :fail
.venv-clickpose\Scripts\python.exe -u tools\two_athlete\followup16_v119\cp_stage.py a2 > %O%\a2.log 2>&1 || goto :fail
.venv-clickpose\Scripts\python.exe -u tools\two_athlete\followup16_v119\cp_stage.py b > %O%\b_cp.log 2>&1 || goto :fail
.venv\Scripts\python.exe tools\two_athlete\followup16_v119\score_b.py cp_ > %O%\score_cp.log 2>&1 || goto :fail
echo 완료. Claude에게 "클릭포즈 끝났어"라고 알려 주세요.
pause
exit /b
:fail
echo 중간에 멈췄습니다(또는 기준 미달). Claude에게 알려 주세요.
pause
