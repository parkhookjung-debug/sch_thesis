@echo off
chcp 65001 > nul
cd /d "%~dp0"
if exist "python\python.exe" (
  "python\python.exe" -B app\server_v89.py
) else (
  where py >nul 2>nul && (py -3 -B app\server_v89.py) || (python -B app\server_v89.py)
)
pause
