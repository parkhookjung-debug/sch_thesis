@echo off
chcp 65001 > nul
cd /d D:\Assign\JIUJITSU
.venv\Scripts\python.exe -B dist\annotator2_v89\app\server_v89.py --output data\annotations\annotator2_v89
pause
