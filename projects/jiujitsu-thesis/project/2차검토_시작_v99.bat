@echo off
chcp 65001 > nul
cd /d D:\Assign\JIUJITSU
.venv\Scripts\python.exe -B dist\annotator2_v99\app\server_v89.py --packets dist\annotator2_v99\packets --output data\annotations\annotator2_v99
pause
