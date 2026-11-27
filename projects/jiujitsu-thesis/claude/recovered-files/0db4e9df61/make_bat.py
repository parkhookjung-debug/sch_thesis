lines = ['@echo off', 'chcp 65001 > nul', r'cd /d D:\Assign\JIUJITSU',
         r'.venv\Scripts\python.exe -B tools\two_athlete\launch_eval_all_v81.py', 'pause']
with open(r'D:\Assign\JIUJITSU\정답표시_시작.bat', 'w', encoding='utf-8', newline='\r\n') as f:
    f.write('\n'.join(lines) + '\n')
print(open(r'D:\Assign\JIUJITSU\정답표시_시작.bat', encoding='utf-8').read())
