"""Launch/reuse separate production or QA interval review on a free loopback port."""
import argparse
from pathlib import Path
from lower_owner_launch_v15 import launch


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--qa',action='store_true');p.add_argument('--qa-output',type=Path);a=p.parse_args()
    root=Path('D:/Assign/JIUJITSU');stage=Path(__file__).resolve().parent
    tools=stage if a.qa else root/'tools/two_athlete'
    packet=stage/'output/heel_interval_task_v26/packet' if a.qa else root/'data/derived/two_athlete/heel_interval_task_v26/packet'
    output=(a.qa_output or stage/'output/heel_interval_qa_v26') if a.qa else root/'data/annotations/heel_interval_v26'
    state=launch(tools/'heel_interval_review_app_v26/server.py',root/'.venv-maskpose/Scripts/python.exe',packet,output,port=8926 if a.qa else 8826,qa=a.qa)
    print(state['urls']['1'])
