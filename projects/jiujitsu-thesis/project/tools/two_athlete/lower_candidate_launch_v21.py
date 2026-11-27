"""Start a hidden authenticated local review server; never touch existing v15 answers."""
import argparse
from pathlib import Path
import shutil

from lower_owner_launch_v15 import launch


def main():
    p=argparse.ArgumentParser();p.add_argument('--qa',action='store_true');p.add_argument('--local',action='store_true')
    p.add_argument('--qa-output',type=Path)
    a=p.parse_args();root=Path('D:/Assign/JIUJITSU');stage=Path(__file__).resolve().parent
    local=a.qa or a.local
    tools=stage if local else root/'tools/two_athlete'
    packet=stage/'output/lower_candidate_v21/packet' if local else root/'data/derived/two_athlete/lower_candidate_v21/packet'
    output=(a.qa_output or stage/'output/lower_candidate_qa_v21') if a.qa else root/'data/annotations/lower_candidate_v21'
    icon=tools/'lower_candidate_review_app_v21/lucide.js'
    if not icon.exists():shutil.copy2(tools/'lower_owner_review_app_v15/lucide.js',icon)
    state=launch(tools/'lower_candidate_review_app_v21/server.py',root/'.venv-maskpose/Scripts/python.exe',
                 packet,output,port=8921 if a.qa else 8821,qa=a.qa)
    print(state['urls']['1'])


if __name__=='__main__':main()
