"""Separate model-first review server, preserving the original candidate workflow."""
import argparse
from pathlib import Path
from lower_owner_launch_v15 import launch


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--qa',action='store_true');p.add_argument('--qa-output',type=Path);a=p.parse_args()
    root=Path('D:/Assign/JIUJITSU');stage=Path(__file__).resolve().parent
    tools=stage if a.qa else root/'tools/two_athlete'
    packet=stage/'output/lower_candidate_correction_v22/packet' if a.qa else root/'data/derived/two_athlete/lower_candidate_correction_v22/packet'
    output=(a.qa_output or stage/'output/lower_candidate_correction_qa_v22') if a.qa else root/'data/annotations/lower_candidate_correction_v22'
    state=launch(tools/'lower_candidate_review_app_v22/server.py',root/'.venv-maskpose/Scripts/python.exe',
        packet,output,port=8922 if a.qa else 8822,qa=a.qa)
    print(state['urls']['1'])
