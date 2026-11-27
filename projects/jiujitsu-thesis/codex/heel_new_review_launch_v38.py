import argparse
from pathlib import Path
from lower_owner_launch_v15 import launch


def start(qa=False,qa_output=None):
    root=Path('D:/Assign/JIUJITSU');stage=Path(__file__).resolve().parent
    tools=stage if qa else root/'tools/two_athlete'
    packet=stage/'output/heel_new_review_v38/packet' if qa else root/'data/derived/two_athlete/heel_new_review_v38/packet'
    output=(qa_output or stage/'output/heel_new_review_qa_v38') if qa else root/'data/annotations/heel_new_review_v38'
    return launch(tools/'heel_new_review_app_v38/server.py',root/'.venv-maskpose/Scripts/python.exe',
        packet,output,port=8938 if qa else 8838,qa=qa)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--qa',action='store_true');p.add_argument('--qa-output',type=Path);a=p.parse_args()
    print(start(a.qa,a.qa_output)['urls']['1'])
