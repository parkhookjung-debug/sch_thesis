"""Start a separate loopback review store; never reuse old human stores."""
import argparse
from pathlib import Path
from lower_owner_launch_v15 import launch
from heel_setup_geometry_probe_v1 import read, write


def start(qa=False,qa_output=None):
    root=Path('D:/Assign/JIUJITSU');stage=Path(__file__).resolve().parent
    tools=stage if qa else root/'tools/two_athlete'
    packet=stage/'output/heel_source_review_v50/review/packet' if qa else root/'data/derived/two_athlete/heel_source_review_v50/review/packet'
    store=(qa_output or stage/'output/heel_source_review_v50/qa_store') if qa else root/'data/annotations/heel_source_review_v50'
    server=tools/'heel_contrast_review_app_v41/server.py'
    return launch(server,root/'.venv-maskpose/Scripts/python.exe',packet,store,8950 if qa else 8850,qa)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--qa',action='store_true');p.add_argument('--qa-output',type=Path);a=p.parse_args()
    state=start(a.qa,a.qa_output);print(dict(port=state['port'],qa=a.qa,url=state['urls']['1']),flush=True)
