"""Separate production/QA semantic review, preserving the existing v26 store."""
import argparse
from pathlib import Path

from lower_owner_launch_v15 import launch


def start(qa=False, qa_output=None):
    root = Path('D:/Assign/JIUJITSU'); stage = Path(__file__).resolve().parent
    tools = stage if qa else root/'tools/two_athlete'
    packet = stage/'output/heel_semantic_v34/packet' if qa else root/'data/derived/two_athlete/heel_semantic_v34/packet'
    output = (qa_output or stage/'output/heel_semantic_qa_v34') if qa else root/'data/annotations/heel_semantic_v34'
    state = launch(tools/'heel_semantic_review_app_v34/server.py', root/'.venv-maskpose/Scripts/python.exe',
                   packet, output, port=8934 if qa else 8834, qa=qa)
    return state


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--qa', action='store_true')
    p.add_argument('--qa-output', type=Path); a = p.parse_args()
    print(start(a.qa, a.qa_output)['urls']['1'])
