"""Reuse bounded CC intake for two visually unlabelled contrast candidates."""
import argparse
from pathlib import Path

import heel_youtube_intake_v37 as intake
from heel_setup_geometry_probe_v1 import sha, write

SELECTED = {'PSLIvCJe3HM':('heel_hard_negative_v41/search','BattleBeetle'),
            'buX0Q8_zPOQ':('heel_hard_negative_v41/search','BattleBeetle')}


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    intake.SELECTED=SELECTED
    intake.acquire(a.root,Path(__file__).resolve().parent,a.output)
    write(a.output/'selection_receipt.json',dict(selected=SELECTED,
        helper_sha256=sha(Path(intake.__file__)),code_sha256=sha(Path(__file__)),
        title_is_label=False,new_human_labels=0,optimizer_steps=0,
        selection_role='two CC-signaled contrast scene candidates; semantic and session review pending'))
