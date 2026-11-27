from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU')
    source=stage/'output/heel_new_review_visual_v38';out=root/'data/derived/two_athlete/heel_new_review_v38/visual_verified'
    receipt=read(source/'receipt.json')
    if receipt['save_requests'] or receipt['confirmed_segments'] or receipt['errors'] or receipt['playable_clips']!=4:
        raise ValueError('Read-only visual check failed')
    old=root/'data/derived/two_athlete/heel_new_review_v38/deployment_receipt.json';before=sha(old)
    for name in ('desktop.png','mobile.png','receipt.json'):copy_checked(source/name,out/name)
    copy_checked(stage/'heel_new_review_visual_v38.cjs',root/'tools/two_athlete/heel_new_review_visual_v38.cjs')
    copy_checked(Path(__file__),root/'tools/two_athlete'/Path(__file__).name)
    copy_checked(stage/'heel_new_review_selection_note_v38.md',root/'docs/heel_new_review_selection_note_v38.md')
    if sha(old)!=before:raise ValueError('Original installation receipt changed')
    write(out/'deployment_receipt.json',dict(installed=True,source_receipt_sha256=sha(source/'receipt.json'),
        old_installation_receipt_sha256=before,save_requests=0,original_answers_modified=False,
        introduction_note_added_without_relabelling=True))
    print(dict(installed=True,old_receipt_preserved=True,save_requests=0))


if __name__=='__main__':install()
