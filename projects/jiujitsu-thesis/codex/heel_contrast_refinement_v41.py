"""Bound long AI draft intervals before human review, without creating labels."""
import argparse
import math
from pathlib import Path

from heel_semantic_v34 import blank,validate,packet_id
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked


def split_drafts(rows,maximum=4.):
    if maximum<=0:raise ValueError('Positive review interval length required')
    result=[]
    for row in rows:
        start=row['start_s']
        count=math.ceil((row['end_s']-start)/maximum)
        original_start=start
        for ordinal in range(count):
            end=row['end_s'] if ordinal==count-1 else original_start+(ordinal+1)*(row['end_s']-original_start)/count
            result.append(dict(row,id='review_'+str(len(result)),start_s=start,end_s=end,verified=False,
                provenance=row['provenance']+'; fixed maximum 4s review blocks, not motion boundaries'))
            start=end
    return result


def run(out):
    old=out/'packet';target=out/'balanced_review_packet';target.mkdir(parents=True,exist_ok=True)
    packet=read(old/'packet.json'); previous=packet.pop('packet_id')
    for c in packet['clips']:c['draft_segments']=split_drafts(c['draft_segments'])
    packet['review_block_policy']=dict(maximum_s=4.,original_packet_id=previous,
        boundaries_are_not_ground_truth=True,human_truth_created=False)
    packet['packet_id']=packet_id(packet);status=validate(blank(packet,'1'),packet,'1',False)
    for p in old.rglob('*'):
        if p.is_file() and p.name!='packet.json':copy_checked(p,target/p.relative_to(old))
    write(target/'packet.json',packet)
    write(out/'balanced_review_block_receipt.json',dict(packet_id=packet['packet_id'],packet_sha256=sha(target/'packet.json'),
        original_packet_sha256=sha(old/'packet.json'),code_sha256=sha(Path(__file__)),
        segments=status['pending_segments'],maximum_review_block_s=4.,avoid_tiny_tail_blocks=True,human_truth_created=False,
        annotation_writes=0,optimizer_steps=0))
    print(dict(review_segments=status['pending_segments'],human_confirmed=0,optimizer_steps=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
