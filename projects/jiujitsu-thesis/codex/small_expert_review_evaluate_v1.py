"""Export current review evaluation; blank/pending reviews always produce null metrics."""
import argparse
from pathlib import Path
from small_expert_review_app.server import Store
from small_expert_review_v1 import canonical,evaluate


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True)
    p.add_argument('--reviews',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();store=Store(a.packet,a.reviews)
    with store.mutex:
        first,second=store.load('1'),store.load('2')
        result=evaluate(store.packet,first['review'],second['review'],store.predictions)
        result.update(packet_id=store.packet['packet_id'],review_revisions={'1':first['revision'],'2':second['revision']})
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_bytes(canonical(result));print(result['status'])
