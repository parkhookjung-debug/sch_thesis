"""Seal the local written protocol before fitting any v6 head."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write


def seal(phase,document):
    target=phase/'protocol.md'
    raw=document.read_bytes()
    if target.exists() and target.read_bytes()!=raw:raise ValueError('Protocol changed')
    receipt=phase/'protocol_seal.json'
    if receipt.exists():
        record=read(receipt)
        if record['document_sha256']!=sha(document) or record['input_plan_sha256']!=sha(phase/'inputs/plan.json'):
            raise ValueError('Protocol seal differs')
        return
    if any((phase/'training').rglob('*.pt')):raise ValueError('Protocol must precede fitted heads')
    plan=read(phase/'inputs/plan.json')
    for name,digest in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(name))!=digest:raise ValueError('Frozen code changed')
    target.write_bytes(raw)
    write(receipt,dict(document_sha256=sha(document),input_plan_sha256=sha(phase/'inputs/plan.json'),
          v6_heads_existed_at_seal=False,public_preregistration=False,code_sha256=sha(Path(__file__))))
    print('Local written protocol sealed before any v6 heads; not public preregistration')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True)
    parser.add_argument('--document',type=Path,required=True);args=parser.parse_args();seal(args.phase,args.document)
