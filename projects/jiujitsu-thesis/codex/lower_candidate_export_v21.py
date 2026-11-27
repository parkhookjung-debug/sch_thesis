"""Export only explicitly submitted model-assisted human development labels."""
import argparse
from pathlib import Path

from heel_setup_geometry_probe_v1 import read, sha, write
from lower_candidate_review_app_v21.server import Store
from lower_candidate_review_v21 import export_labels


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True)
    p.add_argument('--answers',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reviewer',choices=('1','2'),default='1');a=p.parse_args()
    if read(a.answers/'access.json')['qa']:
        raise ValueError('QA answers cannot be human training labels')
    s=Store(a.packet,a.answers,qa=False);r=s.load(a.reviewer)
    result=export_labels(s.packet,r['review'])
    result.update(revision=r['revision'],revision_sha256=sha(s.directory(a.reviewer)/'revisions'/(r['revision']+'.json')))
    write(a.output,result)
    print(dict(exported=len(result['rows']),optimizer_approved=False,independent_evaluation=False))
