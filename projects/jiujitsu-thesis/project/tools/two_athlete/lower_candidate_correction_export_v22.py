"""Separate accepted AI drafts from corrections in a model-assisted export."""
import argparse
from pathlib import Path

from heel_setup_geometry_probe_v1 import read, sha, write
from lower_candidate_review_app_v21.server import Store
from lower_candidate_review_v21 import export_labels


def export(packet,review,qa=False):
    result=export_labels(packet,review,qa)
    lookup={(f['key'],p['id']):p['auto_draft'] for f in packet['frames'] for p in f['proposals']}
    for r in result['rows']:
        draft=lookup.get((r['frame'],r['label_id']))
        r['ai_draft']=draft
        r['human_action']='manual_added' if draft is None else ('accepted_ai_draft' if
            all(r[k]==draft[k] for k in ('kind','owner','xy')) else 'corrected_ai_draft')
        r['owner_mapping_verified']=False
    result.update(workflow='model_first_correction_v22',independent_test=False)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--answers',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--reviewer',choices=('1','2'),default='1');a=p.parse_args()
    if read(a.answers/'access.json')['qa']:raise ValueError('QA cannot export human training answers')
    store=Store(a.packet,a.answers);s=store.load(a.reviewer);result=export(store.packet,s['review'])
    result['revision']=s['revision'];result['revision_sha256']=sha(store.directory(a.reviewer)/'revisions'/(s['revision']+'.json'))
    write(a.output,result);print(dict(exported=len(result['rows']),independent_test=False,optimizer_approved=False))
