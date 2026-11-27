"""Short, separately versioned recheck; previous answers are proposals, not new truth."""
import argparse
import copy
from pathlib import Path
from heel_semantic_v34 import blank,validate,packet_id
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from lower_owner_launch_v15 import launch

IDS=('new02b','new03a','new03b')


def subset(packet,review,revision):
    if not review['submitted']:raise ValueError('Prior submitted review required')
    if any(i not in review['clips'] for i in IDS):raise ValueError('Exact recheck clips required')
    result=copy.deepcopy(packet);result.pop('packet_id',None)
    result['clips']=[copy.deepcopy(c) for c in packet['clips'] if c['id'] in IDS]
    if len(result['clips'])!=3:raise ValueError('Exactly three source clips required')
    for ordinal,c in enumerate(result['clips']):
        c['display_name']=f'재확인 {ordinal+1} · '+c['id']
        c['draft_segments']=[dict(id=s['id'],start_s=s['start_s'],end_s=s['end_s'],suggested_label=s['label'],
            suggested_evidence=list(s['evidence']),verified=False,
            provenance='previous_submitted_v50_'+revision+'; proposal only, new confirmation required') for s in review['clips'][c['id']]['segments']]
    result['frames']=[f for f in result['frames'] if f['key'] in IDS]
    result['media']={i:result['media'][i] for i in IDS}
    result.update(purpose='separate_semantic_recheck_not_independent_test',sources_verified=False,
        independent_test=False,optimizer_approved=False,model_assisted=True,
        proposal_model=dict(role='previous submitted human/model-assisted labels; NOT a new model decision',
            previous_revision=revision,new_optimizer_steps=0,calibrated=False,clinical_warning=False))
    result['packet_id']=packet_id(result)
    validate(blank(result,'1'),result,'1',False)
    return result


def prepare(root,out):
    base=root/'data/derived/two_athlete';prepared=base/'heel_source_review_v50/review/packet'
    frozen=base/'heel_source_result_v51';revision=read(frozen/'deployment_receipt.json')['revision']
    human=root/'data/annotations/heel_source_review_v50/reviewer_1/revisions'/(revision+'.json')
    if sha(human)!=revision:raise ValueError('Prior revision changed')
    review=read(human)['review'];packet=read(prepared/'packet.json')
    status=validate(review,packet,'1',False)
    if not status['submitted']:raise ValueError('Complete prior reference required')
    new=subset(packet,review,revision);target=out/'packet';target.mkdir(parents=True,exist_ok=True)
    protected={str(human):sha(human),str(prepared/'packet.json'):sha(prepared/'packet.json')}
    for c in new['clips']:
        m=new['media'][c['id']];source=prepared/m['video']
        if sha(source)!=m['sha256']:raise ValueError('Original clip changed')
        copy_checked(source,target/m['video']);protected[str(source)]=sha(source)
    for f in new['frames']:
        source=prepared/'frames'/(f['key']+'.png')
        if sha(source)!=f['image_sha256']:raise ValueError('Original poster changed')
        copy_checked(source,target/'frames'/source.name);protected[str(source)]=sha(source)
    write(target/'packet.json',new)
    write(out/'receipt.json',dict(packet_id=new['packet_id'],packet_sha256=sha(target/'packet.json'),previous_revision=revision,
        clips=3,segments=sum(len(c['draft_segments']) for c in new['clips']),seconds=sum(c['duration_s'] for c in new['clips']),
        protected=protected,new_confirmed_segments=0,new_answers_used_for_v55_training=False,
        old_annotation_writes=0,independent_test=False,reviewer_name_exported=False))
    print(dict(prepared=True,clips=3,segments=9,seconds=sum(c['duration_s'] for c in new['clips']),old_annotation_writes=0),flush=True)


def start(qa=False,qa_output=None):
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU')
    server=(stage if qa else root/'tools/two_athlete')/'heel_semantic_recheck_app_v55/server.py'
    packet=(stage/'output/heel_semantic_recheck_v55' if qa else root/'data/derived/two_athlete/heel_semantic_recheck_v55')/'packet'
    store=(qa_output or stage/'output/heel_semantic_recheck_v55/qa_store_native') if qa else root/'data/annotations/heel_semantic_recheck_v55'
    return launch(server,root/'.venv-maskpose/Scripts/python.exe',packet,store,8955 if qa else 8855,qa)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,default=Path('output/heel_semantic_recheck_v55'));p.add_argument('--action',choices=('prepare','start'),required=True)
    p.add_argument('--qa',action='store_true');p.add_argument('--qa-output',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare(a.root,a.output)
    else:
        state=start(a.qa,a.qa_output);print(dict(port=state['port'],qa=a.qa,url=state['urls']['1']),flush=True)
