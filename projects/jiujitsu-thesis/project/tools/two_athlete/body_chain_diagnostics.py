"""Weak-only failure decomposition of fixed body-chain outputs."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from body_chain import marginalize
from joint_shank_decoder import SLOTS
from shank_quality import probability
from shank_quality_experiment import checked,protected
from recovery_probe import atomic_json,digest,read


def near(candidate,reference):
    return bool((np.linalg.norm(np.asarray([candidate['proposed_hip'],*candidate['xy']])-reference,axis=1)<=4).all())


def category(pool,retained,decision,reference):
    if not any(near(c,reference) for c in pool):return 'no_raw_triplet_near_weak_target'
    if not any(near(c,reference) for c in retained):return 'weak_match_lost_by_local_hip_ranking'
    if decision['xy'] is None:return 'global_'+decision['reason']
    if decision.get('proposed_hip') is None:return 'emitted_shank_hip_ambiguous'
    return 'emitted_near_weak_triplet' if near(decision['candidate'],reference) else 'selected_other_triplet'


def run(args):
    for folder in (args.packet,args.fitted,args.comparison):checked(folder)
    models=read(args.fitted/'models.json');b=args.root/'data/derived/two_athlete'
    counts=defaultdict(Counter);changes=Counter();videos=[]
    for i in range(85):
        p=read(args.packet/f'case_{i:03d}.json');r=read(args.comparison/f'case_{i:03d}.json')
        if i<64:
            with np.load(b/'joint_shank_weak_heatmaps_v1'/f'raw_{i:03d}.npz',allow_pickle=False) as raw:
                weights=raw['weights'];idx=raw['targets'].reshape(2,23,-1).argmax(-1);xy=np.stack((idx%48,idx//48),-1)
            s=p['source'];group=('holdout_same_athletes' if s['split']!='weak_train' else 'hard_train' if s['hard'] else 'easy_train')+'_'+('synthetic' if s['synthetic_occlusion'] else 'clean')
            rows=np.asarray(p['rows'],float).reshape(-1,51)
            for a in ('hip_nodes','chain_edges','chain_graph'):
                model=models['chain_edges' if a=='chain_graph' else a]
                retained=marginalize(p['pools'],probability(model,rows),model['threshold'])
                for slot,(person,side,k,ankle) in enumerate(SLOTS):
                    hip=11 if side=='left' else 12
                    if not weights[person,[hip,k,ankle]].all():continue
                    reason=category(p['pools'][slot],retained[slot],r['decoded'][a]['decisions'][slot],xy[person,[hip,k,ankle]])
                    counts[group+'/'+a][reason]+=1
            edge=r['decoded']['chain_edges'];graph=r['decoded']['chain_graph']
            changes[group]+=sum(x['xy']!=y['xy'] for x,y in zip(edge['decisions'],graph['decisions']))
        else:
            source=p['source'];result=r['decoded']
            videos.append(dict(index=i-64,video_id=source['video_id'],frame=source['frame'],eligible=p['eligible'],
                outputs={} if result is None else {a:dict(shanks=v['accepted'],
                    persons=sorted({d['person'] for d in v['decisions'] if d['xy'] is not None}),
                    proposed_hips=sum(d.get('proposed_hip') is not None for d in v['decisions'])) for a,v in result.items()}))
    report=dict(weak_failure_categories={k:dict(v) for k,v in counts.items()},
        graph_vs_edges_changed_weak_slots=dict(changes),video_outputs=videos,
        independent_accuracy=None,weak_only=True,new_training=0,new_pose_forwards=0,
        protected_files_sha256=protected(args.root),
        input_sha256={str(p/'progress.json'):digest(p/'progress.json') for p in (args.packet,args.fitted,args.comparison)},code_sha256=digest(Path(__file__)))
    args.output.mkdir(parents=True,exist_ok=True);dest=args.output/'diagnostics.json'
    if dest.exists():
        if read(dest)!=report:raise ValueError('Use fresh diagnostics folder')
        print('Body diagnostics verified; unchanged outputs');return
    atomic_json(dest,report);print('Body diagnostics completed; no real-video correctness labels supplied')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ('packet','fitted','comparison','output'):parser.add_argument('--'+n,type=Path,required=True)
    parser.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));run(parser.parse_args())
