"""Weak score-gate diagnosis and a small source-only review queue; no inference."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil

import numpy as np

from contact_pose_learning import verified
from early_upper_video import image_path
from recovery_probe import atomic_json,digest,read


def score_counts(heatmaps,targets,weights):
    h=np.asarray(heatmaps);t=np.asarray(targets);w=np.asarray(weights)
    if h.shape!=(2,23,64,48) or t.shape!=h.shape or w.shape!=(2,23) or not np.isfinite(h).all() or not np.isfinite(t).all() or not np.isin(w,[0,1]).all():
        raise ValueError('Invalid weak score packet')
    p=h.reshape(2,23,-1).argmax(-1);q=t.reshape(2,23,-1).argmax(-1)
    distances=np.hypot(p%48-q%48,p//48-q//48)
    scores=h.reshape(2,23,-1).max(-1)
    known=(w[:,13:17]>0);near=(distances[:,13:17]<=4)&known
    return dict(weak_points=int(known.sum()),strongest_peak_within4=int(near.sum()),
        near_peak_below_score03=int((near&(scores[:,13:17]<.3)).sum()),
        near_peak_scores=scores[:,13:17][near].tolist(),independent_accuracy=None)


def run(args):
    verified(args.weak);verified(args.compare)
    groups=defaultdict(lambda:dict(weak_points=0,strongest_peak_within4=0,near_peak_below_score03=0,near_peak_scores=[]))
    for i in range(64):
        s=read(args.weak/f'case_{i:03d}.json')
        group=('holdout_not_subject_independent' if s['split']!='weak_train' else 'hard_train' if s['hard'] else 'easy_train')+'_'+('synthetic' if s['synthetic_occlusion'] else 'clean')
        with np.load(args.weak/f'raw_{i:03d}.npz',allow_pickle=False) as a:c=score_counts(a['heatmaps'],a['targets'],a['weights'])
        for key in ('weak_points','strongest_peak_within4','near_peak_below_score03'):groups[group][key]+=c[key]
        groups[group]['near_peak_scores']+=c['near_peak_scores']
    for row in groups.values():
        scores=row.pop('near_peak_scores');row['near_peak_score_median']=float(np.median(scores)) if scores else None
        row['independent_accuracy']=None
    audit=read(args.audit/'audit.json');queue=[]
    for d in audit['video_candidate_diagnostics']:
        if d['people_with_any_candidate']!=2:continue
        source=read(args.compare/f"case_{64+d['index']:03d}.json")['source'];path=image_path(source,args.prefix)
        if digest(path)!=source['image_sha256']:raise ValueError('Review source changed')
        queue.append(dict(video_id=source['video_id'],frame=source['frame'],pts_s=source['pts_s'],
            source_only_image=str(path.resolve()),image_sha256=source['image_sha256'],
            visible_distinct_shanks=None,uncertain_or_occluded=None,notes=None,
            independent_ground_truth=False,selection='both automatic candidate pools present; development triage, not random test'))
    atomic_json(args.output/'review_queue.json',dict(tasks=queue,answers_written=0,
        instructions='Review original images only; no model-overlay answers supplied. Optional minimal ownership/visibility review, not risk labels.'))
    shutil.copyfile(Path(__file__),args.output/Path(__file__).name)
    atomic_json(args.output/'diagnostics.json',dict(groups=dict(groups),review_tasks=len(queue),new_inference=0,new_learning=0,
        clinical_confidence_calibration=False,provenance=dict(weak_sha256=digest(args.weak/'progress.json'),
            audit_sha256=digest(args.audit/'audit.json'),code_sha256=digest(Path(__file__))),
        conclusion='Fixed score gate removes many weak-correct peaks; lowering the gate is not validated anatomical recovery.'))
    print('Score diagnosis complete; source-only review tasks:',len(queue))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('weak','compare','audit','prefix','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);run(args)
