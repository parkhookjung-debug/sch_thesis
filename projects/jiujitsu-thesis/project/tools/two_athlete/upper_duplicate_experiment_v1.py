"""A separately registered development fork, preserving the strict two-candidate baseline."""
import argparse
from pathlib import Path
import shutil
from recovery_probe import read,digest,atomic_json
from upper_duplicate_v1 import SETTINGS,suppress


def fork(root,parent,output):
    if output.exists():raise ValueError('A fresh fork output is required')
    plan=read(parent/'plan.json')
    if read(parent/'report/checkpoint.json')['status']!='complete':raise ValueError('Baseline must finish first')
    output.mkdir(parents=True)
    prereg=read(parent/'preregistration.json')
    prereg.update(upper_duplicate_settings=SETTINGS,strict_baseline_preserved=str(parent.resolve()),
        no_test_independence_claim=True,changed_detector_boxes=False,
        source_selection_and_expert_frames_unchanged=True,
        adaptation_from_development_output=True)
    atomic_json(output/'preregistration.json',prereg)
    plan=dict(plan,parent_plan_sha256=digest(parent/'plan.json'),upper_duplicate_settings=SETTINGS,
              duplicate_code={n:digest(Path(__file__).with_name(n)) for n in
                  ('upper_duplicate_v1.py','upper_duplicate_experiment_v1.py','test_upper_duplicate_v1.py')})
    atomic_json(output/'plan.json',plan);plan_sha=digest(output/'plan.json')
    approval=read(parent/'raw_screen_review.json');approval['plan_sha256']=plan_sha
    approval['raw_sequence_unchanged_from']=digest(parent/'raw_screen_review.json')
    atomic_json(output/'raw_screen_review.json',approval)
    for name in ('raw_context.mp4','raw_screen_0.jpg','raw_screen_1.jpg','raw_screen_2.jpg'):
        shutil.copyfile(parent/name,output/name)
    shutil.copytree(parent/'expert_raw',output/'expert_raw')
    for stage in ('rtmo','flow','pmpose','buctd'):
        folder=output/stage;folder.mkdir()
        source=parent/stage;cp=read(source/'checkpoint.json')
        for n,sha in cp['files'].items():
            if digest(source/n)!=sha:raise ValueError('Parent output changed')
        s=dict(plan_sha256=plan_sha,files={},completed=[],status='complete' if stage in ('rtmo','flow') else 'in_progress',
               model_calls=0,parent_checkpoint_sha256=digest(source/'checkpoint.json'),
               original_model_calls=cp['model_calls'],reused_completed_outputs=0)
        for field in ('model_sha256','decoder_sha256','frozen_fingerprint'):
            if field in cp:s[field]=cp[field]
        for t in plan['tasks']:
            key=t['key']
            if key not in cp['completed']:continue
            row=read(source/(key+'.json'))
            reuse=True
            if stage=='rtmo':
                result=suppress(row['candidates'])
                row.update(candidates=result['candidates'],upper_duplicate_diagnostics=result,
                    original_candidates=row['candidates'],original_result_sha256=digest(source/(key+'.json')),
                    postprocess_only=True,new_model_calls=0)
            elif stage in ('pmpose','buctd') and t['cohort']=='new_source_development':
                orig=read(parent/'rtmo'/(key+'.json'))['candidates']
                if suppress(orig)['candidates']!=orig:reuse=False
            if not reuse:continue
            atomic_json(folder/(key+'.json'),row);s['files'][key+'.json']=digest(folder/(key+'.json'))
            if key+'.npz' in cp['files']:
                shutil.copyfile(source/(key+'.npz'),folder/(key+'.npz'));s['files'][key+'.npz']=digest(folder/(key+'.npz'))
            s['completed'].append(key);s['reused_completed_outputs']+=1
        if stage in ('pmpose','buctd') and len(s['completed'])==len(cp['completed']):s['status']='complete'
        atomic_json(folder/'checkpoint.json',s)
    counts=[]
    for t in plan['tasks'][42:]:
        r=read(output/'rtmo'/(t['key']+'.json'))
        counts.append(dict(key=t['key'],before=len(r['original_candidates']),after=len(r['candidates']),
            removed=r['upper_duplicate_diagnostics']['removed']))
    atomic_json(output/'duplicate_summary.json',dict(settings=SETTINGS,frames=counts,
        before_exactly_two=sum(r['before']==2 for r in counts),after_exactly_two=sum(r['after']==2 for r in counts),
        interpretation='Automatic candidate-count recovery, NOT athlete recognition accuracy or clinical validation',
        adapted_from_development=True,optimizer_updates=0))
    print('Fork prepared: preserved baseline, same raw frames, reused unchanged predictions/flow',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();fork(a.root,a.parent.resolve(),a.output.resolve())
