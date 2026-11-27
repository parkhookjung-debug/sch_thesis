"""Verify deployed cached ablation without running a neural network."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_setup_pair_experiment_v1 import CLIPS,row_summary
from heel_setup_video_v1 import InteractionCandidates
from heel_setup_upper_pair_v1 import UpperPairCandidates
from upper_duplicate_v1 import suppress


def verify(root):
    result=root/'heel_setup_pair_comparison_v1'
    frozen=read(result/'frozen_plan.json');summary=read(result/'summary.json')
    for name,digest in frozen['code_hashes'].items():
        if sha(Path(__file__).with_name(name))!=digest:raise ValueError('Deployed code differs: '+name)
    if sha(result/'frozen_plan.json')!=read(result/'receipt.json')['plan_sha256']:raise ValueError('Frozen plan mismatch')
    for name,digest in read(result/'receipt.json')['artifacts'].items():
        if sha(result/name)!=digest:raise ValueError('Artifact changed')
    rows=[]
    for expected,(name,folder) in zip(summary['clips'],CLIPS):
        plan_path=root/folder;plan=read(plan_path/'plan.json')
        output=root/f'{name}_pair_inference_v1';receipt=read(output/'inference_receipt.json')
        if receipt['plan_sha256']!=sha(plan_path/'plan.json') or receipt['packet_id']!=plan['packet_id']:raise ValueError('Plan mismatch')
        if len(plan['tasks'])!=len(receipt['cache']):raise ValueError('Incomplete cache')
        baseline,variant=InteractionCandidates(),UpperPairCandidates();old,new=[],[]
        for task,ref in zip(plan['tasks'],receipt['cache']):
            file=output/'cache'/f"{task['key']}.json"
            if ref['key']!=task['key'] or sha(file)!=ref['sha256']:raise ValueError('Cache mismatch')
            if sha(plan_path/'analysis_frames'/f"{task['key']}.png")!=task['image_sha256']:raise ValueError('Raw changed')
            sample=read(file)
            if sample['task']!=task:raise ValueError('Task mismatch')
            people=suppress(sample['people'])['candidates']
            a=baseline.step(people,task['time_s']);b=variant.step(people,task['time_s']);old.append(a);new.append(b)
            rows.append(dict(clip=name,task=task,baseline=a,variant=b))
        if row_summary(old)!=expected['baseline'] or row_summary(new)!=expected['variant']:raise ValueError('Ablation summary differs')
    if rows!=read(result/'samples.json'):raise ValueError('Detailed replay differs')
    write(root/'fresh_cache_replay.json',dict(status='exact_match',samples=len(rows),new_model_calls=0,training_steps=0,
          deployed_module_hashes={n:sha(Path(__file__).with_name(n)) for n in frozen['code_hashes'] if Path(__file__).with_name(n).is_file()}))
    print('Exact cached replay:',len(rows),'samples, new model calls 0')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--artifacts',type=Path,required=True);a=p.parse_args();verify(a.artifacts)
