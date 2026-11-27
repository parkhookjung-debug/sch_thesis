"""Verify actual changed tail tensors and unchanged BatchNorm statistics."""
import argparse
from pathlib import Path

from heel_setup_geometry_probe_v1 import read,sha,write


def run(out):
    import torch
    plan=read(out/'method_plan.json');pretrained=torch.load(plan['r3d_model'],map_location='cpu',weights_only=True)
    original={k[len('layer4.'):]:v for k,v in pretrained.items() if k.startswith('layer4.')}
    rows=[]
    for path in sorted((out/'jobs').glob('*/tail_finetune/*/receipt.json')):
        r=read(path);checkpoint=path.parent/'model.pt'
        if sha(checkpoint)!=r['files']['model.pt']:raise ValueError('Trained checkpoint differs')
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)['tail']
        if set(state)!=set(original):raise ValueError('Tail architecture differs')
        modified=[];bn=[];largest=0.
        for key,before in original.items():
            after=state[key]
            if after.shape!=before.shape:raise ValueError('Tail tensor shape differs')
            if key.endswith(('running_mean','running_var','num_batches_tracked')):
                if not torch.equal(before,after):raise ValueError('BatchNorm running statistics changed')
                bn.append(key)
            elif not torch.equal(before,after):
                modified.append(key);largest=max(largest,float((after-before).abs().max()))
        if not modified:raise ValueError('Claimed tail training did not change any parameters')
        rows.append(dict(seed=r['seed'],group=r['group'],modified_parameter_tensors=modified,
            frozen_batchnorm_statistic_tensors=bn,max_abs_parameter_change=largest,
            trainable_tail_parameters=r['tail_trainable_parameters'],tail_updates=r['tail_updates']))
    if len(rows)!=9:raise ValueError('Exactly nine trained tails required')
    write(out/'tail_audit.json',dict(rows=rows,actual_parameter_changes_verified=True,
        batchnorm_statistics_unchanged=True,stem_file_sha256=sha(out/'stem_features.npy'),
        annotation_writes=0,new_optimizer_steps=0))
    print(dict(audited_tails=9,weights_really_changed=True,batchnorm_statistics_unchanged=True),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
