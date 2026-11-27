"""Recover a fully saved checkpoint after a Windows progress-file rename failure."""
import argparse
import os
from pathlib import Path
import time
import torch
from heel_setup_geometry_probe_v1 import read,sha,write


def recover(phase):
    phase=phase.resolve();training=(phase/'training').resolve()
    if not training.is_relative_to(phase) or (training/'.running.lock').exists():
        raise ValueError('Recovery requires an idle scoped training folder')
    plan_sha=sha(training/'plan.json');folder=phase/'recovery';folder.mkdir(exist_ok=True)
    recovered=[]
    for pending in sorted(training.rglob('progress.json.tmp')):
        if not pending.resolve().is_relative_to(training):raise ValueError('Recovery path outside phase')
        target=pending.with_name('progress.json');old=read(target);new=read(pending)
        if (new['plan_sha256']!=plan_sha or old['plan_sha256']!=plan_sha or
                new['step']!=old['step']+15 or new['losses'][:old['step']]!=old['losses'] or
                len(new['losses'])!=new['step']):raise ValueError('Unverified pending progress')
        checkpoint=(training/new['checkpoint']).resolve()
        if not checkpoint.is_relative_to(training) or sha(checkpoint)!=new['checkpoint_sha256']:
            raise ValueError('Pending checkpoint identity')
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['step']!=new['step'] or state['plan_sha256']!=plan_sha or state['route']!='flip_consistency_v6':
            raise ValueError('Wrong saved model state')
        expected=training/state['fold']/f"seed_{state['seed']}"/state['arm']
        if expected.resolve()!=target.parent.resolve():raise ValueError('Checkpoint belongs to another job')
        name=f"{state['fold']}_{state['seed']}_{state['arm']}"
        for source,suffix in ((target,'previous.json'),(pending,'pending.json')):
            backup=folder/(name+'_'+suffix)
            if backup.exists() and backup.read_bytes()!=source.read_bytes():raise ValueError('Recovery backup differs')
            if not backup.exists():backup.write_bytes(source.read_bytes())
        for attempt in range(5):
            try:
                os.replace(pending,target);break
            except PermissionError:
                if attempt==4:raise
                time.sleep(.1)
        if sha(target)!=sha(folder/(name+'_pending.json')):raise ValueError('Promoted progress differs')
        recovered.append(dict(job=name,from_step=old['step'],to_step=new['step'],
                              saved_checkpoint_sha256=new['checkpoint_sha256'],new_optimizer_steps=0))
    write(folder/'receipt.json',dict(recovered=recovered,new_optimizer_steps=0,
          reason='WinError5 when replacing progress after checkpoint saved; validated payload promoted; old progress retained'))
    print(dict(recovered_jobs=len(recovered),new_optimizer_steps=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True)
    recover(parser.parse_args().phase)
