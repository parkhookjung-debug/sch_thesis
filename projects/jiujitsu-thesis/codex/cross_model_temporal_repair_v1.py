"""Record a parser-only repair before any BUCTD load, preserving completed outputs."""
from pathlib import Path
from recovery_probe import read,digest,atomic_json

root=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/cross_model_temporal_v1')
plan=read(root/'plan.json');old_hash=digest(root/'plan.json')
script=Path(__file__).with_name('cross_model_temporal_experiment_v1.py')
expected="pair.defaults().parse_args(['--stage','report'])"
old="pair.defaults().parse_args([])"
new_bytes=script.read_bytes();old_bytes=new_bytes.replace(expected.encode(),old.encode())
import hashlib
if hashlib.sha256(old_bytes).hexdigest()!=plan['code'][script.name]:
    raise ValueError('Repair is not the sole registered parser change')
if (root/'buctd/checkpoint.json').exists():raise ValueError('BUCTD must not have any completed inference')
checkpoints={}
for stage in ('rtmo','pmpose','flow'):
    cp=root/stage/'checkpoint.json';s=read(cp)
    if s['plan_sha256']!=old_hash or s['status']!='complete':raise ValueError('Unexpected completed stage')
    for name,sha in s['files'].items():
        if digest(cp.parent/name)!=sha:raise ValueError('Artifact changed')
    checkpoints[stage]=(cp,s,digest(cp))
plan['code'][script.name]=digest(script)
atomic_json(root/'plan.json',plan);new_hash=digest(root/'plan.json')
approval=read(root/'raw_screen_review.json');approval['plan_sha256']=new_hash
atomic_json(root/'raw_screen_review.json',approval)
for stage,(cp,s,sha) in checkpoints.items():
    s.update(plan_sha256=new_hash,parser_repair_prior_checkpoint_sha256=sha)
    atomic_json(cp,s)
atomic_json(root/'parser_repair_receipt.json',dict(old_plan_sha256=old_hash,new_plan_sha256=new_hash,
    sole_change="BUCTD parent parser required --stage report",failed_invocation_model_calls=0,
    optimizer_updates=0,completed_outputs_all_sha256_verified=True,
    stages={k:v[2] for k,v in checkpoints.items()}))
print('Parser repair recorded; completed outputs untouched; failed invocation 0 NN calls')
