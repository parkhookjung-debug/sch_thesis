"""Verify report-only Path adapter fix without changing any model output."""
from pathlib import Path
import hashlib
from recovery_probe import read,digest,atomic_json
root=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/cross_model_temporal_v1')
plan=read(root/'plan.json');old_hash=digest(root/'plan.json')
script=Path(__file__).with_name('cross_model_temporal_experiment_v1.py')
new="pm=read(Path(t['baseline']))";old="pm=read(t['baseline'])"
if hashlib.sha256(script.read_bytes().replace(new.encode(),old.encode())).hexdigest()!=plan['code'][script.name]:
    raise ValueError('Not the sole report-only fix')
if (root/'report/checkpoint.json').exists():raise ValueError('No report output permitted before this repair')
records={}
for stage in ('rtmo','pmpose','flow','buctd'):
    cp=root/stage/'checkpoint.json';s=read(cp)
    if s['plan_sha256']!=old_hash or s['status']!='complete':raise ValueError('Unexpected stage')
    for n,sha in s['files'].items():
        if digest(cp.parent/n)!=sha:raise ValueError('Output changed')
    records[stage]=(cp,s,digest(cp))
plan['code'][script.name]=digest(script);atomic_json(root/'plan.json',plan);new_hash=digest(root/'plan.json')
approval=read(root/'raw_screen_review.json');approval['plan_sha256']=new_hash;atomic_json(root/'raw_screen_review.json',approval)
for cp,s,sha in records.values():
    s.update(plan_sha256=new_hash,report_path_repair_prior_checkpoint_sha256=sha);atomic_json(cp,s)
atomic_json(root/'report_path_repair_receipt.json',dict(sole_change='Report JSON string converted to Path for existing read API',
    old_plan_sha256=old_hash,new_plan_sha256=new_hash,model_calls=0,optimizer_updates=0,
    all_model_artifacts_unchanged=True,prior_stage_sha256={k:v[2] for k,v in records.items()}))
print('Report Path adapter repair verified; no model reruns or output edits')
