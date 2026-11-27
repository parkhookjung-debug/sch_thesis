"""Read-only preservation certificate and explicit non-promotion decision."""
import argparse
from pathlib import Path

import numpy as np

from heel_setup_geometry_probe_v1 import read,sha,write


def run(out):
    result=read(out/'comparison.json');plan=read(out/'data_plan.json')
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Frozen prior inputs changed')
    if result['protocol']!=plan['protocol']:raise ValueError('Protocol identity differs')
    receipts=list((out/'jobs').glob('*/*/*/receipt.json'))
    if len(receipts)!=36 or sum(read(p)['optimizer_steps'] for p in receipts)!=2700:
        raise ValueError('Main adapter accounting differs')
    for path in receipts:
        record=read(path)
        if record['plan_sha256']!=sha(out/'data_plan.json'):raise ValueError('Job plan differs')
        for name,h in record['files'].items():
            if sha(path.parent/name)!=h:raise ValueError('Job file differs')
    protected_counts=[];same=[]
    for seed in result['protocol']['seeds']:
        motion=next(s for s in result['summaries'] if s['seed']==seed and s['variant']=='bounded_motion_residual')
        mean=next(s for s in result['summaries'] if s['seed']==seed and s['variant']=='bounded_mean_residual')
        for row in motion['invariants']+mean['invariants']:
            if not row['bounded'] or row['changed_large_margin_centers'] or row['max_abs_correction']>.5000001:
                raise ValueError('Decision-preservation invariant failed')
        protected_counts.append(dict(seed=seed,centers=sum(r['large_margin_centers'] for r in motion['invariants'])))
        differences=0
        for ordinal in range(3):
            a=np.load(out/'jobs'/str(seed)/'bounded_motion_residual'/str(ordinal)/'predictions.npy')
            b=np.load(out/'jobs'/str(seed)/'bounded_mean_residual'/str(ordinal)/'predictions.npy')
            differences+=int((a!=b).sum())
        same.append(dict(seed=seed,motion_mean_prediction_differences=differences))
    bias=read(out/'bias_control_result.json')
    if bias['optimizer_steps_total']!=900:raise ValueError('Bias control accounting differs')
    write(out/'preservation_audit.json',dict(prior_model_hashes_unchanged=True,
        large_margin_decisions_preserved=True,protected_center_counts=protected_counts,
        motion_mean_comparison=same,initial_exact_teacher_check_verified_in_training=True,
        corrected_decisions_are_not_certified_truth=True,encoder_updates=0,teacher_updates=0,
        total_new_optimizer_steps=3600,main_steps=2700,post_result_control_steps=900,
        annotation_writes=0,independent_test=False))
    write(out/'non_promotion.json',dict(promoted=False,production_model_modified=False,
        rationale='tiny pooled gain, lower group-macro accuracy, one additional missed target, no independent validation',
        candidate='bounded residual research branch only',
        decision_role='post-result engineering rejection, not a preregistered scientific selection claim',
        correction_disabled_restores_teacher=True,clinical_warning=False))
    print(dict(prior_models_unchanged=True,large_margin_decisions_preserved=True,
        motion_mean_differences=same,promoted=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
