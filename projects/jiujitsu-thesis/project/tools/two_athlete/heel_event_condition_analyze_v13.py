"""Check same-image controls and report conditional response, not recognition accuracy."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_condition_v13 import ARMS,ARCHITECTURES,conditions,diagnostics,paired_comparison,SETTINGS


def mean(values):
    values = [float(v) for v in values if v is not None]
    return None if not values else float(np.mean(values))


def validate_controls(records):
    if set(records)!=set(ARMS):
        raise ValueError('Three control records required')
    rgbs = [r['rgb_tensor_sha256'] for r in records.values()]
    if any(len(h)!=2 or h[0]!=h[1] for h in rgbs) or len({h[0] for h in rgbs})!=1:
        raise ValueError('RGB differs across slots or condition arms')
    if records['swapped_torso']['condition_tensor_sha256']!=records['own_torso']['condition_tensor_sha256'][::-1]:
        raise ValueError('Swap did not preserve and exchange condition tensors')
    if records['swapped_torso']['prediction']['input_sha256']!=records['own_torso']['prediction']['input_sha256'][::-1]:
        raise ValueError('Counterfactual full inputs differ beyond slot reversal')
    for record in records.values():
        if np.asarray(record['condition_xy'])[:,13:].any() or np.asarray(record['condition_valid'])[:,13:].any():
            raise ValueError('Lower pose leaked into current condition data')
    return dict(same_rgb_slot_checks=3,cross_arm_same_rgb_checks=1,input_slot_swap_checks=1,lower_input_exclusion_checks=3)


def analyze(phase):
    plan = read(phase/'inference/plan.json')
    receipt = read(phase/'inference/receipt.json')
    for row in receipt['cache']:
        path = phase/'inference/cache'/row['architecture']/(row['key']+'_'+row['arm']+'.json')
        if sha(path)!=row['sha256']:
            raise ValueError('Conditional model cache changed')
    output = phase/'analysis'
    output.mkdir(exist_ok=True)
    write(output/'plan.json',dict(settings=SETTINGS,inference_receipt_sha256=sha(phase/'inference/receipt.json'),
          no_outcome_based_model_selection=True,no_accuracy_estimation=True,
          code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('heel_event_condition_v13.py','heel_event_condition_analyze_v13.py')}))
    samples = []
    controls = Counter()
    for arch in ARCHITECTURES:
        for entry in plan['tasks']:
            task = entry['task']
            records = {arm:read(phase/'inference/cache'/arch/(task['key']+'_'+arm+'.json')) for arm in ARMS}
            controls.update(validate_controls(records))
            predictions = {arm:r['prediction'] for arm,r in records.items()}
            for arm,r in records.items():
                xy,valid = conditions(entry['people'],arm)
                if np.asarray(r['condition_xy']).shape!=(2,17,2) or not np.array_equal(xy,r['condition_xy']) or not np.array_equal(valid,r['condition_valid']):
                    raise ValueError('Recorded inputs differ from current torso condition rule')
            diagnosis = {arm:diagnostics(p,entry['people']) for arm,p in predictions.items()}
            response = paired_comparison(predictions)
            samples.append(dict(task=task,architecture=arch,diagnostics=diagnosis,counterfactual=response,
                           source_scope=entry['source_scope'],physical_identity_verified=False,measurements_enabled=False))
    summaries = []
    cases = []

    def summarize(rows,arch,arm):
        diagnostics_rows = [r['diagnostics'][arm] for r in rows]
        upper = [x for d in diagnostics_rows for x in d['upper_anchor_rows']]
        chains = [x for d in diagnostics_rows for x in d['source_chain_rows']]
        return dict(architecture=arch,arm=arm,frames=len(rows),
            upper_preference_assessable=sum(x['prefers_own_with_margin'] is not None for x in upper),
            upper_prefers_own=sum(x['prefers_own_with_margin'] is True for x in upper),
            mean_upper_own_distance_px=mean(x['own_px'] for x in upper),
            mean_upper_rival_distance_px=mean(x['rival_px'] for x in upper),
            source_knee_ankle_agreement_samples=sum(x['agrees_with_current_rtmo'] for x in chains),
            source_chain_reasons=dict(Counter(x['reason'] for x in chains)),
            same_named_lower_within_6px=sum(d['same_named_lower_within_6px'] for d in diagnostics_rows),
            mean_lower_pair_distance_px=mean(d['lower_pair_mean_distance_px'] for d in diagnostics_rows),
            lower_pair_distance_assessable_frames=sum(d['lower_pair_mean_distance_px'] is not None for d in diagnostics_rows),
            lower_in_frame_predictions=sum(d['lower_predicted_in_frame_count'] for d in diagnostics_rows),
            independent_accuracy=None,measurement_eligible=False)

    for arch in ARCHITECTURES:
        rows = [r for r in samples if r['architecture']==arch]
        for arm in ARMS:
            summaries.append(summarize(rows,arch,arm))
            for case in sorted({r['task']['case'] for r in rows}):
                cases.append(dict(case=case,**summarize([r for r in rows if r['task']['case']==case],arch,arm)))
    responses = []
    for arch in ARCHITECTURES:
        rows = [r['counterfactual'] for r in samples if r['architecture']==arch]
        responses.append(dict(architecture=arch,frames=len(rows),
             blank_slot_max_difference_px=max(r['blank_repeated_slot_max_difference_px'] for r in rows),
             swap_equivariance_max_difference_px=max(r['swapped_vs_reversed_own_max_difference_px'] for r in rows),
             mean_own_vs_swapped_lower_change_px=mean(r['own_vs_swapped_lower_mean_change_px'] for r in rows),
             blank_repeated_output_checks=sum(r['blank_repeated_slot_max_difference_px']<=1e-4 for r in rows),
             swap_equivariance_checks=sum(r['swapped_vs_reversed_own_max_difference_px']<=1e-4 for r in rows),
             independent_identity_accuracy=None))
    summary = dict(arms=summaries,cases=cases,counterfactual=responses,control_checks=dict(controls),
          eligible_pair_frames=len(plan['tasks']),excluded_frames=len(plan['excluded']),source_frames=112,
          actual_model_forwards=receipt['original_new_model_forwards'],actual_person_rgb_examples=receipt['original_person_rgb_examples'],
          condition_response_observed=all(r['mean_own_vs_swapped_lower_change_px'] is not None and
              r['mean_own_vs_swapped_lower_change_px']>1e-4 and r['blank_repeated_output_checks']==r['frames'] and
              r['swap_equivariance_checks']==r['frames'] for r in responses),
          response_evaluation_not_correctness=True,physical_ids_verified=0,independent_accuracy=None,
          pose_model_promoted=False,new_training_steps=0,measurements_enabled=False,production_alerts=0)
    write(output/'samples.json',samples)
    write(output/'summary.json',summary)
    write(output/'receipt.json',dict(files={n:sha(output/n) for n in ('plan.json','samples.json','summary.json')},
                                    pose_model_promoted=False,independent_accuracy=None))
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:
            raise ValueError('Previous model/review modified')
    print(summaries)
    print(responses)
    print(dict(control_checks=dict(controls),actual_model_forwards=summary['actual_model_forwards'],new_training_steps=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',type=Path,required=True)
    analyze(parser.parse_args().phase)
