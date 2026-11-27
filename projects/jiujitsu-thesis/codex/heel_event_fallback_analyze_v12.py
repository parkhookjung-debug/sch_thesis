"""Compare sequence insertion with an isolated supplementary stream preserving primary outputs."""
import argparse
from collections import Counter
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_pair_analyze_v9 import analyze as analyze_insertion
from heel_event_fallback_v12 import choose,supplementary_geometry,preserve_primary,SETTINGS
from heel_event_fallback_prepare_v12 import FLOW,PAIR
from heel_event_flow_v11 import fingerprint


def canonical_geometry(row,indices):
    upper = row['upper_pair']
    order = upper.get('detection_order')
    mapping = None if order is None else [indices[j] for j in order]
    measurements = []
    for m in row['guarded']['measurements']:
        slot = int(m['target_candidate_track'][-1])
        measurements.append(dict(native_index=mapping[slot],side=m['side_unverified'],usable=m['usable'],
                 knee=m['projected_knee_interior_deg'],shank_foot=m['projected_shank_foot_axis_deg'],
                 velocity=m['projected_velocity']))
    measurements.sort(key=lambda m:(m['native_index'],m['side']))
    return dict(status=upper['status'],continued=upper.get('continued',False),native_order=mapping,
                measurements=measurements)


def usable_slots(signature):
    return {(m['native_index'],m['side']) for m in signature['measurements'] if m['usable']}


def analyze(phase):
    plan = read(phase/'inference/plan.json')
    analyze_insertion(phase)
    inserted = {r['task']['key']:r for r in read(phase/'analysis/samples.json')}
    primary_rows = read(PAIR/'analysis/samples.json')
    combined = []
    regressions = []
    primary_exact_checks = primary_pose_exact_checks = 0
    supplemental_rows = []
    for primary in primary_rows:
        task = primary['task']
        name = task['key']+'.json'
        b = read(PAIR/'inference/cache'/name)
        f = read(FLOW/'inference/streams/flow_roi'/name)
        cached = read(phase/'inference/cache'/name)
        decision = choose(b,f)
        if fingerprint(decision)!=cached['decision_sha256']:
            raise ValueError('Frozen source selection differs')
        auxiliary = supplementary_geometry(decision,f)
        preserved = preserve_primary(primary,auxiliary)
        if preserved['primary']!=primary or fingerprint(preserved['primary'])!=fingerprint(primary):
            raise ValueError('Primary temporal/measurement output changed')
        primary_exact_checks += 1
        if decision['scope']=='baseline_preserved':
            if cached['selected_people']!=b['selected_people'] or cached['wholebody']!=b['wholebody']:
                raise ValueError('Primary model arrays modified')
            primary_pose_exact_checks += 1
            before = canonical_geometry(primary,b['selection']['selected_indices'])
            after = canonical_geometry(inserted[task['key']],b['selection']['selected_indices'])
            if before!=after:
                regressions.append(dict(key=task['key'],before=before,after=after,
                     lost_continued=before['continued'] and not after['continued'],
                     gained_continued=after['continued'] and not before['continued'],
                     lost_usable_slots=sorted(usable_slots(before)-usable_slots(after)),
                     gained_usable_slots=sorted(usable_slots(after)-usable_slots(before)),
                     not_physical_id_switch_evaluation=True))
        scene_context = {a:r['scene_candidate_active'] for a,r in primary['scene_links'].items()}
        row = dict(task=task,selection_scope=decision['scope'],source_retained_count=cached['source_retained_count'],
                   pair_candidate_for_display=bool(cached['selected_people']),
                   supplementary_scene_context=scene_context,**preserved,
                   detected_heel_grip=None,detected_tap=None,injury_probability=None)
        combined.append(row)
        if auxiliary is not None:
            supplemental_rows.append(row)
    summaries = []
    original = read(PAIR/'analysis/summary.json')
    insertion = read(phase/'analysis/summary.json')
    for case in sorted({r['task']['case'] for r in combined}):
        rows = [r for r in combined if r['task']['case']==case]
        extra = [r for r in supplemental_rows if r['task']['case']==case]
        old = next(r for r in original['cases'] if r['case']==case)
        added_chains = sum(m['usable'] for r in extra for m in r['supplementary']['guarded']['measurements'])
        summaries.append(dict(case=case,frames=len(rows),primary_pair_frames=old['selected_pair_frames'],
            supplementary_pair_frames=len(extra),combined_display_pair_frames=sum(r['pair_candidate_for_display'] for r in rows),
            supplementary_native_single_frames=sum(r['source_retained_count']==1 for r in extra),
            primary_continued_frames=old['upper_continued_frames'],primary_guarded_chains=old['guarded_chain_samples'],
            supplementary_guarded_chains=added_chains,
            supplementary_chain_unusable_reasons=dict(Counter(m['reason'] for r in extra for m in r['supplementary']['selection_only']['measurements'] if not m['usable'])),
            primary_scene_linked_frames=old['scene_linked_frames'],independent_accuracy=None))
    summary = dict(cases=summaries,frames=112,primary_output_exact_checks=primary_exact_checks,
       primary_model_array_exact_checks=primary_pose_exact_checks,
       primary_pair_frames=original['selected_pair_frames'],
       supplementary_pair_frames=len(supplemental_rows),
       combined_display_pair_frames=sum(r['pair_candidate_for_display'] for r in combined),
       supplementary_native_single_frames=sum(r['source_retained_count']==1 for r in supplemental_rows),
       primary_continued_frames=original['upper_continued_frames'],primary_guarded_chains=original['guarded_chain_samples'],
       supplementary_guarded_chains=sum(r['supplementary_guarded_chains'] for r in summaries),
       primary_scene_linked_frames=original['scene_linked_frames'],
       sequence_insertion=dict(pair_frames=insertion['selected_pair_frames'],continued_frames=insertion['upper_continued_frames'],
            guarded_chains=insertion['guarded_chain_samples'],scene_linked_frames=insertion['scene_linked_frames'],
            existing_selected_semantic_changes=len(regressions),lost_continued_frames=sum(r['lost_continued'] for r in regressions),
            gained_continued_frames=sum(r['gained_continued'] for r in regressions),
            lost_usable_slots=sum(len(r['lost_usable_slots']) for r in regressions),
            gained_usable_slots=sum(len(r['gained_usable_slots']) for r in regressions)),
       supplementary_velocity_samples=0,supplementary_heel_grip_classification=None,supplementary_ids_merged=False,
       transported_measurements=0,production_alerts=0,new_model_calls=0,new_training_steps=0,
       independent_accuracy=None,default_pose_model_promoted=False,
       source_baseline_summary_sha256=sha(PAIR/'analysis/summary.json'),
       inference_receipt_sha256=sha(phase/'inference/receipt.json'))
    output = phase/'preserved_analysis'
    output.mkdir(exist_ok=True)
    write(output/'plan.json',dict(settings=SETTINGS,source_primary_rows_sha256=sha(PAIR/'analysis/samples.json'),
          code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('heel_event_fallback_v12.py','heel_event_fallback_analyze_v12.py')},
          posthoc_v11_integration=True,baseline_primary_results_not_recomputed=True,
          insertion_uses_unchanged_v9_tracking=True,source_tracking_ids_not_bridged=True))
    write(output/'samples.json',combined)
    write(output/'summary.json',summary)
    write(output/'insertion_semantic_changes.json',regressions)
    write(output/'receipt.json',dict(files={n:sha(output/n) for n in ('plan.json','samples.json','summary.json','insertion_semantic_changes.json')},
          primary_output_exact_checks=primary_exact_checks,source_array_exact_checks=primary_pose_exact_checks,
          independently_validated_recognition=False))
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:
            raise ValueError('Prior artifact modified')
    print({k:v for k,v in summary.items() if k!='cases'})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',type=Path,required=True)
    analyze(parser.parse_args().phase)
