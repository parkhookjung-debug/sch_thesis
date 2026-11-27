"""Apply unchanged v9 tracking/ownership gates and compare paired development frames."""
import argparse
from collections import Counter
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_event_pair_analyze_v9 import analyze as analyze_geometry
from heel_event_rotation_infer_v10 import PAIR


def analyze(phase):
    plan = read(phase/'inference/plan.json')
    receipt = read(phase/'inference/receipt.json')
    for item in receipt['cache']:
        for name, digest in item['view_hashes'].items():
            if sha(phase/'inference/views'/name) != digest:
                raise ValueError('Rotation view changed')
    analyze_geometry(phase)
    samples = read(phase/'analysis/samples.json')
    summary = read(phase/'analysis/summary.json')
    old = read(PAIR/'analysis/summary.json')
    old_cases = {r['case']:r for r in old['cases']}
    cases = []
    native_exact = 0
    for case in sorted(old_cases):
        rows = [r for r in samples if r['task']['case'] == case]
        recovered = [r for r in rows if r['selection']['status'] == 'cross_view_pair_candidate']
        for r in rows:
            if r['selection']['status'] == 'native_pair_preserved':
                previous = read(PAIR/'inference/cache'/(r['task']['key']+'.json'))
                current = read(phase/'inference/cache'/(r['task']['key']+'.json'))
                if previous['selected_people'] != current['selected_people'] or previous['wholebody'] != current['wholebody']:
                    raise ValueError('Previously selected native pose changed')
                native_exact += 1
        new = next(r for r in summary['cases'] if r['case'] == case)
        cases.append(dict(case=case, frames=len(rows), baseline_selected=old_cases[case]['selected_pair_frames'],
             selected=new['selected_pair_frames'], recovered=len(recovered),
             recovered_native_single_person=sum(r['source_retained_count']==1 for r in recovered),
             recovered_source_counts=dict(Counter(str(r['source_retained_count']) for r in recovered)),
             chosen_rotation_counts=dict(Counter(str(r['selection']['chosen_rotation_k']) for r in recovered)),
             decision_statuses=dict(Counter(r['selection']['status'] for r in rows)),
             upper_continued_before=old_cases[case]['upper_continued_frames'],
             upper_continued_after=new['upper_continued_frames'],
             guarded_chain_before=old_cases[case]['guarded_chain_samples'],
             guarded_chain_after=new['guarded_chain_samples'],
             scene_linked_frames=new['scene_linked_frames'], independent_accuracy=None))
    view_elapsed = [read(phase/'inference/views'/n)['elapsed_s'] for r in receipt['cache'] for n in r['view_hashes']]
    failed = phase/'inference_initial_failed'
    failed_views = list((failed/'views').glob('*.json'))
    failed_crops = sum(read(p)['crop_scope']=='new_corroborated_rotated_crops'
                       for p in (failed/'cache').glob('*.json'))*2
    # The failed preflight is retained and never counted as an evaluated prediction.
    comparison = dict(cases=cases, frames=112, baseline_selected=old['selected_pair_frames'],
         selected=summary['selected_pair_frames'], recovered=receipt['recovered_pair_candidates'],
         recovered_native_single_person=sum(c['recovered_native_single_person'] for c in cases),
         native_pose_exact_checks=native_exact,
         upper_continued_before=old['upper_continued_frames'], upper_continued_after=summary['upper_continued_frames'],
         guarded_chain_before=old['guarded_chain_samples'], guarded_chain_after=summary['guarded_chain_samples'],
         scene_linked_frames=summary['scene_linked_frames'],
         evaluated_new_rtmo_calls=receipt['original_new_rtmo_calls'],
         failed_preflight_rtmo_calls=len(failed_views), actual_total_rtmo_calls=receipt['original_new_rtmo_calls']+len(failed_views),
         evaluated_new_rtmw_crops=receipt['original_new_rtmw_crops'], failed_preflight_rtmw_crops=failed_crops,
         additional_rotation_detector_cpu_elapsed_s=sum(view_elapsed),
         full_stream_fps=None, real_time_verified=False, independent_accuracy=None,
         training_steps=0, expert_ground_truths=0, production_alerts=0,
         baseline_summary_sha256=sha(PAIR/'analysis/summary.json'),
         inference_receipt_sha256=sha(phase/'inference/receipt.json'),
         code_sha256=sha(Path(__file__)))
    write(phase/'analysis/rotation_comparison.json', comparison)
    write(phase/'analysis/rotation_receipt.json', dict(comparison_sha256=sha(phase/'analysis/rotation_comparison.json'),
          source_frames=112, native_pose_exact_checks=native_exact, prior_outputs_preserved=True,
          failed_preflight_files={str(p.relative_to(failed)):sha(p) for p in sorted(failed.rglob('*')) if p.is_file()}))
    for path, digest in plan['protected'].items():
        if sha(Path(path)) != digest:
            raise ValueError('Prior source/model changed')
    print({k:v for k,v in comparison.items() if k not in ('cases', 'code_sha256')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    analyze(parser.parse_args().phase)
