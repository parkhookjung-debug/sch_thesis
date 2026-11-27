"""Freeze baseline/ROI provenance and build shared predictions without new model calls."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_flow_v11 import fingerprint
from heel_event_fallback_v12 import choose,SETTINGS
from heel_event_rotation_infer_v10 import BASE,OLD,PAIR

FLOW = BASE/'heel_event_flow_v11'


def prepare(phase):
    output = phase/'inference'
    output.mkdir(parents=True,exist_ok=True)
    protected = dict(read(FLOW/'inference/plan.json')['protected'])
    for path in sorted(FLOW.rglob('*')):
        if path.is_file():
            protected[str(path)] = sha(path)
    tasks = [e['task'] for e in read(PAIR/'inference/plan.json')['tasks']]
    write(output/'plan.json',dict(tasks=[dict(task=t) for t in tasks],protected=protected,settings=SETTINGS,
          new_model_calls=0,new_training_steps=0,cache_reuse_only=True,development_only=True,
          baseline_summary_sha256=sha(PAIR/'analysis/summary.json'),
          preexisting_fallback_outcomes_seen=True,posthoc_v11_integration_comparison=True,
          code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('heel_event_fallback_v12.py','heel_event_fallback_prepare_v12.py')}))
    for path,digest in protected.items():
        if sha(Path(path))!=digest:
            raise ValueError('Original artifact changed')
    cache = output/'cache'
    cache.mkdir(exist_ok=True)
    manifests = []
    native_checks = roi_checks = baseline_checks = 0
    for task in tasks:
        if sha(Path(task['image']))!=task['image_sha256']:
            raise ValueError('Original current frame changed')
        name = task['key']+'.json'
        bpath = PAIR/'inference/cache'/name
        fpath = FLOW/'inference/streams/flow_roi'/name
        baseline,candidate = read(bpath),read(fpath)
        decision = choose(baseline,candidate)
        evidence = []
        if decision['scope']=='baseline_preserved':
            baseline_checks += 1
        elif decision['scope']=='current_roi_fallback':
            native = read(OLD/'inference/cache'/name)
            for slot,(person,origin) in enumerate(zip(decision['selected_people'],decision['origins'])):
                if origin['scope']=='native':
                    observed = native['retained_people'][origin['index']]
                    evidence.append(dict(slot=slot,scope='native',source=str(OLD/'inference/cache'/name),index=origin['index']))
                    native_checks += 1
                else:
                    ref = next(r for r in candidate['roi_refs'] if r['slot']==origin['slot'])
                    path = FLOW/'inference/roi_cache'/ref['file']
                    if sha(path)!=ref['sha256']:
                        raise ValueError('ROI observation receipt mismatch')
                    observed = read(path)['people'][origin['index']]
                    evidence.append(dict(slot=slot,scope='roi',source=str(path),index=origin['index'],sha256=sha(path)))
                    roi_checks += 1
                if person!=observed:
                    raise ValueError('Supplementary pose differs from current-image output')
            if decision['wholebody']!=candidate['wholebody']:
                raise ValueError('Supplementary wholebody output changed')
        record = dict(task=task,selection=decision['selection'],selected_people=decision['selected_people'],
                      wholebody=decision['wholebody'],scope=decision['scope'],
                      selected_indices_namespace=decision['selected_indices_namespace'],
                      source_retained_count=baseline['source_retained_count'],evidence=evidence,
                      source_baseline_sha256=sha(bpath),source_flow_sha256=sha(fpath),
                      decision_sha256=fingerprint(decision),plan_sha256=sha(output/'plan.json'),
                      new_model_calls=0,verified_physical_ids=0,training_steps=0)
        path = cache/name
        write(path,record)
        manifests.append(dict(key=task['key'],sha256=sha(path)))
    records = [read(cache/(r['key']+'.json')) for r in manifests]
    write(output/'receipt.json',dict(cache=manifests,frames=len(records),plan_sha256=sha(output/'plan.json'),
          baseline_pair_exact_checks=baseline_checks,supplementary_native_evidence_checks=native_checks,
          supplementary_roi_evidence_checks=roi_checks,
          selected_pair_frames=sum(bool(r['selected_people']) for r in records),
          supplementary_pair_frames=sum(r['scope']=='current_roi_fallback' for r in records),
          new_rtmo_calls=0,new_rtmw_crops=0,new_lk_calls=0,new_training_steps=0,independent_accuracy=None))
    for path,digest in protected.items():
        if sha(Path(path))!=digest:
            raise ValueError('Prior artifacts modified')
    print(dict(frames=len(records),baseline_preserved=baseline_checks,roi_pose_evidence_checks=roi_checks,
               new_rtmo_calls=0,new_rtmw_crops=0,new_lk_calls=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',type=Path,required=True)
    prepare(parser.parse_args().phase)
