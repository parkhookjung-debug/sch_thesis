"""Causal RAFT chain selection with independently predicted arm-surface abstention."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from recovery_probe import read, digest, atomic_json
from upper_sequence_experiment import verify_files
from environment_pose_probe import read_image
from upper_hypothesis_groups import group_candidates
from limb_hypothesis_tracker import LimbHypothesisTracker, LimbSettings, SIDES
from raft_flow_prior import DenseFlowPrior
from limb_hypothesis_experiment import summarize, draw_limb_panel


def surface_filter(semantic, evaluations):
    lookup = {(c['source_index'], c['side']): c for c in semantic['chains']}
    if len(lookup) != len(semantic['chains']): raise ValueError('Duplicate current surface hypothesis')
    def accept(side, candidate):
        entry = lookup.get((candidate['source_index'], side))
        if entry is None or {int(j): xy for j, xy in entry['points'].items()} != candidate['points']:
            raise ValueError('Surface cache does not match current source coordinates')
        evidence = entry['evidence']
        if evidence['identity_verified'] or evidence['visibility_verified'] or evidence['measurement_eligible']:
            raise ValueError('Surface is not independent unverified evidence')
        accepted = evidence['status'] != 'incompatible_arm_surface'
        evaluations.append(dict(source_index=candidate['source_index'], side=side, status=evidence['status'], accepted=accepted))
        return accepted
    return accept


def run(a):
    common = a.root/'data/derived/two_athlete'
    planpath = common/'upper_sequence_frames_v1/sequence_plan.json'
    plan = read(planpath); review = read(a.review)
    baseline = common/'limb_hypothesis_raft_v1'; semantic = common/'schp_parts_sequence_v1'; flow = common/'raft_flow_v1'
    for path in (baseline, semantic, flow):
        state = read(path/'checkpoint.json')
        if state['status'] != 'complete' or state['contract']['plan_sha256'] != digest(planpath): raise ValueError('Invalid frozen source')
        verify_files(path, state['files'])
    raw = common/'upper_sequence_rtmo_v1'
    verify_files(raw, read(raw/'checkpoint.json')['files'])
    code_names = ('limb_parts_experiment.py', 'limb_hypothesis_tracker.py', 'limb_hypothesis_experiment.py', 'raft_flow_prior.py',
                  'temporal_flow_probe.py', 'upper_hypothesis_groups.py', 'upper_sequence_experiment.py', 'environment_pose_probe.py', 'recovery_probe.py')
    settings = LimbSettings()
    contract = dict(plan_sha256=digest(planpath), review_sha256=digest(a.review),
                    checkpoints={p.name: digest(p/'checkpoint.json') for p in (baseline, semantic, flow)},
                    code={n: digest(Path(__file__).parent/n) for n in code_names},
                    condition='same upper tracks and RAFT prior; reject only arm-surface incompatible CURRENT candidates',
                    missing_or_mixed_surface='keep unverified, never assert visible or correct', dataset_role='development_only')
    if contract['review_sha256'] != read(baseline/'checkpoint.json')['contract']['review_sha256']: raise ValueError('Changed cuts')
    a.output.mkdir(parents=True, exist_ok=True); cp = a.output/'checkpoint.json'
    if cp.exists():
        state = read(cp)
        if state['contract'] != contract: raise ValueError('Changed experiment contract')
        verify_files(a.output, state['files'])
        if state['status'] == 'complete': print('Parts ablation verified; no inference.'); return
    else:
        if any(a.output.iterdir()): raise ValueError('Nonempty output without checkpoint')
        state = dict(contract=contract, files={}, completed=[], status='in_progress')
        for n in code_names:
            shutil.copyfile(Path(__file__).parent/n, a.output/n); state['files'][n] = digest(a.output/n)
        shutil.copyfile(a.review, a.output/'review_snapshot.json'); state['files']['review_snapshot.json'] = digest(a.output/'review_snapshot.json')
        atomic_json(cp, state)
    for clip in plan['clips']:
        name = clip['name']
        if name in state['completed']: continue
        provider = DenseFlowPrior(clip, flow)
        control = LimbHypothesisTracker(settings, flow_provider=provider)
        tracker = LimbHypothesisTracker(settings, flow_provider=provider, candidate_filter=lambda side, c: True)
        frozen = read(baseline/(name+'.json'))['records']; records = []; panels = []; times = []
        for index, obs in enumerate(clip['observations']):
            task = obs['task']; source = Path(obs['result']) if obs['reused'] else raw/f'case_{obs["result_index"]:03d}.json'
            original = frozen[index]
            if original['source_result_sha256'] != digest(source) or original['frame'] != task['frame'] or original['pts_s'] != task['pts_s']: raise ValueError('Changed pose/time source')
            if digest(Path(task['image'])) != task['image_sha256']: raise ValueError('Changed input image')
            evidence = read(semantic/f'{name}_{index:02d}.json')
            if evidence['task'] != task or evidence['source_result_sha256'] != digest(source): raise ValueError('Changed surface/pose pairing')
            people = read(source)['candidates']; frame = read_image(task['image']); gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            groups = group_candidates(people, task['width'], task['height'])['groups']; parent = original['conditions']['baseline']
            shot = sum(task['frame'] >= cut for cut in review['clips'][name]['cut_before_frames'])
            actual_control = control.step(people, groups, parent, gray, task['pts_s'], shot)
            if actual_control != original['conditions']['raft_chain']: raise ValueError('Unfiltered RAFT control no longer reproduces')
            evaluations = []; tracker.candidate_filter = surface_filter(evidence, evaluations)
            start = time.perf_counter(); result = tracker.step(people, groups, parent, gray, task['pts_s'], shot)
            times.append((time.perf_counter()-start)*1000)
            record = dict(frame=task['frame'], pts_s=task['pts_s'], shot=shot, source_result_sha256=digest(source),
                          representatives=original['representatives'], surface_evaluations=evaluations,
                          conditions={'baseline': parent, 'raft_chain': actual_control, 'raft_parts_chain': result})
            records.append(record)
            panel = Image.new('RGB', (1920, 416), 'white')
            panel.paste(draw_limb_panel(frame, groups, parent, actual_control, people, f'RAFT | {name} f{task["frame"]}'), (0, 0))
            panel.paste(draw_limb_panel(frame, groups, parent, result, people, f'RAFT + parts abstention | {name} f{task["frame"]}'), (640, 0))
            with np.load(semantic/f'{name}_{index:02d}.npz', allow_pickle=False) as maps:
                colors = np.array([[0,0,0],[245,215,40],[40,180,200],[240,90,90],[175,65,65],[100,220,100],[40,145,40]], dtype=np.uint8)
                overlay = (.6*cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)+.4*colors[maps['labels']]).astype(np.uint8)
            panel.paste(Image.fromarray(overlay), (1280, 40)); d = ImageDraw.Draw(panel)
            d.text((1286,4),'SCHP surface: arms=red, legs=green, torso=cyan',fill='black')
            d.text((1286,19),'No person instance ownership / visibility guarantee',fill='black')
            d.text((1286,401),'Abstention may suppress correct occluded legs too.',fill='black')
            panels.append(panel)
        counts = {m: summarize(records,m) for m in ('baseline','raft_chain','raft_parts_chain')}
        calls = Counter(e['status'] for r in records for e in r['surface_evaluations'])
        atomic_json(a.output/(name+'.json'), dict(records=records, summary=counts, surface_status_counts=dict(calls),
                    accuracy=None, independent_reference_available=False, identity_verified=False,
                    cached_postprocess_timing=dict(median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)))))
        panels[10].save(a.output/(name+'_example.png'))
        panels[0].save(a.output/(name+'.gif'),save_all=True,append_images=panels[1:],duration=150,loop=0)
        for page in range(3):
            sheet=Image.new('RGB',(1920,416*7),'white')
            for i,panel in enumerate(panels[page*7:(page+1)*7]):sheet.paste(panel,(0,i*416))
            sheet.save(a.output/f'{name}_{page+1}.jpg',quality=94)
        for filename in [name+'.json',name+'.gif',name+'_example.png']+[f'{name}_{i}.jpg' for i in range(1,4)]:
            state['files'][filename]=digest(a.output/filename)
        state['completed'].append(name);atomic_json(cp,state);print(name,counts,dict(calls),flush=True)
    atomic_json(a.output/'summary.json',dict(clips={c['name']:read(a.output/(c['name']+'.json'))['summary'] for c in plan['clips']},
                 new_model_forwards=0,training_steps=0,new_human_labels=0,accuracy=None,
                 note='Same raw poses and upper IDs. Arm-surface contradiction causes abstention, not proof of error or recovery.'))
    state['files']['summary.json']=digest(a.output/'summary.json');state['status']='complete';atomic_json(cp,state)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','review','output'):p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
