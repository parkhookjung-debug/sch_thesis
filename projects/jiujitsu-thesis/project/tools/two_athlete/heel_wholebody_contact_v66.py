"""Label-free RTMW feasibility probe. Geometric consistency is not owner truth."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time
import numpy as np
from heel_setup_geometry_probe_v1 import read, sha, write
from upper_duplicate_v1 import suppress, upper

MODEL_SHA = 'bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054'
COMMIT = '03a1693e59e4f7cd84582c0fb30459b3bf18ad42'
FEET = ((11, 13, 15, 19, 17, 18), (12, 14, 16, 22, 20, 21))
HANDS = ((5, 7, 9, 91, 92, 96, 100, 104, 108),
         (6, 8, 10, 112, 113, 117, 121, 125, 129))
METHOD = dict(schema='heel-wholebody-feasibility-v66', frames_per_group=4,
    selection='source-group sorted; floor(linspace(0,n-1,4)) task positions; center frame 8; no labels or predictions',
    box_joint_score=.3, box_min_joints=6, box_min_torso=2, box_margin_px=24,
    landmark_score=.5, torso_indices=[5, 6, 11, 12], torso_min_common=2,
    own_torso_median_max_px=32., other_torso_margin_min_px=8., duplicate_heel_px=8.,
    hand_root_wrist_max_px=12., palm_min_bases=3, palm_root_max_px=50.,
    limb_length_min_px=8., limb_length_max_px=240., heel_ankle_shank_fraction=.5,
    heel_ankle_extra_px=8., toe_heel_min_px=4., toe_heel_max_px=120., hand_heel_max_px=48.,
    model_input_wh=[288, 384], color_order='RGB', bbox_padding=1.25,
    metadata_warning='Archive metadata says 192x256; graph must be [batch,3,384,288].',
    backend='onnxruntime_cpu', manual_boxes=False, label_inputs=False, training_steps=0,
    temporal_tracking=False, physical_identity_verified=False, semantic_contact_verified=False,
    injury_probability=None, pose_accuracy=None, classifier_performance=None)


def selected(tasks):
    groups = sorted({t['source_group'] for t in tasks})
    result = []
    for g in groups:
        rows = [t for t in tasks if t['source_group'] == g]
        if len(rows) < 4: raise ValueError('Four distinct task positions required')
        result.extend(rows[int(i)] for i in np.floor(np.linspace(0, len(rows)-1, 4)))
    return result


def automatic_boxes(people):
    s = suppress(people); candidates = s['candidates']
    if len(candidates) != 2:
        return dict(available=False, reason='not_exactly_two_hypotheses', kept_indices=s['kept_indices'], people=[], boxes=[])
    boxes = []
    for p in candidates:
        xy, valid = upper(p)
        if int(valid.sum()) < 6 or int(valid[[5, 6, 11, 12]].sum()) < 2:
            return dict(available=False, reason='insufficient_body_anchors', kept_indices=s['kept_indices'], people=[], boxes=[])
        lo = np.maximum(np.floor(xy[valid].min(0)-24), [0, 0]).astype(int)
        hi = np.minimum(np.ceil(xy[valid].max(0)+24), [640, 360]).astype(int)
        boxes.append([int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])])
    return dict(available=True, reason='unverified_pose_derived_boxes', kept_indices=s['kept_indices'], people=candidates, boxes=boxes)


def valid_points(xy, scores):
    xy = np.asarray(xy, float); scores = np.asarray(scores, float)
    if xy.shape != (133, 2) or scores.shape != (133,): raise ValueError('Expected wholebody133')
    valid = np.isfinite(xy).all(1) & np.isfinite(scores) & (scores >= .5)
    valid &= (xy[:, 0] >= 0) & (xy[:, 0] < 640) & (xy[:, 1] >= 0) & (xy[:, 1] < 360)
    return xy, valid


def torso_match(xy, valid, people, slot):
    distances = []
    for p in people:
        body, ok = upper(p); ok &= np.asarray(p['scores']) >= .5
        common = [j for j in (5, 6, 11, 12) if valid[j] and ok[j]]
        distances.append(float(np.median(np.linalg.norm(xy[common]-body[common], axis=1))) if len(common) >= 2 else None)
    own, other = distances[slot], distances[1-slot]
    passed = own is not None and other is not None and own <= 32. and other-own >= 8.
    return dict(consistent=passed, own_median_px=own, other_median_px=other, physical_identity_verified=False)


def hand(xy, valid, indices):
    shoulder, elbow, wrist, root, *bases = indices
    if not valid[[shoulder, elbow, wrist, root]].all(): return None
    length = float(np.linalg.norm(xy[elbow]-xy[wrist]))
    if not 8. <= length <= 240. or np.linalg.norm(xy[root]-xy[wrist]) > 12.: return None
    usable = [j for j in bases if valid[j] and np.linalg.norm(xy[j]-xy[root]) <= 50.]
    if len(usable) < 3: return None
    return dict(root=root, wrist=wrist, bases=usable, palm=np.mean(xy[[root, *usable]], axis=0).tolist())


def foot(xy, valid, indices):
    hip, knee, ankle, heel, *toes = indices
    if not valid[[hip, knee, ankle, heel]].all(): return None
    length = float(np.linalg.norm(xy[knee]-xy[ankle]))
    if not 8. <= length <= 240. or np.linalg.norm(xy[heel]-xy[ankle]) > .5*length+8.: return None
    usable = [j for j in toes if valid[j] and 4. <= np.linalg.norm(xy[j]-xy[heel]) <= 120.]
    if not usable: return None
    return dict(hip=hip, knee=knee, ankle=ankle, heel=heel, toes=usable)


def diagnostics(people, poses):
    if len(people) != 2 or len(poses) != 2: raise ValueError('Exactly two slot hypotheses required')
    prepared = [valid_points(p['xy'], p['scores']) for p in poses]
    torso = [torso_match(xy, v, people, i) for i, (xy, v) in enumerate(prepared)]
    duplicates = []
    for a in (19, 22):
        for b in (19, 22):
            if prepared[0][1][a] and prepared[1][1][b] and np.linalg.norm(prepared[0][0][a]-prepared[1][0][b]) <= 8.:
                duplicates.append([a, b])
    hands = [[hand(xy, v, j) for j in HANDS] for xy, v in prepared]
    feet = [[foot(xy, v, j) for j in FEET] for xy, v in prepared]
    raw = []; gated = []
    for a, b in ((0, 1), (1, 0)):
        xy, valid = prepared[a]; other, ok = prepared[b]
        for hs, indices in enumerate(HANDS):
            wrist = indices[2]
            for fs, leg in enumerate(FEET):
                heel = leg[3]
                if not valid[wrist] or not ok[heel]: continue
                gap = float(np.linalg.norm(xy[wrist]-other[heel]))
                if gap > 48.: continue
                proposal = dict(hand_slot=a, foot_slot=b, hand_side=hs, foot_side=fs,
                                wrist=wrist, heel=heel, wrist_heel_px=gap)
                raw.append(proposal)
                h, f = hands[a][hs], feet[b][fs]
                if not torso[a]['consistent'] or not torso[b]['consistent'] or duplicates or h is None or f is None: continue
                palm_gap = float(np.linalg.norm(np.asarray(h['palm'])-other[heel]))
                if palm_gap <= 48.: gated.append(dict(**proposal, palm_heel_px=palm_gap, palm=h['palm']))
    return dict(torso=torso, duplicate_heel_pairs=duplicates, hands=hands, feet=feet,
        raw_candidates=raw, gated_candidates=gated,
        heel_points=sum(int(v[[19, 22]].sum()) for _, v in prepared),
        hand_root_points=sum(int(v[[91, 112]].sum()) for _, v in prepared),
        geometry_status='candidate' if gated else 'unknown', contact_label=None,
        physical_identity_verified=False, semantic_contact_verified=False)


def check(out):
    plan = read(out/'plan.json')
    if plan['method'] != METHOD: raise ValueError('Sealed method differs')
    for p, h in plan['protected'].items():
        if sha(Path(p)) != h: raise ValueError('Protected input changed: '+p)
    for n, h in plan['code'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed code changed')
    return plan


def prepare(root, out):
    base = root/'data/derived/two_athlete'; prior = base/'heel_contact_controls_v65'
    receipt = prior/'deployment_receipt.json'
    protected = dict(read(prior/'comparison/plan.json')['protected'])
    protected.update({str(root/p): h for p, h in read(receipt)['copied'].items()})
    protected[str(receipt)] = sha(receipt)
    v64 = base/'heel_contact_v64/features'; source = v64/'method_plan.json'
    tasks = read(source)['tasks']
    if len(tasks) != 566 or len({t['source_group'] for t in tasks}) != 8: raise ValueError('Native scope differs')
    protected[str(source)] = sha(source)
    model = base/'models/rtmw_dw_x_l_384x288/end2end.onnx'
    if sha(model) != MODEL_SHA: raise ValueError('Retained RTMW differs')
    for name in ('end2end.onnx', 'pipeline.json', 'deploy.json', 'detail.json'):
        p = model.with_name(name); protected[str(p)] = sha(p)
    chosen = []
    for ordinal, t in enumerate(selected(tasks)):
        f = t['frames'][8]; pose = v64/'pose_cache'/(f['image_sha256']+'.json')
        r = read(pose)
        if r['image_sha256'] != f['image_sha256']: raise ValueError('Prior pose frame mismatch')
        protected[str(pose)] = sha(pose); protected[f['image']] = f['image_sha256']
        chosen.append(dict(ordinal=ordinal, task_index=t['index'], key=t['key'], source_group=t['source_group'],
                           frame=f, pose_cache=str(pose), boxes=automatic_boxes(r['people'])))
    out.mkdir(parents=True, exist_ok=True)
    write(out/'plan.json', dict(method=METHOD, root=str(root), model=str(model), vendor_commit=COMMIT,
        tasks=chosen, protected=protected, prior_deployment_sha256=sha(receipt),
        sources=['https://arxiv.org/abs/2407.08634', 'https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/coco_wholebody.py'],
        code={n: sha(Path(__file__).with_name(n)) for n in
              ('heel_wholebody_contact_v66.py', 'test_heel_wholebody_contact_v66.py', 'upper_duplicate_v1.py', 'heel_setup_geometry_probe_v1.py', 'environment_pose_probe.py')}))
    check(out); print(dict(prepared=True, frames=len(chosen), automatic_pair_boxes=sum(t['boxes']['available'] for t in chosen), label_inputs=False), flush=True)


def validate_record(t, r):
    if r['task'] != t: raise ValueError('Cached task differs')
    if not t['boxes']['available']:
        if r['poses'] or r['diagnostics'] is not None: raise ValueError('Unavailable boxes inferred')
    else:
        if r['diagnostics'] != diagnostics(t['boxes']['people'], r['poses']): raise ValueError('Geometry replay differs')


def infer(out):
    plan = check(out)
    from environment_pose_probe import verify_vendor
    vendor = Path(plan['root'])/'data/derived/two_athlete/vendor/rtmlib'
    verify_vendor(vendor, COMMIT)
    cache = out/'cache'; cache.mkdir(exist_ok=True); model = None; new = 0
    for t in plan['tasks']:
        p = cache/(f"{t['ordinal']:02d}.json")
        if not p.exists():
            poses = []; elapsed = 0.; repetition = None
            if t['boxes']['available']:
                import cv2
                if model is None:
                    import onnxruntime as ort
                    ort.set_default_logger_severity(3); sys.path.insert(0, str(vendor))
                    from rtmlib import RTMPose
                    model = RTMPose(plan['model'], model_input_size=(288, 384), to_openpose=False, backend='onnxruntime', device='cpu')
                    if model.session.get_inputs()[0].shape[1:] != [3, 384, 288]: raise ValueError('Actual graph shape differs')
                    import importlib.metadata as metadata
                    write(out/'runtime.json', dict(packages={n: metadata.version(n) for n in ('numpy', 'Pillow', 'opencv-python', 'onnxruntime')},
                        graph_shape=model.session.get_inputs()[0].shape, providers=model.session.get_providers(), color_order='RGB'))
                image = cv2.imdecode(np.fromfile(t['frame']['image'], np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape != (360, 640, 3): raise ValueError('Native RGB shape differs')
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                started = time.perf_counter(); xy, scores = model(rgb, bboxes=t['boxes']['boxes']); elapsed = time.perf_counter()-started
                if xy.shape != (2, 133, 2) or scores.shape != (2, 133) or not np.isfinite(xy).all() or not np.isfinite(scores).all(): raise ValueError('Malformed model output')
                poses = [dict(xy=x.tolist(), scores=s.tolist()) for x, s in zip(xy, scores)]
                new += 2
                if not any(read(q).get('repeat_verification') is not None for q in cache.glob('*.json')):
                    repeat_xy, repeat_scores = model(rgb, bboxes=t['boxes']['boxes']); new += 2
                    if not np.array_equal(xy, repeat_xy) or not np.array_equal(scores, repeat_scores): raise ValueError('Exact ONNX repeat differs')
                    repetition = dict(exact_xy=True, exact_scores=True, repeated_poses=2)
            write(p, dict(task=t, poses=poses, elapsed_s=elapsed, repeat_verification=repetition,
                diagnostics=diagnostics(t['boxes']['people'], poses) if poses else None,
                model_sha256=MODEL_SHA, plan_sha256=sha(out/'plan.json')))
        r = read(p)
        if r['model_sha256'] != MODEL_SHA or r['plan_sha256'] != sha(out/'plan.json'): raise ValueError('Cache provenance differs')
        validate_record(t, r)
        print(dict(frame=t['ordinal']+1, new_pose_examples_this_run=new, box_pair=t['boxes']['available'],
                   gated_candidates=len(r['diagnostics']['gated_candidates']) if r['diagnostics'] else 0), flush=True)
    write(out/'inference_receipt.json', dict(plan_sha256=sha(out/'plan.json'),
        cache={p.name: sha(p) for p in sorted(cache.glob('*.json'))},
        original_pose_examples=2*sum(t['boxes']['available'] for t in plan['tasks']), repeat_pose_examples=2,
        training_steps=0, annotation_writes=0, production_model_modified=False))
    print(dict(complete=True, new_pose_examples_this_run=new, training_steps=0), flush=True)


def records(out, plan):
    receipt = read(out/'inference_receipt.json')
    if receipt['plan_sha256'] != sha(out/'plan.json') or len(receipt['cache']) != len(plan['tasks']): raise ValueError('Incomplete receipt')
    result = []
    for t in plan['tasks']:
        p = out/'cache'/(f"{t['ordinal']:02d}.json")
        if sha(p) != receipt['cache'][p.name]: raise ValueError('Cache changed')
        r = read(p); validate_record(t, r); result.append(r)
    return result


def report(out):
    plan = check(out); rows = records(out, plan)
    def stats(items):
        ds = [r['diagnostics'] for r in items if r['diagnostics'] is not None]
        return dict(frames=len(items), box_pair_frames=len(ds), heel_points=sum(d['heel_points'] for d in ds),
            hand_root_points=sum(d['hand_root_points'] for d in ds), torso_consistent_slots=sum(sum(x['consistent'] for x in d['torso']) for d in ds),
            complete_hand_chains=sum(sum(x is not None for pair in d['hands'] for x in pair) for d in ds),
            complete_foot_chains=sum(sum(x is not None for pair in d['feet'] for x in pair) for d in ds),
            duplicate_heel_frames=sum(bool(d['duplicate_heel_pairs']) for d in ds),
            raw_candidate_frames=sum(bool(d['raw_candidates']) for d in ds),
            gated_candidate_frames=sum(bool(d['gated_candidates']) for d in ds),
            unknown_frames=len(items)-sum(bool(d['gated_candidates']) for d in ds))
    summary = dict(overall=stats(rows), groups={g: stats([r for r in rows if r['task']['source_group'] == g]) for g in sorted({r['task']['source_group'] for r in rows})},
        skipped_reasons=dict(Counter(r['task']['boxes']['reason'] for r in rows if not r['task']['boxes']['available'])),
        inference_seconds=sum(r['elapsed_s'] for r in rows), training_steps=0, annotation_writes=0,
        pose_accuracy=None, ownership_accuracy=None, contact_accuracy=None, classifier_performance=None,
        independent_test=False, injury_prediction=False, production_model_modified=False)
    write(out/'summary.json', summary)
    lines = ['# RTMW Whole-Body Feasibility v66', '',
        'Fixed 32 center frames, four per operational source group. No labels, manual boxes, fits or model promotion.',
        'Counters are availability/geometry diagnostics, NOT pose/contact/ownership accuracy.', '',
        '| Group | Frames | Auto box pairs | Raw candidate frames | Gated candidate frames | Unknown |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for g, d in summary['groups'].items(): lines.append(f"| {g} | {d['frames']} | {d['box_pair_frames']} | {d['raw_candidate_frames']} | {d['gated_candidate_frames']} | {d['unknown_frames']} |")
    lines += ['', '## Interpretation', '',
        'Slots are frame-local detector hypotheses, not persistent athlete IDs. Torso agreement can preserve shared errors.',
        'A confidence score is not visibility. Geometric continuity cannot prove physical ownership or heel grip.',
        'Missing/rejected proposals remain unknown, never negative labels. Near-coincident heels can also be real contact.',
        'No torque, injury probability, tap/release latency, real-time or classifier improvement is established.',
        'The model/resolution differ from RTMO: overlays are diagnostic, not a controlled pose accuracy comparison.',
        'Sources are reused development videos; operational source groups need not be independent athletes/sessions.',
        'Existing human answers, feature banks, weights and production behavior are protected and unchanged.', '',
        '[RTMW paper](https://arxiv.org/abs/2407.08634)',
        '[Official joint mapping](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/coco_wholebody.py)', '']
    path = out/'report.md'; text = '\n'.join(lines)
    if path.exists() and path.read_text(encoding='utf-8') != text: raise ValueError('Frozen report differs')
    if not path.exists(): path.write_text(text, encoding='utf-8')
    print(summary, flush=True)


def preview(out):
    from PIL import Image, ImageDraw
    plan = check(out); rows = records(out, plan); outputs = {}
    body_edges = ((5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16))
    colors = ('#00bccd', '#f2478e')
    for page in range(8):
        sheet = Image.new('RGB', (1296, 1680), 'white'); draw = ImageDraw.Draw(sheet)
        draw.text((8, 8), 'RTMO17 vs RTMW133 | unordered D0/D1 hypotheses, not verified IDs | score>=0.5', fill='black')
        for row, r in enumerate(rows[4*page:4*page+4]):
            t = r['task']; top = 32+412*row
            draw.text((8, top), f"{t['ordinal']:02d} {t['key']} | source={t['source_group']}", fill='black')
            with Image.open(t['frame']['image']) as im: rgb = im.convert('RGB')
            for panel in (0, 1):
                im = rgb.copy(); d = ImageDraw.Draw(im)
                pose_rows = t['boxes']['people'] if panel == 0 else r['poses']
                if not t['boxes']['available'] and panel == 0: pose_rows = suppress(read(Path(t['pose_cache']))['people'])['candidates']
                for slot, p in enumerate(pose_rows):
                    color = colors[slot%2]; xy = np.asarray(p['xy']); scores = np.asarray(p['scores'])
                    if panel: _, valid = valid_points(xy, scores)
                    else: _, valid = upper(p); valid &= scores >= .5
                    edges = list(body_edges)
                    if panel:
                        for hip, knee, ankle, heel, toe1, toe2 in FEET: edges.extend(((ankle, heel), (heel, toe1), (heel, toe2)))
                        for shoulder, elbow, wrist, root, *bases in HANDS: edges.extend([(wrist, root), *((root, j) for j in bases)])
                    for a, b in edges:
                        if valid[a] and valid[b]: d.line([tuple(xy[a]), tuple(xy[b])], fill=color, width=2)
                    shown = set(range(17)) | (set(range(17, 23)) | {j for indices in HANDS for j in indices} if panel else set())
                    for j in sorted(shown):
                        if not valid[j]: continue
                        x, y = xy[j]; d.ellipse((x-3, y-3, x+3, y+3), fill=color)
                        if j in (9, 10, 19, 22, 91, 112): d.text((x+3, y+3), str(j), fill='white', stroke_width=1, stroke_fill='black')
                    if panel: d.rectangle(t['boxes']['boxes'][slot], outline=color, width=1)
                if panel and r['diagnostics']:
                    diag = r['diagnostics']; gated = {(p['hand_slot'], p['hand_side'], p['foot_side']) for p in diag['gated_candidates']}
                    for p in diag['raw_candidates']:
                        a = r['poses'][p['hand_slot']]['xy'][p['wrist']]; b = r['poses'][p['foot_slot']]['xy'][p['heel']]
                        green = (p['hand_slot'], p['hand_side'], p['foot_side']) in gated
                        d.line([tuple(a), tuple(b)], fill='#16df45' if green else '#ffad21', width=4)
                sheet.paste(im, (8+640*panel, top+40))
            draw.text((8, top+20), 'RTMO body-only reference', fill='black')
            diag = r['diagnostics']; caption = 'NO AUTOMATIC PAIR / UNKNOWN' if diag is None else f"RTMW | raw={len(diag['raw_candidates'])}, gated={len(diag['gated_candidates'])} | orange=raw, green=gated; NOT grip truth"
            draw.text((648, top+20), caption, fill='black')
        path = out/f'preview_{page+1:02d}.png'
        if path.exists(): raise ValueError('Preserve prior preview')
        sheet.save(path); outputs[path.name] = sha(path)
    write(out/'preview_receipt.json', dict(outputs=outputs, selection_by_labels=False, frames=32, visual_accuracy=None))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output', type=Path, required=True); p.add_argument('--action', choices=('prepare','infer','report','preview'), required=True)
    a = p.parse_args(); prepare(a.root, a.output) if a.action == 'prepare' else {'infer': infer, 'report': report, 'preview': preview}[a.action](a.output)
