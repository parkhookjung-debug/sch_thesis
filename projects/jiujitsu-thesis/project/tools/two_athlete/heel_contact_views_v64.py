"""Unordered temporal wrist/ankle ROI hypotheses, not contact or owner truth."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image, ImageDraw
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_hook_rgb_probe_v1 import save_array
from upper_duplicate_v1 import suppress, upper

METHOD = dict(schema='heel-temporal-contact-views-v64', anchors=[0, 8, 15], joint_confidence=.5,
    wrist_ankle_gate_px=80., center_stability_px=64., minimum_anchor_support=2,
    square_min_side=160, square_max_side=320, limb_margin_px=24,
    selection='exactly two nonduplicate detections; cross-person elbow/wrist-knee/ankle proximity; repeated spatial location at >=2 anchors',
    crop='fixed square union of supported limb points in 16-frame window; no torso anchors',
    multiple='prefer more anchor support, smaller center spread, smaller wrist/ankle gap; deterministic index tie break',
    fallback='exact full-scene feature when no stable small ROI; no crop forward',
    pose_model='retained RTMO-L Body7', physical_identity_verified=False, semantic_contact_verified=False,
    heel_coordinates_available=False, temporal_person_tracking=False, temporal_tracking=False,
    offline_future_context=True, encoder_updates=0, label_inputs=False, new_human_labels=False)


def proposals(people):
    candidates = suppress(people)['candidates']
    if len(candidates) != 2: return []
    prepared = []
    for p in candidates:
        xy, valid = upper(p); valid &= np.asarray(p['scores']) >= .5
        prepared.append((xy, valid))
    result = []
    for a, b in ((0, 1), (1, 0)):
        xy, valid = prepared[a]; other, other_valid = prepared[b]
        for elbow, wrist in ((7, 9), (8, 10)):
            for knee, ankle in ((13, 15), (14, 16)):
                if not (valid[elbow] and valid[wrist] and other_valid[knee] and other_valid[ankle]): continue
                distance = float(np.linalg.norm(xy[wrist]-other[ankle]))
                if distance > 80.: continue
                result.append(dict(detection_a=a, detection_b=b, joints=[elbow, wrist, knee, ankle], distance_px=distance,
                    center=((xy[wrist]+other[ankle])/2).tolist(), points=[xy[elbow].tolist(), xy[wrist].tolist(), other[knee].tolist(), other[ankle].tolist()]))
    return result


def square(points):
    xy = np.asarray(points, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all(): raise ValueError('Finite limb points required')
    side = max(160, int(np.ceil(np.ptp(xy, axis=0).max()+48)))
    if side > 320: return None
    center = (xy.min(0)+xy.max(0))/2
    x = min(max(int(np.floor(center[0]-side/2)), 0), 640-side)
    y = min(max(int(np.floor(center[1]-side/2)), 0), 360-side)
    return [x, y, x+side, y+side]


def temporal_region(anchor_proposals):
    if len(anchor_proposals) != 3: raise ValueError('Exactly three anchors required')
    options = []
    for a, items in enumerate(anchor_proposals):
        for ordinal, p in enumerate(items):
            support = [(a, ordinal, p)]
            for b, others in enumerate(anchor_proposals):
                if b == a or not others: continue
                j = min(range(len(others)), key=lambda i: (float(np.linalg.norm(np.asarray(p['center'])-others[i]['center'])), i))
                if np.linalg.norm(np.asarray(p['center'])-others[j]['center']) <= 64.: support.append((b, j, others[j]))
            if len(support) < 2: continue
            centers = np.asarray([q['center'] for _, _, q in support])
            spread = float(np.linalg.norm(centers[:, None]-centers[None, :], axis=-1).max())
            if spread > 64.: continue
            box = square([point for _, _, q in support for point in q['points']])
            if box is None: continue
            support.sort(); gap = float(np.mean([q['distance_px'] for _, _, q in support]))
            options.append(((-len(support), spread, gap, a, ordinal), box, support))
    if not options:
        return dict(bounds=[0, 0, 640, 360], available=False, reason='no_two_anchor_small_stable_candidate', support=[],
            physical_identity_verified=False, semantic_contact_verified=False)
    rank, box, support = min(options, key=lambda row: row[0])
    return dict(bounds=box, available=True, reason='spatially_repeated_geometry_only', center_spread_px=rank[1],
        support=[dict(anchor=METHOD['anchors'][a], proposal_index=j, proposal=p) for a, j, p in support],
        physical_identity_verified=False, semantic_contact_verified=False)


def check_plan(out):
    plan = read(out/'method_plan.json')
    if plan['method'] != METHOD: raise ValueError('Frozen method differs')
    for p, h in plan['protected'].items():
        if sha(Path(p)) != h: raise ValueError('Protected feature input changed')
    for n, h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed feature code changed')
    return plan


def prepare(root, out):
    from environment_pose_probe import RTMO_SHA
    from heel_contact_compare_v64 import PROTOCOL
    base = root/'data/derived/two_athlete'; old = read(base/'heel_videomae_v54/features/method_plan.json')
    model = base/'models/rtmo_l_body7_640/end2end.onnx'
    if sha(model) != RTMO_SHA: raise ValueError('Retained pose model changed')
    protected = dict(old['protected']); protected[str(model)] = RTMO_SHA
    old_pose = base/'heel_context_v44'
    for n, h in read(old_pose/'pose_receipt.json')['cache'].items():
        protected[str(old_pose/'pose_cache'/n)] = h
    protected[str(old_pose/'pose_receipt.json')] = sha(old_pose/'pose_receipt.json')
    for p in (base/'heel_videomae_v54/features/method_plan.json', base/'heel_videomae_v54/features/model/receipt.json'):
        protected[str(p)] = sha(p)
    for n, h in read(base/'heel_videomae_v54/features/model/receipt.json')['file_sha256'].items(): protected[str(base/'heel_videomae_v54/features/model'/n)] = h
    tasks = old['tasks']
    if len(tasks) != 566: raise ValueError('Complete native scope required')
    unique = {}
    for t in tasks:
        for j in METHOD['anchors']:
            f = t['frames'][j]; unique.setdefault(f['image_sha256'], f)
    out.mkdir(parents=True, exist_ok=True)
    write(out/'comparison_protocol.json', PROTOCOL)
    write(out/'method_plan.json', dict(method=METHOD, tasks=tasks, pose_tasks=list(unique.values()), protected=protected,
        root=str(root), pose_model=str(model), model_folder=str(base/'heel_videomae_v54/features/model'),
        runtime=old['runtime'], runtime_video_code_sha256=old['runtime_video_code_sha256'],
        global_features=str(base/'heel_videomae_v54/features/videomae_ordered.npy'),
        global_sha256=sha(base/'heel_videomae_v54/features/videomae_ordered.npy'),
        code_sha256={n: sha(Path(__file__).with_name(n)) for n in ('heel_contact_views_v64.py', 'heel_contact_infer_v64.py', 'heel_contact_compare_v64.py', 'upper_duplicate_v1.py', 'rtmo_probe.py', 'heel_videomae_checkpoint_v54.py')}))
    check_plan(out); print(dict(prepared=True, windows=566, unique_pose_anchors=len(unique), label_inputs=False), flush=True)


def pose(out):
    plan = check_plan(out)
    import cv2
    from environment_pose_probe import verify_vendor
    from rtmo_probe import VENDOR_COMMIT, decode
    vendor = Path(plan['root'])/'data/derived/two_athlete/vendor/rtmlib'; verify_vendor(vendor, VENDOR_COMMIT)
    sys.path.insert(0, str(vendor))
    from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    cache = out/'pose_cache'; cache.mkdir(exist_ok=True); model = None; new = 0; reused = 0
    previous = Path(plan['root'])/'data/derived/two_athlete/heel_context_v44/pose_cache'
    for i, f in enumerate(plan['pose_tasks']):
        path = cache/(f['image_sha256']+'.json')
        if not path.exists():
            old = previous/path.name
            if old.exists():
                r = read(old)
                if r['image_sha256'] != f['image_sha256'] or r['model_sha256'] != plan['protected'][plan['pose_model']]: raise ValueError('Reused pose identity differs')
                people = r['people']; elapsed = 0.; reused += 1
            else:
                if model is None: model = RTMO(plan['pose_model'], model_input_size=(640, 640), backend='onnxruntime', device='cpu')
                if sha(Path(f['image'])) != f['image_sha256']: raise ValueError('Native pose image changed')
                image = cv2.imdecode(np.fromfile(f['image'], np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape != (360, 640, 3): raise ValueError('Native frame shape differs')
                started = time.perf_counter(); actual, ratio = model.preprocess(image)
                raw = decode(model.inference(actual), ratio, [0, 0], multiclass_nms)
                people = [dict(xy=p['raw_xy'], scores=p['raw_keypoint_scores'], detector_score=p['detection_score']) for p in raw]
                elapsed = time.perf_counter()-started; new += 1
            write(path, dict(image_sha256=f['image_sha256'], model_sha256=plan['protected'][plan['pose_model']],
                people=people, proposals=proposals(people), elapsed_s=elapsed, reused_source=str(old) if old.exists() else None))
        r = read(path)
        if r['image_sha256'] != f['image_sha256'] or r['model_sha256'] != plan['protected'][plan['pose_model']] or r['proposals'] != proposals(r['people']): raise ValueError('Pose replay differs')
        if i%100 == 0 or i+1 == len(plan['pose_tasks']): print(dict(pose_frames=i+1, new_pose_frames_this_run=new), flush=True)
    regions = []
    for t in plan['tasks']:
        anchors = [read(cache/(t['frames'][j]['image_sha256']+'.json'))['proposals'] for j in METHOD['anchors']]
        regions.append(dict(index=t['index'], key=t['key'], source_group=t['source_group'], **temporal_region(anchors)))
    write(out/'regions.json', regions)
    write(out/'pose_receipt.json', dict(method_sha256=sha(out/'method_plan.json'), regions_sha256=sha(out/'regions.json'),
        frames=len(plan['pose_tasks']), new_original_pose_frames=sum(read(p)['reused_source'] is None for p in cache.glob('*.json')),
        available_windows=sum(r['available'] for r in regions), full_scene_fallbacks=sum(not r['available'] for r in regions),
        cache={p.name: sha(p) for p in cache.glob('*.json')}, pose_accuracy=None, contact_accuracy=None, ownership_accuracy=None))
    print(dict(complete=True, new_pose_frames_this_run=new, reused_frames_this_run=reused,
        available_windows=sum(r['available'] for r in regions)), flush=True)


def preview(out):
    plan = check_plan(out); regions = read(out/'regions.json'); selected = []; outputs = {}
    for group in sorted({r['source_group'] for r in regions}):
        rows = [r for r in regions if r['source_group'] == group]
        available = [r for r in rows if r['available']]; missing = [r for r in rows if not r['available']]
        for subset in (available, missing):
            if subset: selected.append(subset[len(subset)//2])
    for page in range(0, len(selected), 4):
        canvas = Image.new('RGB', (1004, 56+4*400), 'white'); d = ImageDraw.Draw(canvas)
        d.text((8, 8), 'Geometry ROI hypotheses / no contact or physical owner truth / selection by availability only', fill='black')
        for row, r in enumerate(selected[page:page+4]):
            top = 56+400*row; t = plan['tasks'][r['index']]
            d.text((8, top), r['key']+f" | available={r['available']} | support={len(r['support'])}", fill='black')
            for j, frame_index in enumerate(METHOD['anchors']):
                f = t['frames'][frame_index]
                if sha(Path(f['image'])) != f['image_sha256']: raise ValueError('Preview RGB changed')
                with Image.open(f['image']) as im: im = im.convert('RGB')
                overlay = ImageDraw.Draw(im)
                if r['available']: overlay.rectangle(r['bounds'], outline='yellow', width=3)
                canvas.paste(im.resize((320, 180)), (8+332*j, top+24))
                d.text((8+332*j, top+207), ('start', 'center', 'end')[j], fill='black')
            if r['available']:
                with Image.open(t['frames'][8]['image']) as im: crop = im.convert('RGB').crop(r['bounds'])
                crop.thumbnail((160, 160)); canvas.paste(crop, (8, top+230))
                d.text((184, top+240), str(r['bounds'])+' | '+r['reason'], fill='black')
            else: d.text((8, top+240), r['reason']+' | exact full-scene feature fallback', fill='black')
        p = out/(f'roi_preview_{page//4+1:02d}.png')
        if p.exists(): raise ValueError('Preserve prior preview')
        canvas.save(p); outputs[p.name] = sha(p)
    write(out/'preview_receipt.json', dict(outputs=outputs, indices=[r['index'] for r in selected],
        selection_by_labels=False, selection_by_classifier_score=False, contact_accuracy=None, owner_accuracy=None))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output', type=Path, required=True); p.add_argument('--action', choices=('prepare', 'pose', 'preview'), required=True)
    a = p.parse_args(); prepare(a.root, a.output) if a.action == 'prepare' else {'pose': pose, 'preview': preview}[a.action](a.output)
