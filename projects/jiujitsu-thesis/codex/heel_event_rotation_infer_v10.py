"""Fixed all-frame rotation probe; cache each view and resume without repeated inference."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_event_rotation_v10 import SETTINGS, restore_person, bounded_box, choose_view
from heel_event_pair_infer_v9 import BASE, OLD
from environment_pose_probe import verify_vendor
from rtmo_probe import VENDOR_COMMIT, decode
from upper_duplicate_v1 import suppress

PAIR = BASE / 'heel_event_pair_v9'


def prepare(output):
    original = read(OLD/'inference/plan.json')
    protected = dict(read(PAIR/'inference/plan.json')['protected'])
    for path in sorted(PAIR.rglob('*')):
        if path.is_file():
            protected[str(path)] = sha(path)
    output.mkdir(parents=True, exist_ok=True)
    write(output/'plan.json', dict(tasks=[dict(task=t) for t in original['tasks']],
          protected=protected, settings=SETTINGS, models=original['models'],
          source_frames=112, new_rotation_views_per_frame=3, development_only=True,
          fixed_before_new_outputs=True, independent_test=False,
          code_sha256={n:sha(Path(__file__).with_name(n)) for n in
                       ('heel_event_rotation_v10.py', 'heel_event_rotation_infer_v10.py',
                        'heel_event_pair_v9.py', 'wholebody_rotation_probe.py', 'upper_duplicate_v1.py')},
          backend='CPUExecutionProvider', training_steps=0, manual_boxes=0))
    return read(output/'plan.json')


def infer(output):
    import cv2
    import onnxruntime as ort
    plan = prepare(output)
    for p, h in plan['protected'].items():
        if sha(Path(p)) != h:
            raise ValueError('Prior artifact changed')
    verify_vendor(BASE/'vendor/rtmlib', VENDOR_COMMIT)
    sys.path.insert(0, str(BASE/'vendor/rtmlib'))
    from rtmlib import RTMO, RTMPose
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    ort.set_default_logger_severity(3)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    detector = pose_model = None
    calls = crops = 0
    cache = output/'cache'
    views_dir = output/'views'
    cache.mkdir(exist_ok=True)
    views_dir.mkdir(exist_ok=True)
    manifest = []
    plan_hash = sha(output/'plan.json')
    for i, entry in enumerate(plan['tasks']):
        task = entry['task']
        if sha(Path(task['image'])) != task['image_sha256']:
            raise ValueError('Source frame changed')
        bgr = cv2.imdecode(np.fromfile(task['image'], np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (360, 640, 3):
            raise ValueError('Native frame contract')
        native = read(OLD/'inference/cache'/(task['key']+'.json'))
        views = [dict(rotation_k=0, people=native['retained_people'])]
        view_hashes = {}
        for k in (1, 2, 3):
            path = views_dir/(task['key']+f'_r{k}.json')
            if not path.exists():
                if detector is None:
                    model = plan['models']['rtmo']
                    if sha(Path(model['path'])) != model['sha256']:
                        raise ValueError('Detector changed')
                    detector = RTMO(model['path'], model_input_size=(640, 640), backend='onnxruntime', device='cpu')
                    detector.session = ort.InferenceSession(model['path'], sess_options=options, providers=['CPUExecutionProvider'])
                rotated = np.ascontiguousarray(np.rot90(bgr, k))
                start = time.perf_counter()
                inputs, ratio = detector.preprocess(rotated)
                raw = decode(detector.inference(inputs), ratio, [0, 0], multiclass_nms)
                people = []
                rejected_boxes = 0
                for p in raw:
                    candidate = dict(xy=p['raw_xy'], scores=p['raw_keypoint_scores'],
                                     box_xyxy=p['box_xyxy'], detector_score=p['detection_score'])
                    try:
                        people.append(restore_person(candidate, k))
                    except ValueError:
                        rejected_boxes += 1
                dedup = suppress(people)
                elapsed = time.perf_counter()-start
                calls += 1
                write(path, dict(task=task, rotation_k=k, people=dedup['candidates'],
                      raw_restored_people=people, rejected_nonintersecting_boxes=rejected_boxes,
                      duplicates=dedup['removed'], elapsed_s=elapsed, plan_sha256=plan_hash))
            record = read(path)
            if record['task'] != task or record['rotation_k'] != k or record['plan_sha256'] != plan_hash:
                raise ValueError('Wrong rotation cache')
            views.append(dict(rotation_k=k, people=record['people']))
            view_hashes[path.name] = sha(path)
        selection = choose_view(views)
        path = cache/(task['key']+'.json')
        if not path.exists():
            k = selection['chosen_rotation_k']
            chosen = selection['selected_indices']
            people = [] if k is None else [views[k]['people'][j] for j in chosen]
            whole = None
            elapsed = 0.
            scope = 'no_pair'
            if k == 0:
                old = read(PAIR/'inference/cache'/path.name)
                if old['selected_people'] != people or old['selection']['selected_indices'] != chosen:
                    raise ValueError('Native pair must remain exact')
                whole = old['wholebody']
                scope = 'reused_v9_crops'
            elif k is not None:
                rotated = np.ascontiguousarray(np.rot90(bgr, k))
                boxes = [bounded_box(views[k]['people'][j]['box_xyxy'], 640, 360) for j in chosen]
                from wholebody_rotation_probe import rotate_box
                rotated_boxes = [rotate_box(b, k, 640, 360) for b in boxes]
                if pose_model is None:
                    model = plan['models']['rtmw']
                    if sha(Path(model['path'])) != model['sha256']:
                        raise ValueError('Wholebody model changed')
                    pose_model = RTMPose(model['path'], model_input_size=(288, 384), to_openpose=False,
                                         backend='onnxruntime', device='cpu')
                    pose_model.session = ort.InferenceSession(model['path'], sess_options=options,
                                                              providers=['CPUExecutionProvider'])
                start = time.perf_counter()
                xy, scores = pose_model(cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB), bboxes=rotated_boxes)
                elapsed = time.perf_counter()-start
                if xy.shape != (2, 133, 2) or scores.shape != (2, 133) or not np.isfinite(xy).all() or not np.isfinite(scores).all():
                    raise ValueError('Wholebody output contract')
                whole = [restore_person(dict(xy=x.tolist(), scores=s.tolist(), box_xyxy=b), k)
                         for x, s, b in zip(xy, scores, rotated_boxes)]
                crops += 2
                scope = 'new_corroborated_rotated_crops'
            write(path, dict(task=task, selection=selection, selected_people=people, wholebody=whole,
                  crop_scope=scope, elapsed_s=elapsed, source_retained_count=len(native['retained_people']),
                  source_native_pair_selected=selection['status']=='native_pair_preserved',
                  view_hashes=view_hashes, plan_sha256=plan_hash, verified_physical_ids=0))
        record = read(path)
        if (record['task'] != task or record['selection'] != selection or record['view_hashes'] != view_hashes or
                record['plan_sha256'] != plan_hash):
            raise ValueError('Pair/rotation cache changed')
        manifest.append(dict(key=task['key'], sha256=sha(path), view_hashes=view_hashes))
        if (i+1) % 8 == 0:
            print(f'Rotation frames {i+1}/112; new RTMO {calls}, RTMW crops {crops}', flush=True)
    records = [read(cache/(r['key']+'.json')) for r in manifest]
    write(output/'receipt.json', dict(cache=manifest, plan_sha256=plan_hash, frames=len(records),
          original_new_rtmo_calls=len(records)*3,
          original_new_rtmw_crops=2*sum(r['crop_scope']=='new_corroborated_rotated_crops' for r in records),
          reused_rtmw_crops=2*sum(r['crop_scope']=='reused_v9_crops' for r in records),
          native_pairs_preserved=sum(r['source_native_pair_selected'] for r in records),
          recovered_pair_candidates=sum(r['selection']['status']=='cross_view_pair_candidate' for r in records),
          independent_accuracy=None, training_steps=0, production_alerts=0))
    for p, h in plan['protected'].items():
        if sha(Path(p)) != h:
            raise ValueError('Prior artifact modified')
    print(dict(new_rtmo_calls_this_run=calls, new_rtmw_crops_this_run=crops, training_steps=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output/'.running.lock'
    with lock.open('x') as stream:
        stream.write('rotation inference; independently cached views')
    try:
        infer(args.output)
    finally:
        lock.unlink()
