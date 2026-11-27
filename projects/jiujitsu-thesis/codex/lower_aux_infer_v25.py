"""Fixed RTMO/automatic-box RTMW inference without GT boxes or optimizer."""
import argparse
from pathlib import Path
import sys

from heel_setup_geometry_probe_v1 import read, sha, write

BASE = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')


def infer(output):
    import cv2
    import numpy as np
    import onnxruntime as ort
    from environment_pose_probe import RTMO_SHA, verify_vendor
    from rtmo_probe import decode, VENDOR_COMMIT
    from wholebody_rotation_probe import MODEL_HASH
    from upper_duplicate_v1 import suppress
    screen = read(output/'scene_screen.json')
    packet = read(output/'packet.json')
    if screen['packet_sha256'] != sha(output/'packet.json') or screen['screened_before_inference'] is not True:
        raise ValueError('Pre-inference scene screening missing')
    decisions = {r['key']:r for r in screen['rows']}
    if set(decisions) != {r['key'] for r in packet['rows']}:
        raise ValueError('Every predetermined image needs a scene decision')
    vendor = BASE/'vendor/rtmlib'; verify_vendor(vendor, VENDOR_COMMIT)
    sys.path.insert(0, str(vendor))
    from rtmlib import RTMO, RTMPose
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    models = dict(rtmo=BASE/'models/rtmo_l_body7_640/end2end.onnx', rtmw=BASE/'models/rtmw_dw_x_l_384x288/end2end.onnx')
    hashes = dict(rtmo=RTMO_SHA, rtmw=MODEL_HASH)
    if any(sha(models[k]) != h for k, h in hashes.items()):
        raise ValueError('Frozen official model mismatch')
    plan = dict(schema='lower-aux-inference-v25', packet_sha256=sha(output/'packet.json'),
        scene_screen_sha256=sha(output/'scene_screen.json'), models=hashes, vendor_commit=VENDOR_COMMIT,
        pair_rule='original duplicate suppression; RTMW only when exactly two automatic boxes survive',
        force_two=False, gt_boxes_used=False, training_steps=0, code_sha256=sha(Path(__file__)))
    write(output/'inference_plan.json', plan)
    cache = output/'inference'; cache.mkdir(exist_ok=True)
    opt = ort.SessionOptions(); opt.intra_op_num_threads=4; opt.inter_op_num_threads=1; opt.log_severity_level=3
    detector = pose = None; new_rtmo = new_rtmw = 0
    for row in packet['rows']:
        if not decisions[row['key']]['two_visible_people']:
            continue
        image = output/row['image']; path = cache/(row['key']+'.json')
        if sha(image) != row['image_sha256']:
            raise ValueError('Input image changed')
        if path.exists():
            result = read(path)
            if result['plan_sha256'] != sha(output/'inference_plan.json') or result['image_sha256'] != sha(image):
                raise ValueError('Cache contract changed')
            continue
        if detector is None:
            detector = RTMO(str(models['rtmo']), model_input_size=(640,640), backend='onnxruntime', device='cpu')
            detector.session = ort.InferenceSession(str(models['rtmo']), sess_options=opt, providers=['CPUExecutionProvider'])
            pose = RTMPose(str(models['rtmw']), model_input_size=(288,384), to_openpose=False, backend='onnxruntime', device='cpu')
            pose.session = ort.InferenceSession(str(models['rtmw']), sess_options=opt, providers=['CPUExecutionProvider'])
        bgr = cv2.imdecode(np.fromfile(image, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (360,640,3):
            raise ValueError('Expected full letterboxed photo')
        import time
        start = time.perf_counter()
        inp, ratio = detector.preprocess(bgr)
        raw = decode(detector.inference(inp), ratio, [0,0], multiclass_nms)
        rtmo_seconds = time.perf_counter()-start; new_rtmo += 1
        people = [dict(xy=p['raw_xy'], scores=p['raw_keypoint_scores'], box_xyxy=p['box_xyxy'],
                       detector_score=p['detection_score']) for p in raw]
        kept = suppress(people)['candidates']; whole = []; rtmw_seconds = 0.
        if len(kept) == 2:
            boxes = [[max(0.,p['box_xyxy'][0]),max(0.,p['box_xyxy'][1]),min(640.,p['box_xyxy'][2]),min(360.,p['box_xyxy'][3])] for p in kept]
            if any(b[0]>=b[2] or b[1]>=b[3] for b in boxes):
                raise ValueError('Invalid automatic box')
            start = time.perf_counter()
            xy, scores = pose(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB), bboxes=boxes)
            rtmw_seconds = time.perf_counter()-start
            if xy.shape != (2,133,2) or scores.shape != (2,133):
                raise ValueError('RTMW wholebody shape mismatch')
            whole = [dict(xy=x.tolist(), scores=s.tolist()) for x,s in zip(xy,scores)]
            new_rtmw += len(whole)
        write(path, dict(key=row['key'], image_sha256=sha(image), plan_sha256=sha(output/'inference_plan.json'),
            raw_people=people, retained_people=kept, wholebody=whole, rtmo_calls=1, rtmw_person_crops=len(whole),
            rtmo_seconds=rtmo_seconds, rtmw_seconds=rtmw_seconds, timing='CPU diagnostic; not a real-time benchmark'))
        print(dict(image=row['key'], rtmo_people=len(kept), rtmw_people=len(whole)), flush=True)
    print(dict(new_rtmo_calls=new_rtmo, new_rtmw_person_crops=new_rtmw, training_steps=0), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    infer(p.parse_args().output)
