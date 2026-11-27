"""v101 new-set (G81-G88) inference, copy of holdout_infer_v96 with v101 paths; (.venv-topdown), frozen models, NOT scored until human labels exist:
1) keyframes (packet PNGs): RTMO-L + upper-body duplicate suppression -> RTMW-x (wholebody 133) = 'rtmo_rtmw' format of v77
2) dense video (~10 fps) from the athlete-pick frame to the last keyframe: RTMO detections (track_dense_v90 format) and
   RTMW legs on every detection (track_rtmw_v90 format), so the long-tracking warning (v94) can run unchanged.
Output: data/derived/two_athlete/holdout_v101/{inference/rtmo_rtmw, dense, dense_rtmw}/<group>.json (never overwritten)."""
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_infer_v77 import BASE, sha, person

H = BASE/'holdout_v101'
PK = H/'packets'
FPS_TARGET = 10.0
LEG = {'left_hip': 11, 'right_hip': 12, 'left_knee': 13, 'right_knee': 14, 'left_ankle': 15, 'right_ankle': 16}


def main():
    import cv2
    import numpy as np
    import onnxruntime as ort
    from environment_pose_probe import RTMO_SHA, verify_vendor
    from rtmo_probe import decode, VENDOR_COMMIT
    from upper_duplicate_v1 import suppress
    from wholebody_rotation_probe import MODEL_HASH
    vendor = BASE/'vendor/rtmlib'; verify_vendor(vendor, VENDOR_COMMIT); sys.path.insert(0, str(vendor))
    from rtmlib import RTMO, RTMPose
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    m = BASE/'models'
    if sha(m/'rtmo_l_body7_640/end2end.onnx') != RTMO_SHA or sha(m/'rtmw_dw_x_l_384x288/end2end.onnx') != MODEL_HASH: raise ValueError('Frozen model mismatch')
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 8; opt.log_severity_level = 3
    det = RTMO(str(m/'rtmo_l_body7_640/end2end.onnx'), model_input_size=(640, 640), backend='onnxruntime', device='cpu')
    det.session = ort.InferenceSession(str(m/'rtmo_l_body7_640/end2end.onnx'), sess_options=opt, providers=['CPUExecutionProvider'])
    rtmw = RTMPose(str(m/'rtmw_dw_x_l_384x288/end2end.onnx'), model_input_size=(288, 384), to_openpose=False, backend='onnxruntime', device='cpu')
    rtmw.session = ort.InferenceSession(str(m/'rtmw_dw_x_l_384x288/end2end.onnx'), sess_options=opt, providers=['CPUExecutionProvider'])

    def detect(bgr):
        H_, W = bgr.shape[:2]; inp, ratio = det.preprocess(bgr)
        raw = decode(det.inference(inp), ratio, [0, 0], multiclass_nms)
        people = [dict(xy=q['raw_xy'], scores=q['raw_keypoint_scores'], box_xyxy=q['box_xyxy'], detector_score=q['detection_score']) for q in raw]
        kept = suppress(people)['candidates'] if people else []
        boxes = [[max(0., q['box_xyxy'][0]), max(0., q['box_xyxy'][1]), min(W, q['box_xyxy'][2]), min(H_, q['box_xyxy'][3])] for q in kept]
        return kept, boxes

    for d in ('inference/rtmo_rtmw', 'dense', 'dense_rtmw'): (H/d).mkdir(parents=True, exist_ok=True)
    for pk in sorted(PK.iterdir()):
        g = pk.name; man = json.loads((pk/'manifest.json').read_text(encoding='utf-8')); keys = [im['source_frame_index'] for im in man['images']]
        t0 = time.time()
        if not (H/'inference/rtmo_rtmw'/f'{g}.json').exists():
            rows = []
            for im in man['images']:
                bgr = cv2.imdecode(np.fromfile(pk/'frames'/f"{im['source_frame_index']:05d}.png", np.uint8), cv2.IMREAD_COLOR)
                kept, boxes = detect(bgr); ppl = []
                if boxes:
                    xy, sc = rtmw(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bboxes=boxes)
                    ppl = [person(b, q['detector_score'], x, s, 'wholebody133') for b, q, x, s in zip(boxes, kept, xy, sc)]
                rows.append(dict(source_frame_index=im['source_frame_index'], image_sha256=im['sha256'], people=ppl))
            doc = dict(schema='eval-inference-v77', model='rtmo_rtmw', source_group=g, frames=rows, not_ground_truth=True, tuning=False, gt_boxes_used=False,
                       model_sha256=dict(rtmo=RTMO_SHA, rtmw=MODEL_HASH), rule='RTMO-L + upper-body suppression -> RTMW-x wholebody (new independent set v101)')
            with (H/'inference/rtmo_rtmw'/f'{g}.json').open('x', encoding='utf-8') as fh: json.dump(doc, fh)
        if (H/'dense'/f'{g}.json').exists(): print(g, 'dense exists'); continue
        video = json.loads((pk/'packet_v79.json').read_text(encoding='utf-8'))['video_path']
        cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS); step = max(1, round(fps / FPS_TARGET))
        want = set(range(keys[0], keys[-1] + 1, step)) | set(keys)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, keys[0] - 60)); idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        rows, legs_rows, checks = [], [], {}
        while idx <= keys[-1]:
            ok, bgr = cap.read()
            if not ok: break
            if idx in want:
                if idx in keys:
                    ref = cv2.imread(str(pk/'frames'/f'{idx:05d}.png')); checks[idx] = round(float(np.abs(bgr.astype(int) - ref).mean()), 2)
                kept, boxes = detect(bgr)
                rows.append(dict(frame=idx, people=[dict(box=b, score=float(q['detector_score']), xy=[[float(a), float(c)] for a, c in q['xy']],
                                                         kpt_scores=[float(s) for s in q['scores']]) for b, q in zip(boxes, kept)]))
                lg = []
                if boxes:
                    xy, sc = rtmw(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bboxes=boxes)
                    lg = [{n: dict(xy=[float(x[i][0]), float(x[i][1])], score=float(s[i])) for n, i in LEG.items()} for x, s in zip(xy, sc)]
                legs_rows.append(dict(frame=idx, legs=lg))
            idx += 1
        cap.release()
        with (H/'dense'/f'{g}.json').open('x', encoding='utf-8') as fh:
            json.dump(dict(schema='track-dense-v90', group=g, fps=fps, step=step, annotated=keys, keyframe_pixel_diff=checks, model_sha256=RTMO_SHA, frames=rows), fh)
        with (H/'dense_rtmw'/f'{g}.json').open('x', encoding='utf-8') as fh:
            json.dump(dict(schema='track-dense-rtmw-v90', group=g, model_sha256=MODEL_HASH, frames=legs_rows), fh)
        print(dict(group=g, dense_frames=len(rows), sec=round(time.time() - t0), max_keyframe_diff=max(checks.values()) if checks else None), flush=True)


if __name__ == '__main__':
    main()
