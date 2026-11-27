"""v97 step 2b (.venv-topdown): dense RTMO-L detections + RTMW legs on every fetched Harmony4D cam01 frame between the first
and last v82 keyframe (same frozen models / duplicate suppression / output formats as track_dense_v90 + track_rtmw_v90 and
holdout_infer_v96), so the v93-v95 warning rules and the v97 candidates run unchanged.
Frames are downsized exactly like v82 (PIL bilinear x0.5); each keyframe is checked against the v82 packet PNG.
The frame rate of the released frames is not used for anything except a time axis -> stored as fps=1.0 (time = frame count).
Output: data/derived/two_athlete/nolabel_v97/harmony/{dense,dense_rtmw}/<group>.json (never overwritten)."""
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_infer_v77 import BASE, sha

PK = BASE/'eval_keyframes_h82/packets'
SRC = BASE.parent.parent/'external/harmony4d_v97_dense'
H = BASE/'nolabel_v97/harmony'
LEG = {'left_hip': 11, 'right_hip': 12, 'left_knee': 13, 'right_knee': 14, 'left_ankle': 15, 'right_ankle': 16}


def main():
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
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
    for d in ('dense', 'dense_rtmw'): (H/d).mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    log = BASE/'nolabel_v97/logs/harmony_fetch.log'
    fetched = {ln.split()[0] for ln in log.read_text(encoding='utf-8').splitlines() if ln.startswith('H')} if log.exists() else set()
    for pk in sorted(PK.iterdir()):
        g = pk.name
        if (only and g not in only) or (H/'dense'/f'{g}.json').exists() or not (SRC/g).exists() or g not in fetched: continue
        keys = [im['source_frame_index'] for im in json.loads((pk/'manifest.json').read_text(encoding='utf-8'))['images']]
        frames = sorted(int(p.stem) for p in (SRC/g).glob('*.jpg'))
        if not set(keys) <= set(frames) or frames[-1] < keys[-1]: print(g, 'incomplete fetch, skipped'); continue
        rows, legs_rows, checks, t0 = [], [], {}, time.time()
        for idx in frames:
            im = Image.open(SRC/g/f'{idx:05d}.jpg').convert('RGB'); W0, H0 = im.size
            im = im.resize((round(W0 * 0.5), round(H0 * 0.5)), Image.BILINEAR); rgb = np.asarray(im); bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if idx in keys:
                ref = cv2.imdecode(np.fromfile(pk/'frames'/f'{idx:05d}.png', np.uint8), cv2.IMREAD_COLOR); checks[idx] = round(float(np.abs(bgr.astype(int) - ref).mean()), 3)
            Hh, Ww = bgr.shape[:2]; inp, ratio = det.preprocess(bgr)
            raw = decode(det.inference(inp), ratio, [0, 0], multiclass_nms)
            people = [dict(xy=q['raw_xy'], scores=q['raw_keypoint_scores'], box_xyxy=q['box_xyxy'], detector_score=q['detection_score']) for q in raw]
            kept = suppress(people)['candidates'] if people else []
            boxes = [[max(0., q['box_xyxy'][0]), max(0., q['box_xyxy'][1]), min(Ww, q['box_xyxy'][2]), min(Hh, q['box_xyxy'][3])] for q in kept]
            rows.append(dict(frame=idx, people=[dict(box=b, score=float(q['detector_score']), xy=[[float(a), float(c)] for a, c in q['xy']],
                                                     kpt_scores=[float(s) for s in q['scores']]) for b, q in zip(boxes, kept)]))
            lg = []
            if boxes:
                xy, sc = rtmw(rgb, bboxes=boxes)
                lg = [{n: dict(xy=[float(x[i][0]), float(x[i][1])], score=float(s[i])) for n, i in LEG.items()} for x, s in zip(xy, sc)]
            legs_rows.append(dict(frame=idx, legs=lg))
        with (H/'dense'/f'{g}.json').open('x', encoding='utf-8') as fh:
            json.dump(dict(schema='track-dense-v90', group=g, fps=1.0, fps_note='time axis = frame count', step=1, annotated=keys,
                           keyframe_pixel_diff=checks, model_sha256=RTMO_SHA, frames=rows), fh)
        with (H/'dense_rtmw'/f'{g}.json').open('x', encoding='utf-8') as fh:
            json.dump(dict(schema='track-dense-rtmw-v90', group=g, model_sha256=MODEL_HASH, frames=legs_rows), fh)
        print(dict(group=g, frames=len(rows), sec=round(time.time() - t0), max_keyframe_diff=max(checks.values())), flush=True)


if __name__ == '__main__':
    main()
