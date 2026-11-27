"""v90 step 1 (.venv-topdown): dense RTMO-L person detection between the first and last annotated keyframe of each
YouTube group (~10 fps + every annotated keyframe), same frozen model and duplicate suppression as eval_infer_v77.
Used only to TRACK athlete identity between keyframes; joints at keyframes stay the frozen RTMW outputs.
Each annotated keyframe is checked against the packet PNG (mean abs pixel diff) so frame indices line up.
Output: data/derived/two_athlete/track_v90/dense/<group>.json (never overwritten)."""
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_infer_v77 import BASE, sha
import box_fix_v88 as BF

PK = BASE/'eval_keyframes_v79/packets'
OUT = BASE/'track_v90/dense'
FPS_TARGET = 10.0


def annotated(g):
    pts = BF.load_points()
    return sorted(f['source_frame_index'] for f in pts[g]['frames'] if f['review_status'] == 'complete')


def main(only=None):
    import cv2
    import numpy as np
    import onnxruntime as ort
    from environment_pose_probe import RTMO_SHA, verify_vendor
    from rtmo_probe import decode, VENDOR_COMMIT
    from upper_duplicate_v1 import suppress
    vendor = BASE/'vendor/rtmlib'; verify_vendor(vendor, VENDOR_COMMIT); sys.path.insert(0, str(vendor))
    from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    m = BASE/'models/rtmo_l_body7_640/end2end.onnx'
    if sha(m) != RTMO_SHA: raise ValueError('Frozen model mismatch')
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 8; opt.log_severity_level = 3
    det = RTMO(str(m), model_input_size=(640, 640), backend='onnxruntime', device='cpu')
    det.session = ort.InferenceSession(str(m), sess_options=opt, providers=['CPUExecutionProvider'])
    OUT.mkdir(parents=True, exist_ok=True)
    groups = sorted(g for g in BF.load_points() if g.startswith('G'))
    for g in groups:
        if only and g not in only: continue
        out = OUT/f'{g}.json'
        if out.exists(): continue
        keys = annotated(g)
        if len(keys) < 2: continue
        video = json.loads((PK/g/'packet_v79.json').read_text(encoding='utf-8'))['video_path']
        cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, round(fps / FPS_TARGET)); want = set(range(keys[0], keys[-1] + 1, step)) | set(keys)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, keys[0] - 60)); idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        rows, checks, t0 = [], {}, time.time()
        while idx <= keys[-1]:
            ok, bgr = cap.read()
            if not ok: break
            if idx in want:
                if idx in keys:
                    ref = cv2.imread(str(PK/g/'frames'/f'{idx:05d}.png'))
                    checks[idx] = round(float(np.abs(cv2.resize(bgr, (ref.shape[1], ref.shape[0])).astype(int) - ref).mean()), 2)
                H, W = bgr.shape[:2]
                inp, ratio = det.preprocess(bgr)
                raw = decode(det.inference(inp), ratio, [0, 0], multiclass_nms)
                people = [dict(xy=q['raw_xy'], scores=q['raw_keypoint_scores'], box_xyxy=q['box_xyxy'], detector_score=q['detection_score']) for q in raw]
                kept = suppress(people)['candidates'] if people else []
                rows.append(dict(frame=idx, people=[dict(box=[max(0., q['box_xyxy'][0]), max(0., q['box_xyxy'][1]), min(W, q['box_xyxy'][2]), min(H, q['box_xyxy'][3])],
                                                         score=float(q['detector_score']), xy=[[float(a), float(b)] for a, b in q['xy']],
                                                         kpt_scores=[float(s) for s in q['scores']]) for q in kept]))
            idx += 1
        cap.release()
        doc = dict(schema='track-dense-v90', group=g, fps=fps, step=step, annotated=keys, keyframe_pixel_diff=checks,
                   model_sha256=RTMO_SHA, rule='RTMO-L + upper-body duplicate suppression (as eval_infer_v77)', frames=rows)
        with out.open('x', encoding='utf-8') as fh: json.dump(doc, fh)
        print(dict(group=g, frames=len(rows), sec=round(time.time() - t0), max_keyframe_diff=max(checks.values()) if checks else None), flush=True)


if __name__ == '__main__':
    main(set(sys.argv[1:]) or None)
