"""v90 step 3 (.venv-topdown): frozen RTMW-x (wholebody 133, 384x288) on every dense RTMO detection
(track_v90/dense/<g>.json), so leg positions are known between keyframes. Same model/hash as rtmo_rtmw.
Stores only hips/knees/ankles (COCO 11-16) per detection, in the dense file's order.
Output: data/derived/two_athlete/track_v90/dense_rtmw/<group>.json (never overwritten)."""
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_infer_v77 import BASE, sha

DENSE = BASE/'track_v90/dense'
OUT = BASE/'track_v90/dense_rtmw'
LEG = {'left_hip': 11, 'right_hip': 12, 'left_knee': 13, 'right_knee': 14, 'left_ankle': 15, 'right_ankle': 16}


def main(only=None):
    import cv2
    import onnxruntime as ort
    from environment_pose_probe import verify_vendor
    from rtmo_probe import VENDOR_COMMIT
    from wholebody_rotation_probe import MODEL_HASH
    vendor = BASE/'vendor/rtmlib'; verify_vendor(vendor, VENDOR_COMMIT); sys.path.insert(0, str(vendor))
    from rtmlib import RTMPose
    m = BASE/'models/rtmw_dw_x_l_384x288/end2end.onnx'
    if sha(m) != MODEL_HASH: raise ValueError('Frozen model mismatch')
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 8; opt.log_severity_level = 3
    net = RTMPose(str(m), model_input_size=(288, 384), to_openpose=False, backend='onnxruntime', device='cpu')
    net.session = ort.InferenceSession(str(m), sess_options=opt, providers=['CPUExecutionProvider'])
    OUT.mkdir(parents=True, exist_ok=True)
    for dp in sorted(DENSE.glob('G*.json')):
        dd = json.loads(dp.read_text(encoding='utf-8')); g = dd['group']
        if (only and g not in only) or (OUT/f'{g}.json').exists(): continue
        video = json.loads((BASE/'eval_keyframes_v79/packets'/g/'packet_v79.json').read_text(encoding='utf-8'))['video_path']
        want = {f['frame']: f for f in dd['frames']}; first, last = min(want), max(want)
        cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, dd['annotated'][0] - 60))
        idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)); rows, t0, crops = [], time.time(), 0
        while idx <= last:
            ok, bgr = cap.read()
            if not ok: break
            if idx in want:
                boxes = [p['box'] for p in want[idx]['people']]; legs = []
                if boxes:
                    xy, sc = net(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bboxes=boxes); crops += len(boxes)
                    legs = [{n: dict(xy=[float(x[i][0]), float(x[i][1])], score=float(s[i])) for n, i in LEG.items()} for x, s in zip(xy, sc)]
                rows.append(dict(frame=idx, legs=legs))
            idx += 1
        cap.release()
        doc = dict(schema='track-dense-rtmw-v90', group=g, model_sha256=MODEL_HASH, rule='RTMW-x on dense RTMO detections (same order)', frames=rows)
        with (OUT/f'{g}.json').open('x', encoding='utf-8') as fh: json.dump(doc, fh)
        print(dict(group=g, frames=len(rows), crops=crops, sec=round(time.time() - t0)), flush=True)


if __name__ == '__main__':
    main(set(sys.argv[1:]) or None)
