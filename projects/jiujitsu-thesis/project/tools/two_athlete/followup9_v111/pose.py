"""v111 pose (plan docs/followup9_plan_v111.md) on the v111 tracks, keyframes only.
P1 (.venv-maskpose): mask-conditioned PMPose-S = frozen v103 plan-A E1 code (eval_v103_maskpose.pose), empty mask -> missing.
P2 (.venv-topdown): RTMW-x (the paper's frozen ONNX) on the tracked mask's box; empty mask -> missing.
Usage: pose.py <P1|P2> <T1,T2,T3> <dev,holdout[,harmony]>  Output followup9_v111/pose/<P>_<T>/<subset>/<g>.json (v103 record format)"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
D = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
F9 = D/'followup9_v111'
PACK = {'dev': D/'eval_keyframes_v79/packets', 'holdout': D/'holdout_v96/packets', 'harmony': D/'eval_keyframes_h82/packets'}
LOWER = dict(left_hip=11, right_hip=12, left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)
BLOCK = {f'G{i}' for i in range(81, 89)}


def amask(lab, a): return ((lab & (1 if a == 'A' else 2)) > 0).astype(np.uint8)


def box_of(m):
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else None


def loaders(P):
    if P == 'P1':
        import copy
        import eval_v103_maskpose as V
        from pmpose_probe import MODEL_HASH, load_pmpose
        from heel_setup_geometry_probe_v1 import sha
        sys.path.insert(0, str(V.VENDOR.resolve()))
        if sha(V.MODEL) != MODEL_HASH: raise ValueError('Frozen PMPose checkpoint mismatch')
        model = load_pmpose(V.VENDOR, V.MODEL); full = copy.deepcopy(model.cfg.test_dataloader.dataset.pipeline)
        pipes = {'mask': full, 'nomask': [p for p in full if p['type'] != 'MaskBackground']}
        return lambda bgr, box, m: V.pose(model, pipes, bgr, box, m), dict(model='PMPose-S mask-conditioned', sha=MODEL_HASH)
    import cv2
    import onnxruntime as ort
    from environment_pose_probe import verify_vendor
    from rtmo_probe import VENDOR_COMMIT
    from wholebody_rotation_probe import MODEL_HASH
    from heel_setup_geometry_probe_v1 import sha
    vendor = D/'vendor/rtmlib'; verify_vendor(vendor, VENDOR_COMMIT); sys.path.insert(0, str(vendor))
    from rtmlib import RTMPose
    path = D/'models/rtmw_dw_x_l_384x288/end2end.onnx'
    if sha(path) != MODEL_HASH: raise ValueError('Frozen RTMW mismatch')
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 6; opt.log_severity_level = 3
    net = RTMPose(str(path), model_input_size=(288, 384), to_openpose=False, backend='onnxruntime', device='cpu')
    net.session = ort.InferenceSession(str(path), sess_options=opt, providers=['CPUExecutionProvider'])
    def f(bgr, box, m):
        xy, sc = net(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bboxes=[box]); xy, sc = xy[0], sc[0]
        return dict(box_xyxy=box, xy=np.asarray(xy).tolist(), scores=np.asarray(sc).tolist(),
                    lower={n: dict(xy=[float(xy[i][0]), float(xy[i][1])], score=float(sc[i])) for n, i in LOWER.items()})
    return f, dict(model='RTMW-x (frozen ONNX) on tracked mask box', sha=MODEL_HASH)


def main():
    import cv2
    sys.stdout.reconfigure(encoding='utf-8'); P = sys.argv[1]; run, info = loaders(P)
    for T in sys.argv[2].split(','):
        for subset in sys.argv[3].split(','):
            for pf in sorted((F9/'prompts'/subset).glob('*.json')):
                doc = json.loads(pf.read_text(encoding='utf-8')); g = doc['group']
                if g in BLOCK: raise SystemExit('G81-G88 must not be read')
                tdir = F9/'track'/T/subset/g; od = F9/'pose'/f'{P}_{T}'/subset; target = od/f'{g}.json'
                if target.exists() or not (tdir/'track.json').exists(): continue
                out = {}
                for k in doc['scored_keyframes']:
                    p = tdir/f'kf_{k:05d}.png'; img = PACK[subset]/g/'frames'/f'{k:05d}.png'
                    if not p.exists() or not img.exists(): continue
                    bgr = cv2.imdecode(np.fromfile(img, np.uint8), cv2.IMREAD_COLOR); lab = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    if lab.shape != bgr.shape[:2]: lab = cv2.resize(lab, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
                    rec = {}
                    for a in 'AB':
                        m = amask(lab, a); b = box_of(m)
                        rec[a] = dict(mode='mask', **run(bgr, b, m)) if b is not None else dict(mode='none')
                    out[str(k)] = rec
                od.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(dict(group=g, pose=P, track=T, subset=subset, info=info, frames=out)), encoding='utf-8')
                print(dict(P=P, T=T, subset=subset, group=g, keyframes=len(out)), flush=True)


if __name__ == '__main__':
    main()
