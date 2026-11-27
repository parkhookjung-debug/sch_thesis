"""v97 candidate A3 (.venv-topdown): mask-conditioned input for the frozen RTMW-x. For each evaluated keyframe and athlete with a
SAM 2 mask (gated run): the OTHER athlete's mask pixels (outside the own mask) are painted grey (114), and the own mask's
bounding box is given to RTMW as the person box. Output per keyframe = exactly two instances [A, B] (an athlete without a mask
gets an all-zero-score instance). Usage: eval_v97_maskinput.py dev|harmony
Output: data/derived/two_athlete/nolabel_v97/maskinput_gate/<dataset>/<group>.json (never overwritten)."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_infer_v77 import BASE, sha, person

V97 = BASE/'nolabel_v97'
PACKETS = {'dev': BASE/'eval_keyframes_v79/packets', 'harmony': BASE/'eval_keyframes_h82/packets'}
GREY = 114


def main():
    import cv2
    import numpy as np
    import onnxruntime as ort
    from environment_pose_probe import verify_vendor
    from rtmo_probe import VENDOR_COMMIT
    from wholebody_rotation_probe import MODEL_HASH
    vendor = BASE/'vendor/rtmlib'; verify_vendor(vendor, VENDOR_COMMIT); sys.path.insert(0, str(vendor))
    from rtmlib import RTMPose
    m = BASE/'models/rtmw_dw_x_l_384x288/end2end.onnx'
    if sha(m) != MODEL_HASH: raise ValueError('Frozen model mismatch')
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 8; opt.log_severity_level = 3
    rtmw = RTMPose(str(m), model_input_size=(288, 384), to_openpose=False, backend='onnxruntime', device='cpu')
    rtmw.session = ort.InferenceSession(str(m), sess_options=opt, providers=['CPUExecutionProvider'])
    dataset = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else 'gate'     # 'box' = exploratory box-prompt masks
    src = V97/f'sam2_{tag}'/dataset; out = V97/f'maskinput_{tag}'/dataset; out.mkdir(parents=True, exist_ok=True)
    for gd in sorted(p for p in src.iterdir() if (p/'track.json').exists()):
        g = gd.name; target = out/f'{g}.json'
        if target.exists(): continue
        rows = []
        for mp in sorted(gd.glob('kf_*.png')):
            k = int(mp.stem[3:]); lab = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            bgr = cv2.imdecode(np.fromfile(PACKETS[dataset]/g/'frames'/f'{k:05d}.png', np.uint8), cv2.IMREAD_COLOR)
            ppl = []
            for val in (1, 2):
                ys, xs = np.nonzero(lab == val)
                if not len(xs):
                    ppl.append(person([0, 0, 1, 1], 0.0, np.zeros((133, 2)), np.zeros(133), 'wholebody133')); continue
                box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
                im = bgr.copy(); im[(lab != val) & (lab != 0)] = GREY
                xy, sc = rtmw(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), bboxes=[box])
                ppl.append(person(box, 1.0, xy[0], sc[0], 'wholebody133'))
            rows.append(dict(source_frame_index=k, people=ppl))
        with target.open('x', encoding='utf-8') as fh:
            json.dump(dict(schema='eval-inference-v77', model='rtmw_maskinput_v97', source_group=g, frames=rows, not_ground_truth=True, tuning=False,
                           gt_boxes_used=False, rule='SAM2 (gated) masks: opponent pixels grey 114, own mask box -> RTMW-x'), fh)
        print(dict(group=g, frames=len(rows)), flush=True)


if __name__ == '__main__':
    main()
