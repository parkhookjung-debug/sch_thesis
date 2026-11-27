"""v77 frozen off-the-shelf inference on the 250 v76 keyframes (no tuning, no GT boxes, no forcing two people).
Models: rtmo_l (RTMO-L body7 17 kpts), rtmo_rtmw (RTMO boxes -> RTMW-x wholebody 133, reused from v76 drafts),
rtmo_dwpose (RTMO boxes -> DWPose-L wholebody 133), yolo11x_pose (YOLO11x-pose 17 kpts, separate detector)."""
import argparse
import json
from pathlib import Path
import shutil
import sys

from heel_setup_geometry_probe_v1 import sha, write

BASE = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
KEY = BASE/'eval_keyframes_v76'
OUT = BASE/'eval_inference_v77'
LOWER = {'coco17': dict(left_knee=13, right_knee=14, left_ankle=15, right_ankle=16),
         'wholebody133': dict(left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)}
DW_HASH = '370c6d5777f4b496f718468ef718fe7d4d0f9acbeb7bc6757e0ba80dd692b2d1'


def groups():
    return sorted(p.name for p in (KEY/'packets').iterdir() if (p/'manifest.json').exists())


def frames(g):
    m = json.loads((KEY/'packets'/g/'manifest.json').read_text(encoding='utf-8'))
    return [(im, KEY/'packets'/g/'frames'/f"{im['source_frame_index']:05d}.png") for im in m['images']]


def person(box, score, xy, sc, layout):
    return dict(box_xyxy=[float(v) for v in box], detector_score=float(score), keypoint_layout=layout,
                xy=[[float(a), float(b)] for a, b in xy], scores=[float(v) for v in sc],
                lower={k: dict(xy=[float(xy[i][0]), float(xy[i][1])], score=float(sc[i])) for k, i in LOWER[layout].items()})


def save(model, g, rows, meta):
    (OUT/model).mkdir(parents=True, exist_ok=True)
    write(OUT/model/(g+'.json'), dict(schema='eval-inference-v77', model=model, source_group=g, frames=rows,
                                      not_ground_truth=True, tuning=False, **({'gt_boxes_used': False} | meta)))


def rtmo_family():
    import cv2
    import numpy as np
    import onnxruntime as ort
    from environment_pose_probe import RTMO_SHA, verify_vendor
    from rtmo_probe import decode, VENDOR_COMMIT
    from upper_duplicate_v1 import suppress
    vendor = BASE/'vendor/rtmlib'; verify_vendor(vendor, VENDOR_COMMIT); sys.path.insert(0, str(vendor))
    from rtmlib import RTMO, RTMPose
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    m = BASE/'models'
    if sha(m/'rtmo_l_body7_640/end2end.onnx') != RTMO_SHA or sha(m/'rtmpose_dw_l_256x192/end2end.onnx') != DW_HASH:
        raise ValueError('Frozen model mismatch')
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 6; opt.log_severity_level = 3
    det = RTMO(str(m/'rtmo_l_body7_640/end2end.onnx'), model_input_size=(640, 640), backend='onnxruntime', device='cpu')
    det.session = ort.InferenceSession(str(m/'rtmo_l_body7_640/end2end.onnx'), sess_options=opt, providers=['CPUExecutionProvider'])
    dw = RTMPose(str(m/'rtmpose_dw_l_256x192/end2end.onnx'), model_input_size=(192, 256), to_openpose=False, backend='onnxruntime', device='cpu')
    dw.session = ort.InferenceSession(str(m/'rtmpose_dw_l_256x192/end2end.onnx'), sess_options=opt, providers=['CPUExecutionProvider'])
    for g in groups():
        if (OUT/'rtmo_dwpose'/(g+'.json')).exists() and (OUT/'rtmo_l'/(g+'.json')).exists(): continue
        rows_rtmo, rows_dw = [], []
        for im, p in frames(g):
            bgr = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR); H, W = bgr.shape[:2]
            inp, ratio = det.preprocess(bgr)
            raw = decode(det.inference(inp), ratio, [0, 0], multiclass_nms)
            people = [dict(xy=q['raw_xy'], scores=q['raw_keypoint_scores'], box_xyxy=q['box_xyxy'], detector_score=q['detection_score']) for q in raw]
            kept = suppress(people)['candidates'] if people else []
            boxes = [[max(0., q['box_xyxy'][0]), max(0., q['box_xyxy'][1]), min(W, q['box_xyxy'][2]), min(H, q['box_xyxy'][3])] for q in kept]
            rows_rtmo.append(dict(source_frame_index=im['source_frame_index'], image_sha256=im['sha256'],
                                  people=[person(b, q['detector_score'], q['xy'], q['scores'], 'coco17') for b, q in zip(boxes, kept)]))
            dwp = []
            if boxes:
                xy, sc = dw(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bboxes=boxes)
                dwp = [person(b, q['detector_score'], x, s, 'wholebody133') for b, q, x, s in zip(boxes, kept, xy, sc)]
            rows_dw.append(dict(source_frame_index=im['source_frame_index'], image_sha256=im['sha256'], people=dwp))
        save('rtmo_l', g, rows_rtmo, dict(model_sha256=dict(rtmo=RTMO_SHA), rule='RTMO-L keypoints after duplicate suppression'))
        save('rtmo_dwpose', g, rows_dw, dict(model_sha256=dict(rtmo=RTMO_SHA, dwpose=DW_HASH), rule='RTMO-L boxes -> DWPose-L 256x192'))
        print(dict(group=g, frames=len(rows_rtmo)), flush=True)


def rtmw_reuse():
    """RTMO->RTMW drafts from v76 are the main model output; convert to the common layout without re-running."""
    for g in groups():
        d = json.loads((KEY/'ai_draft_rtmw'/(g+'.json')).read_text(encoding='utf-8'))
        rows = [dict(source_frame_index=f['source_frame_index'], image_sha256=f['image_sha256'],
                     people=[person(p['box_xyxy'], p['detector_score'], p['wholebody_xy'], p['wholebody_scores'], 'wholebody133') for p in f['people']])
                for f in d['frames']]
        save('rtmo_rtmw', g, rows, dict(model_sha256=d['models'], rule=d['rule'], reused_from=str(KEY/'ai_draft_rtmw'/(g+'.json')),
                                       reused_sha256=sha(KEY/'ai_draft_rtmw'/(g+'.json'))))
    print('rtmw reused', len(groups()))


def yolo():
    from ultralytics import YOLO
    model = YOLO(str(BASE/'models/yolo11x-pose.pt'))
    for g in groups():
        if (OUT/'yolo11x_pose'/(g+'.json')).exists(): continue
        rows = []
        for im, p in frames(g):
            res = model.predict(str(p), conf=0.25, classes=[0], verbose=False, imgsz=960)[0]
            people = []
            if res.boxes is not None and len(res.boxes):
                for b, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.keypoints.data.cpu().numpy()):
                    people.append(person(b.tolist(), float(c), k[:, :2].tolist(), k[:, 2].tolist(), 'coco17'))
            rows.append(dict(source_frame_index=im['source_frame_index'], image_sha256=im['sha256'], people=people))
        save('yolo11x_pose', g, rows, dict(model_sha256=dict(yolo=sha(BASE/'models/yolo11x-pose.pt')), rule='YOLO11x-pose conf>=0.25 imgsz 960'))
        print(dict(group=g), flush=True)


def gtbox(annotations, tag):
    """Diagnostic: RTMW-x and DWPose-L with annotated GT body boxes (oracle box). Needs saved v77 annotations."""
    import cv2
    import numpy as np
    import onnxruntime as ort
    from environment_pose_probe import verify_vendor
    from rtmo_probe import VENDOR_COMMIT
    from wholebody_rotation_probe import MODEL_HASH
    from eval_v77 import load_reviews
    vendor = BASE/'vendor/rtmlib'; verify_vendor(vendor, VENDOR_COMMIT); sys.path.insert(0, str(vendor))
    from rtmlib import RTMPose
    m = BASE/'models'
    if sha(m/'rtmw_dw_x_l_384x288/end2end.onnx') != MODEL_HASH or sha(m/'rtmpose_dw_l_256x192/end2end.onnx') != DW_HASH:
        raise ValueError('Frozen model mismatch')
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 6; opt.log_severity_level = 3
    nets = {}
    for name, path, size in (('rtmw_gtbox', m/'rtmw_dw_x_l_384x288/end2end.onnx', (288, 384)), ('dwpose_gtbox', m/'rtmpose_dw_l_256x192/end2end.onnx', (192, 256))):
        net = RTMPose(str(path), model_input_size=size, to_openpose=False, backend='onnxruntime', device='cpu')
        net.session = ort.InferenceSession(str(path), sess_options=opt, providers=['CPUExecutionProvider']); nets[name] = net
    reviews = load_reviews(annotations)
    for g, review in reviews.items():
        rows = {k: [] for k in nets}
        imgs = {im['source_frame_index']: (im, p) for im, p in frames(g)}
        for f in review['frames']:
            im, p = imgs[f['source_frame_index']]
            boxes = [a['body_box'] for a in f['athletes'] if a['identity_visibility'] == 'identifiable' and a['body_box']]
            bgr = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            for k, net in nets.items():
                people = []
                if boxes:
                    xy, sc = net(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bboxes=boxes)
                    people = [person(b, 1.0, x, s, 'wholebody133') for b, x, s in zip(boxes, xy, sc)]
                rows[k].append(dict(source_frame_index=im['source_frame_index'], image_sha256=im['sha256'], people=people))
        for k in nets:
            save(k+tag, g, rows[k], dict(model_sha256=dict(model=sha(m/('rtmw_dw_x_l_384x288' if k.startswith('rtmw') else 'rtmpose_dw_l_256x192')/'end2end.onnx')),
                                         rule='ORACLE DIAGNOSTIC: annotated GT body boxes as input', annotations=str(annotations), gt_boxes_used=True))
        print(dict(gtbox=g), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--action', choices=('rtmo_family', 'rtmw_reuse', 'yolo', 'gtbox'), required=True)
    a.add_argument('--annotations', type=Path, default=Path('D:/Assign/JIUJITSU/data/annotations/eval_v77')); a.add_argument('--tag', default='')
    a.add_argument('--packets-root', type=Path, default=None, help='folder containing packets/ (e.g. data/derived/two_athlete/eval_keyframes_v79)')
    x = a.parse_args()
    if x.packets_root: KEY = x.packets_root
    if x.action == 'gtbox': gtbox(x.annotations, x.tag)
    else: {'rtmo_family': rtmo_family, 'rtmw_reuse': rtmw_reuse, 'yolo': yolo}[x.action]()
