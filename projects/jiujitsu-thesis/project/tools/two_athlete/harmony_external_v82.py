"""v82 external benchmark on Harmony4D (MIT; official TEST split; HTTP range reads only, no full download, no login).
Archives: test/03_grappling2.zip, test/16_mma5.zip (pinned HF revision). Per sequence: one fixed camera (lowest camNN),
10 frames evenly spaced over frames that have image + 2D pose + box; frames downscaled 3840x2160 -> 1920x1080 PNG, GT x0.5.
GT = publisher 2D (SMPL-45 projected from multi-view fits; aria01->A, aria02->B; hips 1/2, knees 4/5, ankles 7/8) =
pseudo ground truth, NOT human labels; per-joint occlusion unknown (in-image joints stored as L0, out-of-image as L3).
SMPL hip joint centres differ from COCO hip keypoints by definition -> report hips separately / knees+ankles as primary.
Actions: index | extract | infer_onnx (.venv-topdown) | infer --model yolo|pmpose|vitpose|bmp (matching venv) | eval (.venv)."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path('D:/Assign/JIUJITSU')
sys.path.insert(0, str(ROOT/'tools/two_athlete'))
REV = '3fedb23fd9d1a92541d98ccbce025c695bd752e4'
ARCHIVES = {'grappling2': f'https://huggingface.co/datasets/Jyun-Ting/Harmony4D/resolve/{REV}/test/03_grappling2.zip',
            'mma5': f'https://huggingface.co/datasets/Jyun-Ting/Harmony4D/resolve/{REV}/test/16_mma5.zip'}
BASE = ROOT/'data/external/harmony4d_v82'
PACKETS = ROOT/'data/derived/two_athlete/eval_keyframes_h82/packets'
PRED = ROOT/'data/derived/two_athlete/eval_inference_h82'
ANN = ROOT/'data/derived/two_athlete/harmony_external_v82/annotations'
META = ROOT/'data/derived/two_athlete/harmony_external_v82/group_meta_h82.json'
N_FRAMES = 10
SMPL = dict(left_hip=1, right_hip=2, left_knee=4, right_knee=5, left_ankle=7, right_ankle=8)
SCALE = 0.5
BYTE_CAP = 5 * 1024**3


def sha(b): return hashlib.sha256(b).hexdigest()


def index():
    from public_bjj_prepare import RangeFile
    for name, url in ARCHIVES.items():
        out = BASE/name; out.mkdir(parents=True, exist_ok=True)
        if (out/'index.json').exists(): print(name, 'index exists'); continue
        remote = RangeFile(url, budget=64 * 1024 * 1024)
        with zipfile.ZipFile(remote) as z:
            rows = [dict(name=i.filename, size=i.file_size, compressed_size=i.compress_size, header_offset=i.header_offset) for i in z.infolist()]
        (out/'index.json').write_text(json.dumps(rows), encoding='utf-8')
        (out/'index_receipt.json').write_text(json.dumps(dict(url=url, revision=REV, archive_bytes=remote.size, etag=remote.etag,
                                                              range_bytes=remote.transferred, members=len(rows), full_download=False)), encoding='utf-8')
        print(name, len(rows), 'members; range bytes', remote.transferred)


def plan(name):
    rows = json.loads((BASE/name/'index.json').read_text(encoding='utf-8'))
    names = {r['name'] for r in rows}
    seqs = {}
    for r in rows:
        m = re.fullmatch(r'[^/]+/([^/]+)/exo/(cam\d+)/images/(\d+)\.jpg', r['name'])
        if m: seqs.setdefault(m[1], {}).setdefault(m[2], []).append(m[3])
    picks = []
    for seq in sorted(seqs):
        cam = sorted(seqs[seq])[0]
        top = next(iter(names)).split('/')[0]
        ok = sorted(f for f in seqs[seq][cam]
                    if f'{top}/{seq}/processed_data/poses2d/{cam}/{f}.npy' in names and f'{top}/{seq}/processed_data/bbox/{cam}/{f}.npy' in names)
        if len(ok) < N_FRAMES: continue
        for i in range(N_FRAMES):
            f = ok[int((i + 0.5) * len(ok) / N_FRAMES)]
            picks.append(dict(seq=seq, cam=cam, frame=f, image=f'{top}/{seq}/exo/{cam}/images/{f}.jpg',
                              pose=f'{top}/{seq}/processed_data/poses2d/{cam}/{f}.npy', box=f'{top}/{seq}/processed_data/bbox/{cam}/{f}.npy'))
    return picks


def extract():
    from PIL import Image
    from public_bjj_prepare import RangeFile
    from harmony_subset import load_publisher_npy
    from landmark_review_v79 import blank_review, validate_review
    meta = {'schema': 'group-meta-h82', 'groups': {}}
    used = 0
    for name, url in ARCHIVES.items():
        picks = plan(name)
        remote = RangeFile(url, budget=BYTE_CAP - used)
        with zipfile.ZipFile(remote) as z:
            by_seq = {}
            for p in picks: by_seq.setdefault(p['seq'], []).append(p)
            for seq, ps in sorted(by_seq.items()):
                g = f'H{name[:2].upper()}{seq[:3]}'          # e.g. HGR001, HMM002
                out = PACKETS/g
                if (out/'manifest.json').exists(): continue
                (out/'frames').mkdir(parents=True, exist_ok=True)
                images, gts = [], []
                for idx, p in enumerate(ps):
                    raw = z.read(p['image']); pose = load_publisher_npy(z.read(p['pose'])); box = load_publisher_npy(z.read(p['box']))
                    im = Image.open(io.BytesIO(raw)).convert('RGB'); W, H = im.size
                    im = im.resize((round(W * SCALE), round(H * SCALE)), Image.BILINEAR)
                    fi = int(p['frame']); path = out/'frames'/f'{fi:05d}.png'; im.save(path)
                    images.append(dict(source_frame_index=fi, decoded_pts_s=float(idx), width=im.size[0], height=im.size[1],
                                       sha256=sha(path.read_bytes()), source_member=p['image'], source_sha256=sha(raw)))
                    gts.append((pose, box))
                vid_sha = sha(json.dumps([i['source_sha256'] for i in images]).encode())
                manifest = dict(schema_version=2, source_sha256=vid_sha, dataset_role='external_pseudo_gt_harmony4d_test', source_group=g,
                                archive=url, sequence=ps[0]['seq'], camera=ps[0]['cam'], license='MIT (Harmony4D HF card)',
                                gt='publisher SMPL-45 2D projection (multi-view fit); NOT human labels', images=images)
                (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
                (out/'packet_v79.json').write_text(json.dumps(dict(video_path=None, external=True)), encoding='utf-8')
                review = blank_review(manifest); review['reviewer_id'] = 'HARMONY4D_PSEUDO_GT'; review['pseudo_gt'] = True
                for f, im, (pose, box) in zip(review['frames'], images, gts):
                    f.update(review_status='complete', shot_or_replay_transition=False,
                             position_name='other_entanglement' if name.startswith('grap') else 'non_entanglement',
                             notes='position_name is archive-level, not frame-level')
                    for a, key in zip(f['athletes'], ('aria01', 'aria02')):
                        b = [float(v) * SCALE for v in box[key][:4]]
                        b = [max(0., b[0]), max(0., b[1]), min(im['width'] - 0.01, b[2]), min(im['height'] - 0.01, b[3])]
                        if not (b[0] < b[2] and b[1] < b[3]):
                            a['identity_visibility'] = 'not_visible'
                            for k in a['keypoints'].values(): k.update(occlusion='L3', xy=None)
                            continue
                        a.update(identity_visibility='identifiable', body_box=b, lr_uncertain=False)
                        for j, si in SMPL.items():
                            x, y = float(pose[key][si][0]) * SCALE, float(pose[key][si][1]) * SCALE
                            inside = 0 <= x < im['width'] and 0 <= y < im['height']
                            a['keypoints'][j] = dict(occlusion='L0' if inside else 'L3', xy=[x, y] if inside else None)
                validate_review(review, manifest)
                d = ANN/g/'reviewer_1'; (d/'revisions').mkdir(parents=True, exist_ok=True)
                data = json.dumps(dict(parent_revision=None, saved_at='PSEUDO_GT', review=review), ensure_ascii=False, sort_keys=True).encode() + b'\n'
                h = hashlib.sha256(data).hexdigest(); (d/'revisions'/f'{h}.json').write_bytes(data); (d/'head.json').write_text(json.dumps(dict(revision=h)))
                meta['groups'][g] = dict(decision='include', condition='external_grappling' if name.startswith('grap') else 'external_mma',
                                         attire='unknown', activity='live', camera='fixed_or_steady', flag_background_people=False,
                                         flag_referee=False, flag_text_overlay=False, flag_handheld=False)
                print(dict(group=g, frames=len(images), range_bytes=used + remote.transferred), flush=True)
        used += remote.transferred
    old = {'schema': 'group-meta-h82', 'groups': {}}
    for d in sorted(PACKETS.iterdir()):          # rebuild from every finished packet (resumable runs)
        if not (d/'manifest.json').exists(): continue
        old['groups'][d.name] = dict(decision='include', condition='external_grappling' if d.name.startswith('HGR') else 'external_mma',
                                     attire='unknown', activity='live', camera='fixed_or_steady', flag_background_people=False,
                                     flag_referee=False, flag_text_overlay=False, flag_handheld=False)
    META.parent.mkdir(parents=True, exist_ok=True); META.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding='utf-8')
    print(dict(groups=len(old['groups']), total_range_bytes=used))


def infer_onnx():
    """RTMO-L / RTMO->DWPose (reuse eval_infer_v77.rtmo_family) and RTMO->RTMW (same rule as v76 drafts)."""
    import eval_infer_v77 as e
    e.KEY = PACKETS.parent; e.OUT = PRED
    e.rtmo_family()
    import cv2, numpy as np, onnxruntime as ort
    from environment_pose_probe import verify_vendor
    from rtmo_probe import VENDOR_COMMIT
    from wholebody_rotation_probe import MODEL_HASH
    vendor = e.BASE/'vendor/rtmlib'; verify_vendor(vendor, VENDOR_COMMIT); sys.path.insert(0, str(vendor))
    from rtmlib import RTMPose
    m = e.BASE/'models/rtmw_dw_x_l_384x288/end2end.onnx'
    if e.sha(m) != MODEL_HASH: raise ValueError('RTMW hash mismatch')
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 6; opt.log_severity_level = 3
    pose = RTMPose(str(m), model_input_size=(288, 384), to_openpose=False, backend='onnxruntime', device='cpu')
    pose.session = ort.InferenceSession(str(m), sess_options=opt, providers=['CPUExecutionProvider'])
    for g in e.groups():
        if (PRED/'rtmo_rtmw'/(g+'.json')).exists(): continue
        boxes_doc = json.loads((PRED/'rtmo_l'/(g+'.json')).read_text(encoding='utf-8'))
        rows = []
        for (im, p), src in zip(e.frames(g), boxes_doc['frames']):
            bgr = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR); people = []
            if src['people']:
                boxes = [q['box_xyxy'] for q in src['people']]
                xy, sc = pose(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bboxes=boxes)
                people = [e.person(b, q['detector_score'], x, s, 'wholebody133') for b, q, x, s in zip(boxes, src['people'], xy, sc)]
            rows.append(dict(source_frame_index=im['source_frame_index'], image_sha256=im['sha256'], people=people))
        e.save('rtmo_rtmw', g, rows, dict(model_sha256=dict(rtmw=MODEL_HASH), rule='RTMO-L boxes (from rtmo_l file) -> RTMW-x'))
        print(dict(rtmw=g), flush=True)


def infer(model):
    if model == 'yolo':
        import eval_infer_v77 as e; e.KEY = PACKETS.parent; e.OUT = PRED; e.yolo(); return
    mod = {'pmpose': 'eval_infer_v80', 'vitpose': 'eval_infer_v80_vitpose', 'bmp': 'eval_infer_v80_bmp'}[model]
    m = __import__(mod)
    m.PACKETS = PACKETS
    if hasattr(m, 'BOXES'): m.BOXES = PRED/'rtmo_l'
    m.OUT = PRED/{'pmpose': 'pmpose_s', 'vitpose': 'vitpose_b', 'bmp': 'bmp_v2'}[model]
    m.main(0) if model == 'bmp' else m.main()


def evaluate():
    import eval_v78 as e8, eval_v79 as e9
    meta = json.loads(META.read_text(encoding='utf-8'))['groups']
    ann = e8.load_slot(ANN, 1)
    models = ['rtmo_rtmw', 'rtmo_l', 'rtmo_dwpose', 'yolo11x_pose', 'vitpose_b', 'pmpose_s', 'bmp_v2']
    res = None
    for mdl in models:
        r = e9.run(ann, PRED, meta, [mdl], synthetic=False)
        if res is None: res = r
        else: res['models'].update(r['models']); res['knee_angle_2d'].update(r['knee_angle_2d'])
    res['note'] = 'EXTERNAL PSEUDO-GT (Harmony4D test, publisher SMPL 2D from multi-view fits); occlusion levels unknown; SMPL hips != COCO hips'
    out = ROOT/'data/derived/two_athlete/harmony_external_v82/results'; out.mkdir(parents=True, exist_ok=True)
    (out/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (out/'results.md').write_text('# Harmony4D 외부 평가 (공개 의사 정답, 사람 주석 아님)\n\n' + e9.report(res), encoding='utf-8')
    print(e9.report(res))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('action'); a.add_argument('--model')
    x = a.parse_args()
    {'index': index, 'extract': extract, 'infer_onnx': infer_onnx, 'eval': evaluate}.get(x.action, lambda: infer(x.model))()
