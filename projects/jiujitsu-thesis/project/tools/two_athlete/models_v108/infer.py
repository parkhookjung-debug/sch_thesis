"""v108 extra-model inference (plan docs/models_plan_v108.md, fixed before scoring). Public weights, no tuning.
Conditions:  det = the exact RTMO-L boxes PMPose-S/ViTPose-B received (v99_38g inference files)
             gt  = annotated body boxes (identifiable athletes), checked equal to the rtmw_gtbox input boxes
Usage:  .venv-maskpose  infer.py pmpose {s,l,h} {det,gt}      (CPU; torch 2.1 CPU build)
        .venv-vitpose   infer.py vitpose {b,plus_h} {det,gt}  (GPU if available)
Output: data/derived/two_athlete/models_v108/inference/<model>[_gtbox]/<group>.json (same layout as eval-inference-v80);
existing results are never touched. G81+ are refused."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
ROOT = HERE.parent.parent.parent
D = ROOT/'data/derived/two_athlete'
B = D/'eval_v98_merged/v99_38g'
OUT = D/'models_v108/inference'
PACKETS = [D/'eval_keyframes_v79/packets', D/'holdout_v96/packets']
M = D/'models'
LOWER = dict(left_hip=11, right_hip=12, left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)
PM = {'s': (M/'PMPose-s-1.0.0.pth', '7255986ab80a4e2c7b60f135fd4b0ffb9438991f21ac1c23a7c54cd1ecf79bee'),
      'l': (M/'v108/PMPose-l-1.0.0.pth', '931b2f14486c199feee57714d6ab7e162fb904495050efa4d2142306395dc250'),
      'h': (M/'v108/PMPose-h-1.0.0.pth', 'ca3e5577839e5ce22390d1d6409241f61526346c80086d3ee1990b503dd93635')}
VP = {'b': ('usyd-community/vitpose-base-simple', 'a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45', M/'vitpose_base_simple', None),
      'plus_h': ('usyd-community/vitpose-plus-huge', '9f36d7aec1800d23e97f10c2e74393aee92aa53f', M/'v108/vitpose_plus_huge',
                 '0ecb49f1ab0b18cc2f18446b8100442cec88bd99dd53779ad5a7f8c71aa08506')}
FIELDS = ('keypoint_scores', 'keypoints_probs', 'keypoints_visible', 'keypoints_oks', 'keypoints_conf')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def temps():
    try:
        g = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader'], capture_output=True, text=True, timeout=10).stdout.strip()
        return int(g.splitlines()[0]) if g else None
    except Exception: return None


def guard():
    t = temps()
    if t is not None and t > 90: raise SystemExit(f'GPU {t}C > 90C: stopped (finished groups are saved)')
    return t


def groups():
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    assert not any(g in {f'G{i}' for i in range(81, 200)} for g in meta), 'G81+ must not be used'
    return sorted(meta)


def packet(g):
    for root in PACKETS:
        if (root/g/'manifest.json').exists(): return root/g
    raise FileNotFoundError(g)


def boxes_for(g, cond):
    """{frame_index: [(box_xyxy, detector_score), ...]} for frames of the stored PMPose-S file (same frames as all models)."""
    ref = json.loads((B/'inference/pmpose_s'/f'{g}.json').read_text(encoding='utf-8'))
    rt = {f['source_frame_index']: f for f in json.loads((B/'inference/rtmo_l'/f'{g}.json').read_text(encoding='utf-8'))['frames']}
    out, shas = {}, {}
    if cond == 'det':
        for f in ref['frames']:
            bx = [(p['box_xyxy'], p['detector_score']) for p in f['people']]
            assert [b for b, _ in bx] == [p['box_xyxy'] for p in rt[f['source_frame_index']]['people']], 'RTMO-L box mismatch'
            out[f['source_frame_index']] = bx; shas[f['source_frame_index']] = f['image_sha256']
        return out, shas
    import eval_v78 as e8
    ann = e8.load_slot(B/'annotations', 1)[g]
    gtref = {f['source_frame_index']: f for f in json.loads((B/'inference/rtmw_gtbox'/f'{g}.json').read_text(encoding='utf-8'))['frames']}
    for f in ann['frames']:
        if f['review_status'] != 'complete': continue
        bx = [(a['body_box'], 1.0) for a in f['athletes'] if a['identity_visibility'] == 'identifiable' and a['body_box']]
        i = f['source_frame_index']
        if i in gtref:
            ref_b = [p['box_xyxy'] for p in gtref[i]['people']]
            assert np.allclose(np.array([b for b, _ in bx], float).reshape(-1, 4), np.array(ref_b, float).reshape(-1, 4)), f'GT box mismatch {g} {i}'
        out[i] = bx
    return out, shas


def person(box, ds, xy, sc, layout, extra=None):
    d = dict(box_xyxy=[float(v) for v in box], detector_score=float(ds), keypoint_layout=layout, xy=np.asarray(xy).tolist(),
             scores=[float(v) for v in sc], lower={n: dict(xy=[float(xy[j][0]), float(xy[j][1])], score=float(sc[j])) for n, j in LOWER.items()})
    if extra: d.update(extra)
    return d


def run(name, cond, infer_frame, meta_extra):
    tag = name + ('_gtbox' if cond == 'gt' else ''); od = OUT/tag; od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for g in groups():
        target = od/f'{g}.json'
        if target.exists(): continue
        pk = packet(g); man = {im['source_frame_index']: im for im in json.loads((pk/'manifest.json').read_text(encoding='utf-8'))['images']}
        bxs, shas = boxes_for(g, cond); rows = []
        for i in sorted(bxs):
            im = man[i]
            if i in shas and shas[i] != im['sha256']: raise ValueError('Keyframe hash mismatch')
            people = infer_frame(pk/'frames'/f'{i:05d}.png', bxs[i]) if bxs[i] else []
            rows.append(dict(source_frame_index=i, image_sha256=im['sha256'], people=people))
        doc = dict(schema='eval-inference-v108', model=tag, source_group=g, frames=rows, not_ground_truth=True, tuning=False,
                   gt_boxes_used=cond == 'gt', masks_used=False, plan='docs/models_plan_v108.md', **meta_extra)
        tmp = target.with_suffix('.tmp'); tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding='utf-8'); tmp.replace(target)
        print(dict(model=tag, group=g, frames=len(rows), sec=round(time.time() - t0), gpu_c=guard()), flush=True)


def pmpose(size, cond):
    import cv2
    import torch
    from mmengine.config import Config
    vendor = D/'vendor/BBoxMaskPose'; sys.path.insert(0, str(vendor.resolve()))
    from mmpose.apis import init_model, inference_topdown
    path, h = PM[size]
    if sha(path) != h: raise ValueError('Untrusted model: checkpoint hash mismatch')
    cfg = Config.fromfile(vendor/f'mmpose/configs/ProbMaskPose/PMPose-{size}-1.0.0.py')
    metaf = vendor/'mmpose/configs/_base_/datasets/merged_COCO_AIC_MPII_mergable.py'
    for n in ('train_dataloader', 'val_dataloader', 'test_dataloader'): cfg[n].dataset.metainfo = {'from_file': str(metaf.resolve())}
    model = init_model(cfg, checkpoint=None, device='cpu')
    w = torch.load(path, map_location='cpu', weights_only=False)   # hash-verified official checkpoint (as PMPose-S)
    model.load_state_dict(w['state_dict'], strict=True)
    assert type(model.head).__name__ == 'MultiHead' and model.dataset_meta['num_keypoints'] == 23
    for n, j in LOWER.items(): assert model.dataset_meta['keypoint_id2name'][j] == n
    model.cfg.test_dataloader.dataset.pipeline = [p for p in model.cfg.test_dataloader.dataset.pipeline if p['type'] != 'MaskBackground']
    torch.set_num_threads(8)

    def frame(img_path, bx):
        bgr = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)
        boxes = np.array([b for b, _ in bx], np.float32).reshape(-1, 4)
        preds = inference_topdown(model, bgr, bboxes=boxes, masks=None); out = []
        for (b, ds), pr in zip(bx, preds):
            inst = pr.pred_instances; xy = np.asarray(inst.keypoints[0]); vals = {f: np.asarray(getattr(inst, f))[0] for f in FIELDS}
            if xy.shape != (23, 2) or not np.isfinite(xy).all(): raise ValueError('Invalid PMPose output')
            out.append(person(b, ds, xy, vals['keypoint_scores'], 'body23', dict(probs={f: [float(v) for v in vals[f]] for f in FIELDS})))
        return out
    run(f'pmpose_{size}', cond, frame, dict(model_sha256=h, device='cpu', rule=f'PMPose-{size.upper()} body23, no masks (MaskBackground removed); scores=keypoint_scores'))


def vitpose(name, cond):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, VitPoseForPoseEstimation
    repo, rev, local, h = VP[name]
    if h is not None and sha(local/'model.safetensors') != h: raise ValueError('checkpoint hash mismatch')
    if name == 'b':
        from huggingface_hub import snapshot_download
        snapshot_download(repo, revision=rev, local_dir=str(local))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    proc = AutoProcessor.from_pretrained(local); model = VitPoseForPoseEstimation.from_pretrained(local).to(dev).eval()

    def frame(img_path, bx):
        image = Image.open(img_path).convert('RGB')
        xyxy = np.array([b for b, _ in bx], np.float32).reshape(-1, 4); xywh = xyxy.copy(); xywh[:, 2:] -= xywh[:, :2]
        inputs = proc(image, boxes=[xywh], return_tensors='pt').to(dev)
        kw = {}
        if name == 'plus_h': kw['dataset_index'] = torch.zeros(len(xywh), dtype=torch.long, device=dev)   # 0 = COCO head (ViTPose++)
        with torch.no_grad(): outputs = model(**inputs, **kw)
        res = proc.post_process_pose_estimation(outputs, boxes=[xywh])[0]
        return [person(b, ds, r['keypoints'].cpu().numpy(), r['scores'].cpu().numpy(), 'coco17') for (b, ds), r in zip(bx, res)]
    run('vitpose_b' if name == 'b' else 'vitpose_plus_h', cond, frame,
        dict(hf_repo=repo, hf_revision=rev, model_sha256=h, device=dev, rule=f'ViTPose {name} HF transformers COCO-17' + (', dataset_index 0' if name == 'plus_h' else '')))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    kind, size, cond = sys.argv[1:4]; assert cond in ('det', 'gt')
    {'pmpose': pmpose, 'vitpose': vitpose}[kind](size, cond)
