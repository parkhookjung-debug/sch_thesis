"""Official BUCTD model/geometry adapter for a two-athlete development probe."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import site
import sys

import cv2
import numpy as np

COMMIT = 'dc635742f8fd7a44d9639f2d925e03559cbc3c70'
WEIGHTS = {
    'coam': ('COCO-BUCTD-CoAM-W48.pth', '78e38baf74ada0417a38f4f222de190c', 463284553),
    'prenet': ('COCO-BUCTD-preNet-W48.pth', '17b6323cae57357a1d34214d9f85532a', 255377021),
}
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
BASE_ARMS = ('rtmo_all', 'rtmo_upper', 'pmpose_all')
SETTINGS = dict(input_wh=[288, 384], heatmap_wh=[72, 96], box_padding=1.25,
    crop='same current detector box for all arms, unchanged through iterations',
    rtmo_threshold=.3, pmpose_presence_threshold=.5, upper_ids=list(range(11)),
    flip_test=True, shift_heatmap=True, post_process=True, max_iterations=3,
    condition_blur_kernel=[15, 15], condition_peak=255,
    condition_minus_one_index=True, no_future_frames=True,
    released_checkpoint_condition='colored three-channel rainbow joint image',
    independent_accuracy=None, training_updates=0, risk_warning=None)


def file_hash(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024*1024), b''):
            h.update(data)
    return h.hexdigest()


def verify_weight(path, arch):
    name, md5, size = WEIGHTS[arch]
    if path.name != name or path.stat().st_size != size or file_hash(path, 'md5') != md5:
        raise ValueError('Not the complete official Zenodo model')
    return file_hash(path)


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def vendor_api(vendor, runtime, arch):
    site.addsitedir(str(runtime))
    sys.path.insert(0, str(runtime))
    sys.path.insert(0, str(vendor/'lib'))
    defaults = module_from_file('buctd_official_defaults', vendor/'lib/config/default.py')
    cfg = defaults._C.clone()
    cfg.merge_from_file(str(vendor/'experiments/coco/hrnet/w48_384x288_adam_lr1e-3.yaml'))
    cfg.MODEL.CONDITIONAL_TOPDOWN = True
    cfg.MODEL.PRETRAINED = ''
    cfg.MODEL.INIT_WEIGHTS = False
    cfg.DATASET.COLORED = True
    cfg.DATASET.STACKED_CONDITION = False
    cfg.MODEL.EXTRA.USE_PRE_NET = arch == 'prenet'
    cfg.MODEL.EXTRA.USE_ATTENTION = arch == 'coam'
    cfg.MODEL.ATT_MODULES = [False, True, False, False]
    cfg.MODEL.ATT_CHANNEL_ONLY = False
    cfg.MODEL.ATTENTION_HEADS = 1
    cfg.MODEL.NAME = 'pose_hrnet_coam' if arch == 'coam' else 'pose_hrnet'
    cfg.freeze()
    from utils import transforms
    from core.inference import get_final_preds
    import matplotlib.pyplot as plt
    # Execute only inspected official geometry/prompt methods, not dataset loaders
    # that require unrelated training synthesis and COCO/CrowdPose native APIs.
    source = vendor/'lib/dataset/JointsDataset.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JointsDataset')
    names = {'generate_heatmap', 'get_colors_from_cmap', 'get_stacked_condition',
             'get_condition_image_colored', '_xywh2cs'}
    selected = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in selected} != names:
        raise ValueError('Changed vendor prompt methods')
    subset = ast.Module(body=selected, type_ignores=[])
    namespace = {'np':np, 'cv2':cv2, 'plt':plt}
    exec(compile(subset, str(source), 'exec'), namespace)
    helper = type('OfficialPromptMethods', (), {n:namespace[n] for n in names})()
    helper.aspect_ratio, helper.pixel_std, helper.scale_thre = 288/384, 200, 1.25
    helper.flip_pairs, helper.image_size = FLIP_PAIRS, np.asarray([288, 384])
    helper.kpt_colors = helper.get_colors_from_cmap('rainbow', 17)
    model_module = module_from_file('buctd_official_'+arch, vendor/'lib/models'/(cfg.MODEL.NAME+'.py'))
    return cfg, helper, transforms, get_final_preds, model_module


def condition_points(task, arm, pmpose):
    if arm not in BASE_ARMS:
        raise ValueError('Unknown condition source')
    points, valid = [], []
    for r, slot in enumerate(task['slots']):
        if arm == 'pmpose_all':
            xy = np.asarray(pmpose['xy'][r], float)[:17]
            score = np.asarray(pmpose['fields']['keypoints_probs'][r], float)[:17]
            threshold = .5
        else:
            xy = np.asarray(slot['current_rtmo']['xy'], float)
            score = np.asarray(slot['current_rtmo']['scores'], float)
            threshold = .3
        if xy.shape != (17, 2) or score.shape != (17,) or not np.isfinite(xy).all() or not np.isfinite(score).all():
            raise ValueError('Invalid current pose condition')
        use = (score >= threshold) & (xy[:,0] >= 0) & (xy[:,0] < 640) & (xy[:,1] >= 0) & (xy[:,1] < 360)
        if arm == 'rtmo_upper':
            use[11:] = False
        points.append(xy)
        valid.append(use)
    return np.asarray(points), np.asarray(valid)


def prepare_inputs(rgb, boxes, xy, valid, api, arch):
    _, helper, transforms, _, _ = api
    if rgb.shape != (360, 640, 3) or np.asarray(boxes).shape != (2,4) or xy.shape != (2,17,2) or valid.shape != (2,17):
        raise ValueError('Invalid paired crop input')
    if not np.isfinite(xy).all() or not np.isfinite(boxes).all():
        raise ValueError('Nonfinite crop input')
    tensors, centers, scales, cropped_points, visibility, crops = [], [], [], [], [], []
    for r, b in enumerate(boxes):
        x, y, x1, y1 = b
        if x1 <= x or y1 <= y:
            raise ValueError('Empty crop box')
        c, s = helper._xywh2cs(x, y, x1-x, y1-y)
        trans = transforms.get_affine_transform(c, s, 0, [288,384])
        crop = cv2.warpAffine(rgb, trans, (288,384), flags=cv2.INTER_LINEAR)
        kpts = np.zeros((17,3), np.float32)
        vis = np.zeros((17,3), np.float32)
        for j in np.flatnonzero(valid[r]):
            kpts[j,:2] = transforms.affine_transform(xy[r,j], trans)
            kpts[j,2], vis[j] = 1., 1.
        hm = helper.get_condition_image_colored(kpts, (384,288,3), helper.kpt_colors, crop)
        norm = (crop.astype(np.float32)/255-[.485,.456,.406])/[.229,.224,.225]
        tensor = np.concatenate([norm.transpose(2,0,1), hm.transpose(2,0,1)]).astype(np.float32)
        if tensor.shape != (6,384,288) or not np.isfinite(tensor).all():
            raise ValueError('Invalid RGB/condition tensor')
        tensors.append(tensor)
        centers.append(c)
        scales.append(s)
        cropped_points.append(kpts)
        visibility.append(vis)
        crops.append(crop)
    return np.stack(tensors), np.asarray(centers), np.asarray(scales), np.asarray(cropped_points), np.asarray(visibility), np.stack(crops)


def infer(model, inputs, api):
    import torch
    cfg, helper, transforms, decoder, _ = api
    tensors, centers, scales, kpts, visibility, _ = inputs
    x = torch.from_numpy(tensors).cuda()
    torch.cuda.synchronize()
    import time
    started = time.perf_counter()
    with torch.inference_mode():
        heatmap = model(x)
        cond = transforms.flip_hm(x[:,3:], helper, torch.from_numpy(kpts), torch.from_numpy(visibility)).cuda()
        flipped = model(torch.cat([x[:,:3].flip(3), cond], dim=1))
        flipped = torch.from_numpy(transforms.flip_back(flipped.cpu().numpy(), FLIP_PAIRS).copy()).cuda()
        flipped[:,:,:,1:] = flipped.clone()[:,:,:,0:-1]
        heatmap = ((heatmap+flipped)*.5).cpu().numpy()
    torch.cuda.synchronize()
    seconds = time.perf_counter()-started
    if heatmap.shape != (2,17,96,72) or not np.isfinite(heatmap).all():
        raise ValueError('Invalid official model heatmaps')
    xy, scores = decoder(cfg, heatmap, centers, scales)
    if xy.shape != (2,17,2) or not np.isfinite(xy).all() or not np.isfinite(scores).all():
        raise ValueError('Invalid decoded pose')
    return dict(xy=xy.tolist(), heatmap_peak=scores[...,0].tolist(),
        heatmap_peak_is_probability=False, model_seconds=seconds, model_forwards=2,
        input_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in tensors],
        identity_verified=False, measurement_eligible=False, independent_accuracy=None,
        risk_warning=None)
