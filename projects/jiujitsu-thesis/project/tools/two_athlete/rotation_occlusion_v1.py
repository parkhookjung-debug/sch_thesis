"""Bounded RGB augmentation and last-HRNet-module adaptation experiment."""
import argparse
import copy
import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

import contact_feature_v2 as prior
from ai_owner_data import flip_region_xy, mark_ranking, partial_maps
from ai_owner_model import OwnerHead, grouped, sidefree_loss, candidate_peaks, KINDS
from ai_owner_train import merged, comparison
from bjj_head_train import save_state, fingerprint
from buctd_core import prepare_inputs
from buctd_domain import seed, verify, register
from buctd_domain_data import training_pixels, letterbox
from recovery_probe import atomic_json, digest, read

ARMS = ('head_clean', 'module_clean', 'module_augmented')
SETTINGS = dict(seed=10031, steps=80, checkpoint_steps=[20, 40, 80],
    head_lr=1e-4, module_lr=1e-5, grad_clip=1.,
    scope='all Conv2d parameters in stage4[-1]; previous stages and all BN frozen',
    angles_deg=[-25., 25., -90., 90.], augmentation='expanded RGB rotation plus procedural rectangular occlusion',
    augmented_arm_schedule='same base input order; odd zero-based steps use augmented RGB',
    hidden_labels='dropped; no hidden-point target or teacher anchor in occluder region',
    independent_accuracy=None, automatic_deployment=False)


def array_sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def transform_xy(xy, matrix):
    xy = np.asarray(xy, dtype=float)
    if xy.shape[-1] != 2 or matrix.shape != (2, 3) or not np.isfinite(xy).all():
        raise ValueError('Invalid affine points')
    return xy @ matrix[:, :2].T + matrix[:, 2]


def overlaps_rect(xy, radius, rect):
    x, y = xy
    return x + radius >= rect[0] and x - radius < rect[2] and y + radius >= rect[1] and y - radius < rect[3]


def rotate_canvas(rgb, angle):
    if rgb.shape != (360, 640, 3) or rgb.dtype != np.uint8 or not np.isfinite(angle):
        raise ValueError('Expected finite angle and 640x360 RGB')
    h, w = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), float(angle), 1.)
    c, s = abs(matrix[0, 0]), abs(matrix[0, 1])
    nw, nh = math.ceil(w*c+h*s), math.ceil(h*c+w*s)
    matrix[:, 2] += np.array([(nw-w)/2, (nh-h)/2])
    rotated = cv2.warpAffine(rgb, matrix, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    output, factor, offset = letterbox(rotated)
    matrix = matrix * factor[:, None]
    matrix[:, 2] += .5*factor-.5+offset
    return output, matrix


def augmented_pixels(rgb, boxes, upper_xy, valid, points, index):
    """Transform only licensed weak training pixels; omit covered weak labels."""
    valid = np.asarray(valid, bool).copy()
    if valid.shape != (2, 17) or valid[:, 11:].any() or not points:
        raise ValueError('Upper-only prompts and visible weak points required')
    angle = SETTINGS['angles_deg'][index % len(SETTINGS['angles_deg'])]
    output, matrix = rotate_canvas(rgb, angle)
    xy = transform_xy(upper_xy, matrix)
    box = np.asarray(boxes, float)[0]
    corners = transform_xy(np.array([[box[0], box[1]], [box[2], box[1]],
        [box[2], box[3]], [box[0], box[3]]]), matrix)
    union = np.r_[corners.min(0), corners.max(0)]
    union[[0, 2]] = union[[0, 2]].clip(0, 639)
    union[[1, 3]] = union[[1, 3]].clip(0, 359)
    scale = float(np.linalg.norm(matrix[0, :2]))
    transformed = []
    for owner, kind, x, y, radius in points:
        q = transform_xy(np.array([x, y]), matrix)
        transformed.append([owner, kind, float(q[0]), float(q[1]), float(radius*scale)])
    chosen = transformed[(index//2) % len(transformed)]
    half = max(10., chosen[4]+6.)
    rect = [max(0, int(chosen[2]-half)), max(0, int(chosen[3]-half)),
        min(640, int(chosen[2]+half)+1), min(360, int(chosen[3]+half)+1)]
    retained, dropped = [], []
    for p in transformed:
        if not (0 <= p[2] < 640 and 0 <= p[3] < 360):
            dropped.append(dict(point=p, reason='outside'))
        elif overlaps_rect(p[2:4], p[4], rect):
            dropped.append(dict(point=p, reason='synthetically_occluded'))
        else:
            retained.append(p)
    # Do not create an empty or invented supervised example to force augmentation.
    occluded = bool(retained)
    if not occluded:
        retained = [p for p in transformed if 0 <= p[2] < 640 and 0 <= p[3] < 360]
        dropped = [d for d in dropped if d['reason'] == 'outside']
        rect = None
    covered_upper = []
    valid &= (xy[:, :, 0] >= 0) & (xy[:, :, 0] < 640) & (xy[:, :, 1] >= 0) & (xy[:, :, 1] < 360)
    if rect is not None:
        output[rect[1]:rect[3], rect[0]:rect[2]] = np.array([80, 110, 100], np.uint8)
        for owner, joint in np.argwhere(valid):
            if overlaps_rect(xy[owner, joint], 3., rect):
                valid[owner, joint] = False
                covered_upper.append([int(owner), int(joint)])
    if min(valid.sum(1)) < 2 or not retained:
        raise ValueError('Augmentation leaves insufficient upper prompts or weak targets')
    return output, np.stack([union, union]), xy, valid, retained, dict(
        angle_deg=angle, affine=matrix.tolist(), occluder_xyxy=rect,
        dropped_regions=dropped, covered_upper_prompts=covered_upper,
        original_regions=len(points), retained_regions=len(retained),
        rotation_is_camera_simulation=False, new_real_frames=0)


def maps_for_points(points, inputs, api):
    rows = []
    for owner, kind, x, y, radius in points:
        tr = api[2].get_affine_transform(inputs[1][owner], inputs[2][owner], 0, [288, 384])
        q = api[2].affine_transform(np.array([x, y]), tr)/4.
        if not (0 <= q[0] <= 71 and 0 <= q[1] <= 95):
            raise ValueError('Transformed annotation outside heatmap')
        rows.append(dict(owner=owner, kind=KINDS[kind], heatmap_xy=torch.tensor(q, dtype=torch.float32),
            ranking_eligible=False, side='unknown', AI_marker_radius_px=radius))
    mark_ranking(rows)
    targets, mask = partial_maps(rows)
    return dict(points=rows, targets=targets, mask=mask, independent_ground_truth=False)


def anchor_keep(rect, inputs, api):
    keep = torch.ones(2, 2, 96, 72)
    if rect is None:
        return keep
    for owner in range(2):
        tr = api[2].get_affine_transform(inputs[1][owner], inputs[2][owner], 0, [288, 384])
        corners = np.array([[rect[0], rect[1]], [rect[2], rect[1]],
            [rect[2], rect[3]], [rect[0], rect[3]]])
        hm = np.array([api[2].affine_transform(q, tr)/4 for q in corners])
        low = np.floor(hm.min(0)-6).astype(int)
        high = np.ceil(hm.max(0)+6).astype(int)
        x0, y0 = np.maximum(low, 0); x1, y1 = np.minimum(high+1, [72, 96])
        if x1 > x0 and y1 > y0:
            keep[owner, :, y0:y1, x0:x1] = 0
    return keep


def contract(a):
    base, *rest = prior.source_contract(a)
    cache = verify(a.cache/'cache', base)
    if cache['status'] != 'complete' or len(cache['completed']) != 40:
        raise ValueError('Prior conditioned cache must be complete')
    sources = read(Path(__file__).with_name('instructional_sources_v1.json'))
    if any(s['downloaded'] or s['used_for_training'] for s in sources['instructional_candidates']):
        raise ValueError('No verified instructional footage authorized in this experiment')
    provenance = dict(settings=SETTINGS, base_contract=base,
        old_cache_sha256=digest(a.cache/'cache/progress.json'),
        old_prepared_sha256=digest(a.cache/'prepared.json'),
        new_code_sha256=digest(Path(__file__)),
        sources_sha256=digest(Path(__file__).with_name('instructional_sources_v1.json')),
        packages={name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'opencv-python')},
        weak_origin='AI approximate visible regions, not human ground truth',
        local_only=True, independent_accuracy=None)
    return provenance, rest


def reconstruct(a, row, rest):
    intake, labels, _, pairs, _ = rest
    image_id = row['image_id']
    new = {r['image']: (r, f) for r, f in zip(intake['rows'], labels['frames'])}
    if image_id in new:
        r, label = new[image_id]
        rgb, boxes, xy, valid, shape = prior.new_pixels(a, r, label, row['flip'])
    else:
        pair = next(p for p in pairs if p['image_id'] == image_id)
        label = next(f for f in read(a.previous/'labels_snapshot.json')['frames'] if f['image_id'] == image_id)
        rgb, boxes, xy, _, valid = training_pixels(pair, row['flip'])
        shape = (pair['rows'][0]['height'], pair['rows'][0]['width'])
    points = copy.deepcopy(label['points'])
    if row['flip']:
        for point in points:
            point[2:4] = flip_region_xy(point[2:4], shape).tolist()
    return rgb, boxes, xy, valid, points


def prepare(a):
    provenance, rest = contract(a)
    folder = a.output/'cache'; folder.mkdir(parents=True, exist_ok=True)
    if (folder/'progress.json').exists():
        cp = verify(folder, provenance)
        if cp['status'] == 'complete':
            print('Augmented cache verified: zero new full-model calls'); return
    else:
        cp = dict(provenance=provenance, status='in_progress', files={}, completed=[], actual_full_model_forwards=0)
        atomic_json(folder/'progress.json', cp)
    api, model = prior.load_official(a)
    original = read(a.cache/'prepared.json')['train_files']
    metadata = []
    for index, name in enumerate(original):
        key = f'aug_{index:03d}.pt'
        if key in cp['completed']:
            metadata.append(torch.load(folder/key, weights_only=True)['augmentation']); continue
        row = torch.load(a.cache/'cache'/name, weights_only=True)
        rgb, boxes, xy, valid, points = reconstruct(a, row, rest)
        clean = prepare_inputs(rgb, boxes, xy, valid, api, 'prenet')
        if [array_sha(v) for v in clean[0]] != row['input_sha256']:
            raise ValueError('Original RGB and upper prompts no longer reproduce')
        rgb, boxes, xy, valid, points, meta = augmented_pixels(rgb, boxes, xy, valid, points, index)
        inputs = prepare_inputs(rgb, boxes, xy, valid, api, 'prenet')
        entry = maps_for_points(points, inputs, api)
        entry.update(prior.capture(model, inputs[0])); cp['actual_full_model_forwards'] += 1
        entry.update(role='licensed_AI_weak_train', weak_train_only=True, upper_only=True,
            image_id=row['image_id'], flip=row['flip'], base_index=index,
            input_sha256=[array_sha(v) for v in inputs[0]], rgb_sha256=array_sha(rgb),
            centers=torch.tensor(inputs[1]), scales=torch.tensor(inputs[2]),
            upper_valid=torch.tensor(valid), teacher_grouped=grouped(entry['teacher']),
            anchor_keep=anchor_keep(meta['occluder_xyxy'], inputs, api), augmentation=meta)
        save_state(folder/key, entry); cp['completed'].append(key); register(folder, cp, [key])
        metadata.append(meta)
        if index in (0, 6, 12, 20, 26):
            im = Image.fromarray(rgb); draw = ImageDraw.Draw(im)
            for owner, kind, x, y, radius in points:
                color = '#007d91' if owner == 0 else '#c45500'
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=2)
                draw.text((x+radius, y), f'{owner}:{kind}', fill=color, stroke_width=1, stroke_fill='white')
            im.save(a.output/f'aug_example_{index:03d}.jpg', quality=95)
        print('RGB cached', key, 'visible regions', len(points), flush=True)
    cp['status'] = 'complete'; atomic_json(folder/'progress.json', cp)
    atomic_json(a.output/'prepared.json', dict(contract=provenance, training_frames=14,
        clean_inputs=original, augmented_inputs=[f'aug_{i:03d}.pt' for i in range(len(original))],
        clean_AI_regions=108, augmented_AI_regions=sum(x['retained_regions'] for x in metadata),
        dropped_regions=sum(len(x['dropped_regions']) for x in metadata),
        actual_full_model_forwards=cp['actual_full_model_forwards'], new_real_frames=0,
        new_verified_athlete_groups=0, instructional_videos_trained=0,
        external_development_indices=prior.SETTINGS['external_indices']))


class ModuleHead(torch.nn.Module):
    def __init__(self, module, base, adapt):
        super().__init__()
        self.module = copy.deepcopy(module); self.head = OwnerHead(base)
        for p in self.module.parameters():
            p.requires_grad_(False)
        if adapt:
            for layer in self.module.modules():
                if isinstance(layer, torch.nn.Conv2d):
                    for p in layer.parameters():
                        p.requires_grad_(True)
        self.eval()

    def forward(self, row, adapt):
        features = self.module([x.cuda() for x in row['branches']])[0] if adapt else row['features'].cuda()
        return self.head(features)

    def learned_state(self):
        return dict(module=self.module.state_dict(), head=self.head.state_dict())

    def restore(self, state):
        self.module.load_state_dict(state['module'], strict=True)
        self.head.load_state_dict(state['head'], strict=True)


def component(a, arm):
    seed()
    options = copy.copy(a); options.output = a.cache
    old, api = prior.component(options, 'head_only')
    model = ModuleHead(old.module, old.head.base, arm != 'head_clean').cuda().eval()
    return model, api


def schedule(n):
    order = []; rng = random.Random(SETTINGS['seed'])
    while len(order) < SETTINGS['steps']:
        part = list(range(n)); rng.shuffle(part); order.extend(part)
    return order[:SETTINGS['steps']]


def training_row(a, doc, index, augmented):
    path = a.output/'cache'/doc['augmented_inputs'][index] if augmented else a.cache/'cache'/doc['clean_inputs'][index]
    return torch.load(path, weights_only=True)


def train_loss(pred, row):
    loss, parts = sidefree_loss(pred, row, True)
    if 'anchor_keep' in row:
        outside = (1-row['mask'].amax(0, keepdim=True).expand_as(row['mask'])) * row['anchor_keep'].cuda()
        anchor = ((pred-row['teacher_grouped']).square()*outside).sum()/outside.sum().clamp_min(1)
        old_outside = 1-row['mask'].amax(0, keepdim=True).expand_as(row['mask'])
        old_anchor = ((pred-row['teacher_grouped']).square()*old_outside).sum()/old_outside.sum().clamp_min(1)
        loss = loss + .1*(anchor-old_anchor)
        parts['teacher_anchor'] = float(anchor.detach())
    return loss, parts


def optimizer(model, arm):
    groups = [dict(params=model.head.adapter.parameters(), lr=SETTINGS['head_lr'])]
    if arm != 'head_clean':
        groups.append(dict(params=[p for p in model.module.parameters() if p.requires_grad], lr=SETTINGS['module_lr']))
    return torch.optim.AdamW(groups, weight_decay=0.)


def update(model, opt, row, arm):
    opt.zero_grad(set_to_none=True)
    loss, parts = train_loss(model(row, arm != 'head_clean'), prior.gpu_row(row))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], SETTINGS['grad_clip'])
    if not torch.isfinite(loss) or not torch.isfinite(norm):
        raise ValueError('Nonfinite optimization')
    opt.step()
    return dict(loss=float(loss.detach()), gradient_norm=float(norm), **parts)


def train_provenance(a, provenance, arm):
    return dict(contract=provenance, cache_sha256=digest(a.output/'cache/progress.json'), arm=arm)


def train(a):
    provenance, _ = contract(a); verify(a.output/'cache', provenance)
    doc = read(a.output/'prepared.json'); folder = a.output/a.arm
    training = train_provenance(a, provenance, a.arm)
    if (folder/'progress.json').exists():
        cp = verify(folder, training)
        if cp['status'] == 'complete':
            print('Complete arm verified: zero updates'); return
    else:
        cp = dict(provenance=training, status='in_progress', step=0, files={})
        atomic_json(folder/'progress.json', cp)
    model, _ = component(a, a.arm); opt = optimizer(model, a.arm)
    frozen = prior.frozen_fingerprint(model)
    initial_head = fingerprint(model.head.state_dict()); initial_module = fingerprint(model.module.state_dict())
    history = []
    if cp['step']:
        saved = torch.load(folder/cp['state_file'], weights_only=True)
        model.restore(saved['learned']); opt.load_state_dict(saved['optimizer']); history = saved['history']
    limit = min(a.limit or SETTINGS['steps'], SETTINGS['steps'])
    order = schedule(len(doc['clean_inputs']))
    for step in range(cp['step'], limit):
        index = order[step]; augmented = a.arm == 'module_augmented' and step % 2 == 1
        row = training_row(a, doc, index, augmented)
        parts = update(model, opt, row, a.arm)
        history.append(dict(step=step+1, input_index=index, image_id=row['image_id'], augmented=augmented,
            regions=len(row['points']), **parts))
        if step+1 in SETTINGS['checkpoint_steps'] or step+1 == limit:
            if prior.frozen_fingerprint(model) != frozen:
                raise ValueError('Frozen parameters or BN statistics changed')
            name = f'state_{step+1:03d}.pt'
            save_state(folder/name, dict(learned=model.learned_state(), optimizer=opt.state_dict(),
                history=history, step=step+1, provenance=training))
            cp.update(step=step+1, state_file=name,
                status='complete' if step+1 == SETTINGS['steps'] else 'in_progress', frozen_fingerprint=frozen,
                initial_head_fingerprint=initial_head, final_head_fingerprint=fingerprint(model.head.state_dict()),
                initial_module_fingerprint=initial_module, final_module_fingerprint=fingerprint(model.module.state_dict()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                trainable_names=[n for n, p in model.named_parameters() if p.requires_grad])
            register(folder, cp, [name]); print(a.arm, step+1, parts, flush=True)


def loaded(a, arm, provenance):
    cp = verify(a.output/arm, train_provenance(a, provenance, arm))
    if cp['status'] != 'complete' or cp['step'] != SETTINGS['steps']:
        raise ValueError('Incomplete arm')
    model, api = component(a, arm)
    model.restore(torch.load(a.output/arm/cp['state_file'], weights_only=True)['learned'])
    return model, api


def report(a):
    provenance, rest = contract(a); verify(a.output/'cache', provenance)
    doc = read(a.output/'prepared.json'); packet = rest[-1]
    fit = {}; outputs = {i: {} for i in doc['external_development_indices']}
    for arm in ('frozen_grouped', *ARMS):
        model, api = loaded(a, arm, provenance) if arm in ARMS else component(a, 'head_clean')
        metrics = {'clean': [], 'augmented': []}
        with torch.no_grad():
            for augmented in (False, True):
                for index in range(len(doc['clean_inputs'])):
                    row = training_row(a, doc, index, augmented); r = prior.gpu_row(row)
                    prediction = row['teacher_grouped'].cuda() if arm == 'frozen_grouped' else model(row, arm != 'head_clean')
                    metrics['augmented' if augmented else 'clean'].append(train_loss(prediction, r)[1])
            for index in outputs:
                row = torch.load(a.cache/'cache'/f'eval_{index:03d}_0.pt', weights_only=True)
                flip = torch.load(a.cache/'cache'/f'eval_{index:03d}_1.pt', weights_only=True)
                maps = merged(row['teacher_grouped'], flip['teacher_grouped']) if arm == 'frozen_grouped' else merged(
                    model(row, arm != 'head_clean'), model(flip, arm != 'head_clean')).cpu()
                outputs[index][arm] = candidate_peaks(maps, row['centers'].numpy(), row['scales'].numpy(), api[2])
        fit[arm] = {role: {k: float(np.mean([m[k] for m in rows])) for k in (
            'partial_region_mse', 'teacher_anchor', 'weak_ownership_margin')} for role, rows in metrics.items()}
        del model; torch.cuda.empty_cache()
    for index, conditions in outputs.items():
        task = packet['tasks'][index]
        atomic_json(a.output/f'external_{index:03d}.json', dict(index=index, clip=task['clip'],
            frame=task['frame'], conditions=conditions, independent_accuracy=None,
            identity_verified=False, measurement_eligible=False, risk_warning=None))
        comparison(np.asarray(Image.open(task['image']).convert('RGB')), conditions).save(
            a.output/f'comparison_{index:03d}.jpg', quality=95)
    atomic_json(a.output/'summary.json', dict(settings=SETTINGS, training_fit_only=fit,
        training_frames=14, new_real_frames=0, new_verified_athlete_groups=0,
        instructional_videos_trained=0, clean_AI_regions=doc['clean_AI_regions'],
        augmented_AI_regions=doc['augmented_AI_regions'], dropped_augmented_regions=doc['dropped_regions'],
        main_optimizer_updates={arm: SETTINGS['steps'] for arm in ARMS},
        cache_full_model_forwards=doc['actual_full_model_forwards'], equal_updates_not_equal_compute=True,
        same_base_order_but_augmented_arm_has_fewer_visible_targets=True,
        external_development_frames=6, independent_accuracy=None,
        default_pipeline_changed=False, clinical_angles=None, risk_warning=None))
    files = [a.output/'summary.json', *a.output.glob('external_*.json'), *a.output.glob('comparison_*.jpg'),
        *a.output.glob('aug_example_*.jpg')]
    atomic_json(a.output/'report_manifest.json', dict(contract=provenance, files={p.name: digest(p) for p in files}))
    print(fit, flush=True)


def defaults():
    p = argparse.ArgumentParser(description=__doc__)
    d = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    p.add_argument('--stage', choices=('prepare', 'train', 'report'), required=True)
    p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    for name, sub in [('domain', 'buctd_domain_v2'), ('previous', 'ai_owner_v1'),
        ('source', 'two_only_refine_v1'), ('vendor', 'vendor/BUCTD'), ('runtime', 'runtime/buctd_v1'),
        ('models', 'models/buctd_v1'), ('intake', 'hard_contact_intake_v1'), ('cache', 'contact_feature_v2')]:
        p.add_argument('--'+name, type=Path, default=d/sub)
    p.add_argument('--labels', type=Path, default=Path(__file__).with_name('contact_feature_labels_v1.json'))
    p.add_argument('--output', type=Path, default=Path('output/rotation_occlusion_v1_verified'))
    p.add_argument('--arm', choices=ARMS, default='head_clean')
    p.add_argument('--limit', type=int)
    return p


if __name__ == '__main__':
    parser = defaults(); args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('Positive limit required')
    folder = args.output/args.arm if args.stage == 'train' else args.output
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder/'.running.lock'; fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY); os.close(fd)
    try:
        dict(prepare=prepare, train=train, report=report)[args.stage](args)
    finally:
        lock.unlink()
