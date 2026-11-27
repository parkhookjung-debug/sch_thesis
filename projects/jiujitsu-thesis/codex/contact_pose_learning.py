"""Bounded mask-free weak contact learning; never promotes predictions to GT."""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import torch

from bjj_head_train import fingerprint, save_state
from expanded_weak_train import select_rows
from prompt_feature_adapter import PromptFeatureAdapter, gaussian_prompts
from prompt_feature_experiment import (CODE as BASE_CODE, check_files, model_setup,
                                      meta_values, public_anchors, input_picture)
from prompt_ownership_loss import ownership_loss
from publisher_weak_data import flip_sample, prepare_official, weak_targets23
from recovery_probe import atomic_json, digest, read
from weak_adaptation import sample_order, validate_scope
from vicos_hard_packet import mask_only_ids
from spatial_weak_loss import spatial_weak_loss

ARMS = ('easy_clean', 'contact_clean', 'contact_occlusion')
SETTINGS = dict(seed=1003, total_steps=96, head_lr=1e-5, adapter_lr=.001,
                ranking_weight=.005, checkpoint_every=24, frozen_backbone=True,
                frozen_batchnorm_statistics=True, local_weak_only=True,
                automatic_deployment=False, independent_validation=False)
CODE = tuple(sorted(set(BASE_CODE + ('contact_pose_learning.py', 'expanded_weak_train.py',
                                    'vicos_hard_packet.py', 'vicos_expansion.py',
                                    'public_mask_packet.py', 'spatial_weak_loss.py'))))


def cutout_plan(targets, weights, seed_key):
    """Lower-joint mean-color erasure, protecting both upper prompt regions."""
    if targets.shape != (2, 23, 64, 48) or weights.shape != (2, 23):
        raise ValueError('Expected paired official UDP heatmaps')
    if not torch.isfinite(targets).all() or not torch.isin(weights, torch.tensor([0., 1.])).all():
        raise ValueError('Finite targets and binary weak weights required')
    idx = targets.flatten(2).argmax(-1)
    points = torch.stack((idx % 48, idx // 48), -1).numpy() * np.array([191/47, 255/63])
    protect = [points[p, j] for p in range(2) for j in (0, 5, 6) if weights[p, j]]
    options = [(p, j) for p in range(2) for j in (13, 14, 15, 16) if weights[p, j]]
    options.sort(key=lambda x: hashlib.sha256((seed_key+str(x)).encode()).hexdigest())
    for person, joint in options:
        x, y = points[person, joint]
        x0, x1 = max(0, int(x)-14), min(192, int(x)+15)
        y0, y1 = max(0, int(y)-18), min(256, int(y)+19)
        if any(x0-5 <= p[0] <= x1+5 and y0-5 <= p[1] <= y1+5 for p in protect):
            continue
        return dict(rect_xyxy=[x0, y0, x1, y1], weak_person=person, weak_joint=joint,
                    natural_visibility_known=False, fill='normalized_RGB_zero_mean')
    return None


def erase_input(inputs, plan):
    if inputs.shape != (1, 3, 256, 192):
        raise ValueError('Unexpected official input shape')
    output = inputs.clone()
    if plan is not None:
        x0, y0, x1, y1 = plan['rect_xyxy']
        if not 0 <= x0 < x1 <= 192 or not 0 <= y0 < y1 <= 256:
            raise ValueError('Invalid cutout rectangle')
        output[:, :, y0:y1, x0:x1] = 0
    return output


def verified(folder):
    cp = read(folder/'progress.json')
    check_files(folder, cp)
    if cp['status'] != 'complete':
        raise ValueError('Completed verified cache required')
    return cp


def begin(output, provenance):
    path = output/'progress.json'
    if path.exists():
        cp = read(path)
        check_files(output, cp)
        if cp['provenance'] != provenance:
            raise ValueError('Changed inputs/code/settings; use new output or saved snapshot')
        return cp
    if any(p.name != '.running.lock' for p in output.iterdir()):
        raise ValueError('Use a new output folder')
    cp = dict(provenance=provenance, files={}, entries=[], step=0, status='in_progress')
    for name in CODE:
        shutil.copyfile(Path(__file__).with_name(name), output/name)
        cp['files'][name] = digest(output/name)
    atomic_json(path, cp)
    return cp


def registered(output, cp, names):
    for name in names:
        cp['files'][name] = digest(output/name)
    atomic_json(output/'progress.json', cp)


def prepare(args):
    common = args.root/'data/derived/two_athlete'
    old = common/'prompt_pair_features_v2'
    old_cp = verified(old)
    point_path = args.root/'config/weak_expansion_review_v2.json'
    mask_path = args.root/'config/mask_training_review_v1.json'
    scope_path = args.root/'config/weak_training_scope_v1.json'
    validate_scope(read(scope_path))
    hard_ids = mask_only_ids(read(point_path), read(mask_path))
    packet = args.root/'data/external/vicos_bjj_v1/expansion_v1'
    rows = select_rows(packet, read(point_path))
    old_ids = set(old_cp['provenance']['split'])
    grouped = {key: sorted([r for r in rows if r['image_id'] == key], key=lambda r:r['sample_id'])
               for key in sorted(old_ids | set(hard_ids))}
    if len(grouped) != 16 or len(hard_ids) != 6 or any(len(p) != 2 for p in grouped.values()):
        raise ValueError('Expected unchanged ten easy plus six mask-only images')
    split = dict(old_cp['provenance']['split'])
    split.update({k:'weak_train' for k in hard_ids})
    provenance = dict(settings=SETTINGS, old_cache_sha256=digest(old/'progress.json'),
        point_review_sha256=digest(point_path), mask_review_sha256=digest(mask_path),
        scope_sha256=digest(scope_path), packet_sha256=digest(packet/'progress.json'),
        split=split, hard_ids=hard_ids,
        code={n:digest(Path(__file__).with_name(n)) for n in CODE})
    cp = begin(args.output, provenance)
    if cp['status'] == 'complete':
        print('Contact cache verified without model load', flush=True)
        return
    old_lookup = {(e['image_id'], bool(i % 2)):i for i,e in enumerate(old_cp['entries'])}
    model = model_setup(args.root)
    from mmengine.dataset import Compose
    pipeline = Compose([dict(type='LoadImage'), dict(type='GetBBoxCenterScale'),
        dict(type='TopdownAffine', input_size=(192,256), use_udp=True),
        dict(type='GenerateTarget', encoder=dict(model.cfg.codec)), dict(type='PackPoseInputs')])
    plan = [(k, flip) for k in sorted(grouped) for flip in (False, True)]
    for index in range(len(cp['entries']), len(plan)):
        key, flip = plan[index]
        pair = copy.deepcopy(grouped[key])
        path = (packet/pair[0]['image_file']).resolve()
        if not path.is_relative_to(packet.resolve()) or digest(path) != pair[0]['image_sha256']:
            raise ValueError('Source image changed')
        if pair[0]['image_sha256'] != pair[1]['image_sha256']:
            raise ValueError('Pair images differ')
        bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('Image decode failed')
        if flip:
            transformed = [flip_sample(row, bgr) for row in pair]
            pair, bgr = [r[0] for r in transformed], transformed[0][1]
        anchors = [public_anchors(row) for row in pair]
        boxes = np.asarray([r['bbox_xyxy'] for r in pair])
        box = np.r_[boxes[:,:2].min(0), boxes[:,2:].max(0)].tolist()
        data_pair = []
        for row in pair:
            selected = copy.deepcopy(row)
            _, weights, _ = weak_targets23(row, .5)
            selected['keep_indices'] = np.flatnonzero(weights[0,:17]).tolist()
            selected['bbox_xyxy'] = box
            data_pair.append(prepare_official(model, pipeline, selected, bgr, .5)[0])
        if not torch.equal(data_pair[0]['inputs'], data_pair[1]['inputs']):
            raise ValueError('Different athlete inputs')
        meta = meta_values(data_pair[0]['data_samples'][0])
        targets = torch.stack([d['data_samples'][0].gt_fields.heatmaps for d in data_pair])
        weights = torch.cat([d['data_samples'][0].gt_instance_labels.keypoint_weights for d in data_pair])
        if (key, flip) in old_lookup:
            previous = torch.load(old/f'entry_{old_lookup[key,flip]:03d}.pt', weights_only=True)
            if meta != previous['metadata'] or not torch.equal(targets, previous['targets']) or not torch.equal(weights, previous['weights']):
                raise ValueError('Old target/crop changed')
            clean = previous['features']
            clean_forward = False
        else:
            with torch.no_grad():
                clean = model.extract_feat(data_pair[0]['inputs'])[0].detach()
            clean_forward = True
        cut = cutout_plan(targets, weights, key+str(flip))
        masked = erase_input(data_pair[0]['inputs'], cut)
        with torch.no_grad():
            occluded = model.extract_feat(masked)[0].detach() if cut else clean.clone()
        maps, counts = gaussian_prompts(anchors, meta['input_center'], meta['input_scale'], tuple(clean.shape[-2:]))
        entry = dict(image_id=key, flip=flip, split=split[key], hard=key in hard_ids,
            features=clean, occluded_features=occluded, targets=targets, weights=weights,
            prompts=torch.from_numpy(maps), prompt_counts=counts, eligible=min(counts)>=2,
            metadata=meta, anchors=anchors, cutout=cut, source_image_sha256=pair[0]['image_sha256'],
            weak_label_only=True, independent_ground_truth=False, identity_verified=False,
            weak_optimization_authorized=True, natural_visibility_known=False)
        name, pic = f'entry_{index:03d}.pt', f'input_{index:03d}.png'
        save_state(args.output/name, entry)
        data_pair[0]['inputs'] = masked
        input_picture(data_pair[0], maps, key+' | synthetic lower cutout / NOT GT').save(args.output/pic)
        cp['entries'].append(dict(index=index, image_id=key, flip=flip, split=split[key],
            hard=entry['hard'], eligible=entry['eligible'], cutout=cut,
            clean_backbone_forward=clean_forward, occluded_backbone_forward=cut is not None))
        registered(args.output, cp, [name, pic])
        print(f'Contact cache {index+1}/32: {key}; cutout={cut is not None}', flush=True)
    cp['status'] = 'complete'
    atomic_json(args.output/'progress.json', cp)


def predict(head, adapter, entry, occluded=False):
    features = entry['occluded_features'] if occluded else entry['features']
    return head((adapter(features.expand(2,-1,-1,-1), entry['prompts']),))


def objective(head, output, entry, spatial_weight=0.):
    weak = head.loss_module(output, entry['targets'], entry['weights'])
    ranked, _ = ownership_loss(output, entry['targets'], entry['weights'])
    loss = weak + SETTINGS['ranking_weight']*ranked
    if spatial_weight:
        loss = loss + spatial_weight*spatial_weak_loss(output, entry['targets'], entry['weights'])
    return loss


def agreement(head, adapter, entries):
    result = {}
    for group in ('easy_train', 'contact_train', 'old_image_holdout_not_subject_independent'):
        selected = [e for e in entries if e['eligible'] and (
            (e['split'] != 'weak_train') if group.startswith('old_') else
            (e['split'] == 'weak_train' and e['hard'] == (group == 'contact_train')))]
        for variant in ('clean', 'synthetic_occluded'):
            loss, lower_loss, distances = [], [], []
            with torch.no_grad():
                for entry in selected:
                    output = predict(head, adapter, entry, variant != 'clean')
                    loss.append(float(objective(head, output, entry)))
                    w = torch.zeros_like(entry['weights']); w[:,11:17] = entry['weights'][:,11:17]
                    lower_loss.append(float(head.loss_module(output, entry['targets'], w)))
                    # Heatmap-grid peak agreement avoids pretending weak coordinates are GT.
                    pred = output.flatten(2).argmax(-1)
                    ref = entry['targets'].flatten(2).argmax(-1)
                    d = ((pred%48-ref%48).float().square()+(pred//48-ref//48).float().square()).sqrt()
                    distances += d[:,11:17][entry['weights'][:,11:17]>0].tolist()
            result[group+'_'+variant] = dict(pairs=len(selected),
                objective=float(np.mean(loss)), lower_weak_mse=float(np.mean(lower_loss)),
                lower_weak_peak_distance_heatmap_median=float(np.median(distances)),
                selected_weak_lower_points=len(distances), accuracy=None)
    return result


def setup_train(root):
    model = model_setup(root)
    torch.manual_seed(SETTINGS['seed'])
    adapter = PromptFeatureAdapter()
    head = copy.deepcopy(model.head).eval()
    for p in head.parameters():
        p.requires_grad_(True)
    return model, head, adapter


def learned_fingerprint(head, adapter):
    state = {'head.'+k:v for k,v in head.state_dict().items()}
    state.update({'adapter.'+k:v for k,v in adapter.state_dict().items()})
    return fingerprint(state)


def train(args):
    prepared = verified(args.cache)
    provenance = dict(settings=SETTINGS, cache_sha256=digest(args.cache/'progress.json'), arm=args.arm,
                     spatial_loss_weight=args.spatial_loss_weight, spatial_temperature=.05,
                     code={n:digest(Path(__file__).with_name(n)) for n in CODE})
    cp = begin(args.output, provenance)
    if cp['status'] == 'complete':
        print('Completed learning verified without optimization', flush=True)
        return
    entries = [torch.load(args.cache/f'entry_{i:03d}.pt', weights_only=True) for i in range(len(prepared['entries']))]
    if any(e.get('weak_optimization_authorized') is not True or e.get('independent_ground_truth') is not False for e in entries):
        raise ValueError('Weak scope missing or falsely promoted to GT')
    selected = [e for e in entries if e['split']=='weak_train' and e['eligible']
                and (args.arm != 'easy_clean' or not e['hard'])]
    model, head, adapter = setup_train(args.root)
    base_hash = fingerprint(model.state_dict())
    initial_hash = learned_fingerprint(head, adapter)
    optimizer = torch.optim.AdamW([dict(params=head.parameters(), lr=SETTINGS['head_lr']),
        dict(params=adapter.parameters(), lr=SETTINGS['adapter_lr'])], weight_decay=0.)
    history = []
    initial = agreement(head, adapter, entries)
    if cp['step']:
        saved = torch.load(args.output/f"step_{cp['step']:05d}.pt", weights_only=True)
        if saved['provenance'] != provenance or saved['step'] != cp['step']:
            raise ValueError('Checkpoint mismatch')
        head.load_state_dict(saved['head'], strict=True)
        adapter.load_state_dict(saved['adapter'], strict=True)
        optimizer.load_state_dict(saved['optimizer']); history = saved['history']
    order = sample_order(len(selected), SETTINGS['total_steps'], SETTINGS['seed'])
    stop = min(SETTINGS['total_steps'], cp['step']+args.max_steps)
    for step in range(cp['step'], stop):
        entry = selected[order[step]]
        occluded = args.arm == 'contact_occlusion' and step % 2 == 1
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = objective(head, predict(head, adapter, entry, occluded), entry, args.spatial_loss_weight)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        parameters = list(head.parameters()) + list(adapter.parameters())
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step+1, image_id=entry['image_id'], flip=entry['flip'],
            hard=entry['hard'], synthetic_occlusion=occluded, objective=float(loss.detach()),
            gradient_norm=float(norm), step_ms=1000*(time.perf_counter()-start)))
        if (step+1)%24 == 0 or step+1 == stop:
            name = f'step_{step+1:05d}.pt'
            save_state(args.output/name, dict(provenance=provenance, step=step+1,
                head=head.state_dict(), adapter=adapter.state_dict(), optimizer=optimizer.state_dict(), history=history))
            cp['step'] = step+1
            registered(args.output, cp, [name])
            print(f'{args.arm}: {step+1}/96 actual updates', flush=True)
    if fingerprint(model.state_dict()) != base_hash or any(p.grad is not None for p in model.parameters()):
        raise ValueError('Original frozen model changed')
    if stop == SETTINGS['total_steps']:
        report = dict(initial=initial, final=agreement(head, adapter, entries), actual_updates=stop,
            train_pairs=len(selected), trainable_parameters=sum(p.numel() for p in parameters),
            initial_fingerprint=initial_hash, final_fingerprint=learned_fingerprint(head, adapter),
            head_changed=fingerprint(head.state_dict()) != fingerprint(model.head.state_dict()),
            original_model_unchanged=True, accuracy=None, independent_validation=False,
            automatic_deployment=False)
        atomic_json(args.output/'summary.json', report)
        cp['status'] = 'complete'
        registered(args.output, cp, ['summary.json'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'train'))
    parser.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--arm', choices=ARMS, default='contact_occlusion')
    parser.add_argument('--max-steps', type=int, default=24)
    parser.add_argument('--spatial-loss-weight', type=float, default=0., choices=(0.,.0005))
    args = parser.parse_args()
    if not 1 <= args.max_steps <= 96 or (args.stage == 'train' and args.cache is None):
        parser.error('Training requires cache and 1..96 max-steps')
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output/'.running.lock'
    fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode('ascii')); os.close(fd)
        (prepare if args.stage == 'prepare' else train)(args)
    finally:
        lock.unlink()
