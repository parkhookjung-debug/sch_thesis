"""Partial, visible-only foreground loss ablation on licensed BJJ weak labels."""
import argparse
import copy
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
import open_guard_training_v1 as prior
from ai_owner_model import candidate_peaks, grouped
from ai_owner_train import merged
from buctd_core import prepare_inputs
from buctd_domain import verify, register
from bjj_head_train import fingerprint, save_state
from recovery_probe import read, digest, atomic_json
from rotation_occlusion_review_v1 import render

ARMS = ('mse', 'weighted_mse', 'weighted_awing')
SETTINGS = dict(seed=10031, steps=80, checkpoint_steps=[20, 40, 80],
    arms=list(ARMS), alpha=2.1, omega=14., epsilon=1., theta=.5,
    foreground_dilation=3, foreground_threshold=.2, foreground_extra_weight=10.,
    weighted_reduction='sum(mask*weight*loss)/sum(mask*weight)',
    awing_scale='divide by omega=14, explicitly NOT the original full loss scale',
    anchor_weight=.1, ownership_weight=.1, grad_clip=1.,
    initial_checkpoint='rotation_occlusion_v1_verified/module_clean/state_080.pt',
    scope='last stage4 module Conv and residual head; BN frozen',
    input_order='same expanded18 80-step order in every arm',
    ground_truth=False, automatic_deployment=False,
    paper='https://arxiv.org/html/1904.07399v3',
    implementation='Equation 3 loss and Equations 4/5 weighting, partial-mask and normalized-reduction adaptation; NOT full paper reproduction')


def awing_elements(prediction, target):
    error = (prediction-target).abs()
    exponent = SETTINGS['alpha']-target
    ratio = SETTINGS['theta']/SETTINGS['epsilon']
    power = ratio**exponent
    slope = SETTINGS['omega']*exponent*ratio**(exponent-1)/(SETTINGS['epsilon']*(1+power))
    offset = SETTINGS['theta']*slope-SETTINGS['omega']*torch.log1p(power)
    nonlinear = SETTINGS['omega']*torch.log1p((error/SETTINGS['epsilon'])**exponent)
    return torch.where(error < SETTINGS['theta'], nonlinear, slope*error-offset)


def partial_objective(prediction, target, mask, arm):
    if arm not in ARMS:
        raise ValueError('Unknown loss arm')
    if prediction.shape != target.shape or mask.shape != target.shape or target.ndim != 4:
        raise ValueError('Map shape mismatch')
    if not all(torch.isfinite(x).all() for x in (prediction, target, mask)):
        raise ValueError('Nonfinite supervised maps')
    if not torch.isin(mask, mask.new_tensor([0., 1.])).all() or not mask.any():
        raise ValueError('Nonempty binary visibility mask required')
    if (target < 0).any() or (target > 1).any():
        raise ValueError('AWing target must be normalized to [0,1]')
    weights = mask
    if arm != 'mse':
        focus = F.max_pool2d(target, 3, stride=1, padding=1) >= .2
        weights = mask*(1+10*focus)
    elements = awing_elements(prediction, target)/14 if arm == 'weighted_awing' else (prediction-target).square()
    return (elements*weights).sum()/weights.sum()


def loss(prediction, entry, arm):
    original, parts = prior.base.train_loss(prediction, entry)
    mse = partial_objective(prediction, entry['targets'], entry['mask'], 'mse')
    objective = partial_objective(prediction, entry['targets'], entry['mask'], arm)
    total = original if arm == 'mse' else original-mse+objective
    return total, dict(**parts, partial_objective=float(objective.detach()))


def update(model, optimizer, entry, arm):
    if entry.get('role') != 'licensed_AI_weak_train' or entry.get('independent_ground_truth') is not False:
        raise ValueError('Only licensed partial weak TRAIN data may optimize')
    optimizer.zero_grad(set_to_none=True)
    objective, parts = loss(model(entry, True), prior.base.prior.gpu_row(entry), arm)
    objective.backward()
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
    if not torch.isfinite(objective) or not torch.isfinite(norm):
        raise ValueError('Nonfinite optimizer step')
    optimizer.step()
    return dict(loss=float(objective.detach()), gradient_norm=float(norm), **parts)


def contract(a):
    base, _, _, rest = prior.source_contract(a)
    verify(a.output/'cache', base)
    prepared = read(a.output/'prepared.json')
    if len(prepared['jobs']) != 36 or prepared['training_frames'] != 18:
        raise ValueError('Expected previous licensed 18-frame data')
    intake = read(a.demo_intake/'intake.json')
    upper = read(a.demo_upper/'upper.json')
    if intake['used_for_optimizer'] or upper['used_for_optimizer'] or intake['license'] != 'CC BY-SA 4.0':
        raise ValueError('New class video must remain source held out')
    if digest(a.demo_intake/'intake.json') != upper['intake_sha256']:
        raise ValueError('Changed held-out intake')
    for row in intake['rows']:
        if digest(a.demo_intake/row['file']) != row['sha256']:
            raise ValueError('Changed held-out pixels')
    deps = ('heatmap_focus_v1.py', 'open_guard_training_v1.py', 'rotation_occlusion_v1.py',
            'demo_acquire_v1.py', 'demo_upper_probe_v1.py', 'rotation_occlusion_review_v1.py')
    return dict(settings=SETTINGS, prior_contract=base,
        code={n:digest(Path(__file__).with_name(n)) for n in deps},
        prepared_sha256=digest(a.output/'prepared.json'),
        demo_intake_sha256=digest(a.demo_intake/'intake.json'),
        demo_upper_sha256=digest(a.demo_upper/'upper.json'),
        packages=base['packages']), prepared, rest[-1]


def demo_inputs(a, ref, api):
    rgb = np.asarray(Image.open(a.demo_intake/ref['file']).convert('RGB'))
    people = ref['candidates']
    if len(people) != 2 or not ref['eligible']:
        raise ValueError('Cannot fabricate a second upper-conditioned athlete')
    xy = np.asarray([p['raw_xy'] for p in people], float)
    valid = np.asarray([p['upper_valid'] for p in people], bool)
    if valid[:, 11:].any() or min(valid.sum(1)) < 2:
        raise ValueError('Lower prompt leakage or missing upper condition')
    boxes = np.asarray([p['box_xyxy'] for p in people], float)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, 640)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, 360)
    inputs = prepare_inputs(rgb, boxes, xy, valid, api, 'prenet')
    cond = api[2].flip_hm(torch.from_numpy(inputs[0][:,3:]).clone(), api[1],
                        torch.from_numpy(inputs[3]).clone(), torch.from_numpy(inputs[4]).clone())
    flip = np.concatenate((inputs[0][:,:3,:,:,][:,:,:,::-1].copy(), cond.numpy()), axis=1)
    return inputs, (inputs[0], flip)


def prepare(a):
    prov, _, _ = contract(a)
    folder = a.experiment/'demo_cache'; folder.mkdir(parents=True, exist_ok=True)
    if (folder/'progress.json').exists():
        cp = verify(folder, prov)
        if cp['status'] == 'complete':
            print('Verified held-out cache; zero full model forwards'); return
    else:
        cp = dict(provenance=prov, status='in_progress', completed=[], files={}, actual_full_model_forwards=0)
        atomic_json(folder/'progress.json', cp)
    api, official = prior.base.prior.load_official(a)
    for ref in read(a.demo_upper/'upper.json')['rows']:
        if not ref['eligible']:
            continue
        inputs, tensors = demo_inputs(a, ref, api)
        for flip, tensor in enumerate(tensors):
            name = f"demo_{ref['frame']:06d}_{flip}.pt"
            if name in cp['completed']:
                continue
            entry = prior.base.prior.capture(official, tensor)
            entry.update(teacher_grouped=grouped(entry['teacher']), role='source_held_out_development',
                weak_train_only=False, independent_ground_truth=False, frame=ref['frame'], flip=bool(flip),
                centers=torch.tensor(inputs[1]), scales=torch.tensor(inputs[2]),
                input_sha256=[prior.base.array_sha(v) for v in tensor], upper_only=True)
            save_state(folder/name, entry)
            cp['completed'].append(name); cp['actual_full_model_forwards'] += 1
            register(folder, cp, [name]); print('Held-out cache', name, flush=True)
    cp['status'] = 'complete'; atomic_json(folder/'progress.json', cp)
    atomic_json(a.experiment/'preregistration.json', dict(contract=prov,
        primary_hypothesis='Foreground-focused losses reduce weak visible-region localization fit error without unacceptable source-transfer hallucination.',
        stop_rules='Exactly 80 updates per arm; no checkpoint picking, test training or automatic deployment.',
        independent_accuracy=None, injury_risk=None, raw_demo_selected=4,
        detector_condition_eligible=sum(r['eligible'] for r in read(a.demo_upper/'upper.json')['rows']),
        diagnosis_only='Detector eligibility is NOT recognition accuracy; manual visual inspection required.'))


def train_prov(a, prov, arm):
    return dict(contract=prov, arm=arm, input_order=prior.input_order('expanded18'))


def train(a):
    prov, doc, _ = contract(a); verify(a.experiment/'demo_cache', prov)
    folder = a.experiment/a.loss_arm; folder.mkdir(parents=True, exist_ok=True)
    training = train_prov(a, prov, a.loss_arm)
    if (folder/'progress.json').exists():
        cp = verify(folder, training)
        if cp['status'] == 'complete':
            print('Complete training verified; zero additional updates'); return
    else:
        cp = dict(provenance=training, status='in_progress', step=0, files={})
        atomic_json(folder/'progress.json', cp)
    model, _ = prior.component(a); opt = prior.base.optimizer(model, 'module_clean')
    frozen = prior.base.prior.frozen_fingerprint(model)
    initial = dict(head=fingerprint(model.head.state_dict()), module=fingerprint(model.module.state_dict()))
    history = []
    if cp['step']:
        state = torch.load(folder/cp['state_file'], weights_only=True)
        model.restore(state['learned']); opt.load_state_dict(state['optimizer']); history = state['history']
    order = prior.input_order('expanded18'); limit = min(a.limit or 80, 80)
    for step in range(cp['step'], limit):
        index = order[step]; entry = prior.row(a, doc['jobs'][index])
        parts = update(model, opt, entry, a.loss_arm)
        history.append(dict(step=step+1, input_index=index, image_id=entry['image_id'],
                            group=doc['jobs'][index]['group'], **parts))
        if step+1 in (20, 40, 80) or step+1 == limit:
            if prior.base.prior.frozen_fingerprint(model) != frozen:
                raise ValueError('Frozen/BN parameters changed')
            name = f'state_{step+1:03d}.pt'
            save_state(folder/name, dict(learned=model.learned_state(), optimizer=opt.state_dict(),
                       history=history, step=step+1, provenance=training))
            cp.update(step=step+1, state_file=name, status='complete' if step+1 == 80 else 'in_progress',
                initial_fingerprints=initial, frozen_fingerprint=frozen,
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
            register(folder, cp, [name]); print(a.loss_arm, step+1, parts, flush=True)


def loaded(a, arm, prov):
    cp = verify(a.experiment/arm, train_prov(a, prov, arm))
    if cp['status'] != 'complete' or cp['step'] != 80:
        raise ValueError('Incomplete arm')
    model, api = prior.component(a)
    model.restore(torch.load(a.experiment/arm/cp['state_file'], weights_only=True)['learned'])
    return model, api


def weak_peak_fit(prediction, entry):
    # Local label fit only; unknown regions cannot count as false positives/negatives.
    rows = []
    for point in entry['points']:
        o, k = point['owner'], point['kind']
        surface = prediction[o, k].detach().cpu()
        mask = entry['mask'][o, k].cpu() > 0
        q = point['heatmap_xy'].cpu()
        yy, xx = torch.meshgrid(torch.arange(96), torch.arange(72), indexing='ij')
        mask &= (xx-q[0]).abs() <= 6
        mask &= (yy-q[1]).abs() <= 6
        flat = surface.masked_fill(~mask, -float('inf')).flatten().argmax()
        y, x = divmod(int(flat), 72)
        rows.append(float(torch.linalg.vector_norm(q-q.new_tensor([x, y]))))
    return rows


def report(a):
    prov, doc, packet = contract(a); demo_cp = verify(a.experiment/'demo_cache', prov)
    upper = read(a.demo_upper/'upper.json')
    old_outputs = {i:{} for i in (2, 11, 20, 23, 32, 41)}
    demo_outputs = {r['frame']:{} for r in upper['rows'] if r['eligible']}
    fit = {}
    for arm in ('common_start', *ARMS):
        model, api = prior.component(a) if arm == 'common_start' else loaded(a, arm, prov)
        values = {'old':[], 'new':[]}; distances = {'old':[], 'new':[]}
        with torch.no_grad():
            for job in doc['jobs']:
                entry = prior.row(a, job); prediction = model(entry, True)
                values[job['group']].append(prior.base.train_loss(prediction, prior.base.prior.gpu_row(entry))[1])
                distances[job['group']].extend(weak_peak_fit(prediction, entry))
            for index in old_outputs:
                rows = [torch.load(a.cache/'cache'/f'eval_{index:03d}_{f}.pt', weights_only=True) for f in (0, 1)]
                maps = merged(model(rows[0], True), model(rows[1], True)).cpu()
                old_outputs[index][arm] = candidate_peaks(maps, rows[0]['centers'].numpy(), rows[0]['scales'].numpy(), api[2])
            for frame in demo_outputs:
                rows = [torch.load(a.experiment/'demo_cache'/f'demo_{frame:06d}_{f}.pt', weights_only=True) for f in (0, 1)]
                maps = merged(model(rows[0], True), model(rows[1], True)).cpu()
                demo_outputs[frame][arm] = candidate_peaks(maps, rows[0]['centers'].numpy(), rows[0]['scales'].numpy(), api[2])
        fit[arm] = {g:dict(**{k:float(np.mean([v[k] for v in vals])) for k in
            ('partial_region_mse', 'teacher_anchor', 'weak_ownership_margin')},
            local_peak_mean_distance_heatmap_px=float(np.mean(distances[g])),
            local_peak_warning='Within each weak point +/-6 heatmap pixel window; NOT PCK/accuracy') for g, vals in values.items()}
        del model; torch.cuda.empty_cache()
    for index, conditions in old_outputs.items():
        atomic_json(a.experiment/f'external_{index:03d}.json', dict(index=index, conditions=conditions,
            independent_accuracy=None, measurement_eligible=False, risk_warning=None))
        render(Image.open(packet['tasks'][index]['image']).convert('RGB'), conditions).save(a.experiment/f'comparison_{index:03d}.jpg', quality=95)
    for frame, conditions in demo_outputs.items():
        ref = next(r for r in upper['rows'] if r['frame'] == frame)
        atomic_json(a.experiment/f'demo_{frame:06d}.json', dict(frame=frame, conditions=conditions,
            source_held_out=True, upper_association_verified=False, independent_accuracy=None,
            measurement_eligible=False, risk_warning=None))
        render(Image.open(a.demo_intake/ref['file']).convert('RGB'), conditions).save(a.experiment/f'demo_{frame:06d}.jpg', quality=95)
    atomic_json(a.experiment/'summary.json', dict(settings=SETTINGS, training_fit_only=fit,
        training_frames=18, AI_weak_only=True, new_video_optimizer_frames=0,
        main_optimizer_updates={arm:80 for arm in ARMS}, cache_full_forwards=demo_cp['actual_full_model_forwards'],
        old_development_frames=6, new_source_raw_samples=8, new_source_screened_pair_frames=4,
        new_source_upper_condition_eligible=len(demo_outputs),
        new_source_upper_condition_failures=[r['frame'] for r in upper['rows'] if not r['eligible']],
        new_verified_athlete_groups=0, independent_accuracy=None, risk_warning=None,
        automatic_deployment=False, conclusion='Exploratory loss ablation; independent recognition superiority remains unproven.'))
    files = [a.experiment/'summary.json', a.experiment/'preregistration.json',
             *a.experiment.glob('external_*.json'), *a.experiment.glob('comparison_*.jpg'),
             *a.experiment.glob('demo_*.json'), *a.experiment.glob('demo_*.jpg')]
    atomic_json(a.experiment/'report_manifest.json', dict(contract=prov, files={p.name:digest(p) for p in files}))
    print(fit, flush=True)


def defaults():
    p = prior.defaults()
    d = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    p.set_defaults(output=d/'open_guard_training_v1', new_intake=d/'open_guard_intake_v1')
    p.add_argument('--experiment', type=Path, default=Path('output/heatmap_focus_v1'))
    p.add_argument('--demo-intake', type=Path, default=Path('output/demo_intake_v1'))
    p.add_argument('--demo-upper', type=Path, default=Path('output/demo_upper_v1'))
    p.add_argument('--loss-arm', choices=ARMS, default='mse')
    return p


if __name__ == '__main__':
    p = defaults(); a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error('Positive update limit required')
    folder = a.experiment/a.loss_arm if a.stage == 'train' else a.experiment
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder/'.running.lock'; fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY); os.close(fd)
    try:
        dict(prepare=prepare, train=train, report=report)[a.stage](a)
    finally:
        lock.unlink()
