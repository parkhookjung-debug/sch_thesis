"""Bounded cache-only weak-label validator comparison with explicit abstention."""
import copy
import os
from pathlib import Path
import torch
import numpy as np
from PIL import Image, ImageDraw
import nonjoint_experiment_v1 as old
import candidate_validator_v1 as cv
from ai_owner_model import OwnerHead, candidate_peaks
from ai_owner_train import merged
from buctd_domain import verify, register
from buctd_core import vendor_api
from bjj_head_train import save_state, fingerprint
from recovery_probe import read, digest, atomic_json

CODE = ('candidate_validator_v1.py', 'candidate_validator_experiment_v1.py')


def previous_args(a):
    b = copy.copy(a)
    b.output = a.negative
    return b


def source_contract(a):
    b = previous_args(a)
    prov, _, labels = old.contract(b)
    negative = old.prepared(b, prov)
    head_progress = verify(a.negative / 'nonjoint')
    if head_progress['status'] != 'complete' or head_progress['step'] != 80:
        raise ValueError('Frozen nonjoint head must be complete')
    domain = verify(a.domain / 'cache')
    if domain['status'] != 'complete':
        raise ValueError('Incomplete earlier development feature cache')
    packet = read(a.source / 'packet.json')
    for task in packet['tasks']:
        if task['slots'] and (len(task['slots']) != 2 or
                digest(Path(task['image'])) != task['image_sha256']):
            raise ValueError('Changed two-athlete development input')
    contract = dict(previous=prov, settings=cv.SETTINGS,
        code={n: digest(Path(__file__).with_name(n)) for n in CODE},
        negative_manifest_sha256=digest(a.negative / 'prepared_manifest.json'),
        negative_head_sha256=digest(a.negative / 'nonjoint/progress.json'),
        domain_cache_sha256=digest(a.domain / 'cache/progress.json'),
        training_group='ViCoS_BJJ:unresolved_subject_pool',
        external_role='previously used development, not independent test',
        independent_ground_truth=False, default_pipeline_changed=False)
    return contract, negative, labels, packet


def build_samples(a, entries):
    x, y, metadata = [], [], []
    b = previous_args(a)
    for entry in entries:
        row = old.data_row(b, entry)
        if not torch.equal(row['centers'][0], row['centers'][1]) or not torch.equal(
                row['scales'][0], row['scales'][1]):
            raise ValueError('Training ownership-independent samples need shared geometry')
        locations = [(int(p['kind']), p['heatmap_xy'], 'AI_visible_joint')
                     for p in row['points']]
        locations += [(2, p['owners'][0]['heatmap_xy'], 'AI_local_nonjoint')
                      for p in row['negative_regions']]
        for kind, xy, origin in locations:
            for owner in (0, 1):
                value = cv.patch_feature(row['features'], owner, xy)
                if value is None:
                    raise ValueError('Weak-label patch has incomplete feature support')
                x.append(value); y.append(kind)
                metadata.append(dict(image_id=row['image_id'], flip=row['flip'],
                    owner_condition=owner, weak_class=kind, origin=origin,
                    role='licensed_AI_weak_train', independent_ground_truth=False))
    return torch.stack(x), torch.tensor(y, dtype=torch.int64), metadata


def prepare(a):
    torch.set_num_threads(1)
    prov, negative, _, _ = source_contract(a)
    if (a.output / 'prepared.json').exists():
        prepared(a, prov); print('Prepared features verified; no new forwards'); return
    x, y, meta = build_samples(a, negative['entries'])
    if len(x) != 364 or len({m['image_id'] for m in meta}) != 14:
        raise ValueError('Changed bounded weak sample set')
    mean, scale = cv.normalize_fit(x)
    save_state(a.output / 'samples.pt', dict(x=x, y=y, mean=mean, scale=scale,
        metadata=meta, role='licensed_AI_weak_train', independent_ground_truth=False,
        weak_train_only=True))
    doc = dict(contract=prov, samples_sha256=digest(a.output / 'samples.pt'),
        source_frames=14, distinct_AI_locations=91, feature_samples=len(x),
        class_counts=torch.bincount(y, minlength=3).tolist(),
        augmentation='original/mirror and both owner conditions; not independent data',
        new_backbone_forwards=0, new_training_videos=0, independent_accuracy=None)
    atomic_json(a.output / 'prepared.json', doc)
    print({k: v for k, v in doc.items() if k != 'contract'}, flush=True)


def prepared(a, prov):
    doc = read(a.output / 'prepared.json')
    if doc['contract'] != prov or digest(a.output / 'samples.pt') != doc['samples_sha256']:
        raise ValueError('Changed classifier preparation; use a new output')
    return doc


def load_samples(a):
    s = torch.load(a.output / 'samples.pt', weights_only=True)
    if s['role'] != 'licensed_AI_weak_train' or s['weak_train_only'] is not True or s['independent_ground_truth'] is not False:
        raise ValueError('Development data cannot optimize this classifier')
    if any(m['role'] != s['role'] or m['independent_ground_truth'] is not False for m in s['metadata']):
        raise ValueError('Mixed or unverified sample roles')
    mean, scale = cv.normalize_fit(s['x'])
    if not torch.equal(mean, s['mean']) or not torch.equal(scale, s['scale']):
        raise ValueError('Normalization must be fitted only to training samples')
    return s


def initialize(arm):
    torch.set_num_threads(1)
    torch.manual_seed(cv.SETTINGS['seed'])
    torch.use_deterministic_algorithms(True)
    m = cv.model(arm)
    return m, torch.optim.AdamW(m.parameters(), lr=cv.SETTINGS['lr'], weight_decay=0.)


def update(m, opt, s):
    x = (s['x'] - s['mean']) / s['scale']
    counts = torch.bincount(s['y'], minlength=3).float()
    if not (counts > 0).all():
        raise ValueError('Every weak class required for balanced loss')
    opt.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(m(x), s['y'], weight=1 / counts)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
    if not torch.isfinite(loss) or not torch.isfinite(norm):
        raise ValueError('Nonfinite training')
    opt.step()
    return float(loss.detach())


def train(a):
    prov, *_ = source_contract(a)
    prepared(a, prov)
    training = dict(contract=prov, arm=a.arm, samples_sha256=digest(a.output / 'samples.pt'))
    folder = a.output / a.arm
    if (folder / 'progress.json').exists():
        cp = verify(folder, training)
        if cp['status'] == 'complete':
            print('Completed classifier verified; zero new updates'); return
    else:
        cp = dict(provenance=training, status='in_progress', step=0, files={})
    m, opt = initialize(a.arm); s = load_samples(a); history = []
    initial = fingerprint(m.state_dict())
    if cp['step']:
        state = torch.load(folder / cp['state_file'], weights_only=True)
        m.load_state_dict(state['model'], strict=True)
        opt.load_state_dict(state['optimizer']); history = state['history']
    limit = min(a.limit or cv.SETTINGS['steps'], cv.SETTINGS['steps'])
    for step in range(cp['step'], limit):
        history.append(update(m, opt, s))
        if (step+1) % 20 == 0 or step+1 == limit:
            n = f'state_{step+1:03d}.pt'
            save_state(folder / n, dict(provenance=training, model=m.state_dict(),
                optimizer=opt.state_dict(), step=step+1, history=history))
            cp.update(step=step+1, state_file=n, status='complete' if step+1 == 100 else 'in_progress',
                trainable_parameters=sum(p.numel() for p in m.parameters()),
                initial_fingerprint=initial, final_fingerprint=fingerprint(m.state_dict()))
            register(folder, cp, [n]); print(a.arm, step+1, history[-1], flush=True)


def loaded(a, arm):
    cp = verify(a.output / arm)
    if cp['status'] != 'complete' or cp['step'] != 100:
        raise ValueError('Incomplete classifier')
    if cp['provenance'] != dict(contract=read(a.output/'prepared.json')['contract'],
            arm=arm, samples_sha256=digest(a.output/'samples.pt')):
        raise ValueError('Different classifier provenance')
    m, _ = initialize(arm)
    m.load_state_dict(torch.load(a.output / arm / cp['state_file'], weights_only=True)['model'], strict=True)
    return m.eval()


def heatmap_xy(row, owner, xy, transforms):
    tr = transforms.get_affine_transform(row['centers'][owner].numpy(),
        row['scales'][owner].numpy(), 0, [288, 384])
    return transforms.affine_transform(np.asarray(xy), tr) / 4


def classify_point(m, s, features, owner, xy):
    value = cv.patch_feature(features, owner, xy)
    if value is None:
        return None
    return m((value.cpu() - s['mean']) / s['scale']).detach()


def annotate(candidates, row, features, m, s, transforms, margin):
    out = []
    for candidate in candidates:
        p = dict(candidate)
        xy = heatmap_xy(row, p['owner'], p['xy'], transforms)
        logits = classify_point(m, s, features, p['owner'], xy)
        if logits is None:
            p.update(candidate_retained=False, reason='incomplete_feature_patch',
                classifier_logit_margin=None, predicted_feature_class=None,
                classifier_score_is_probability=False, clinical_angles=None, risk_warning=None)
        else:
            p.update(cv.decision(logits, 0 if p['kind'] == 'knee' else 1, margin))
        out.append(p)
    return out


def comparison(rgb, conditions):
    canvas = Image.new('RGB', (640*len(conditions), 412), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (name, points) in enumerate(conditions.items()):
        im = Image.fromarray(rgb); d = ImageDraw.Draw(im)
        for p in points:
            x, y = p['xy']; kept = p.get('candidate_retained', True)
            color = ('#007d91' if p['owner'] == 0 else '#c45500') if kept else '#777777'
            if kept: d.ellipse((x-4, y-4, x+4, y+4), outline=color, width=2)
            else:
                d.line((x-4,y-4,x+4,y+4), fill=color, width=2)
                d.line((x-4,y+4,x+4,y-4), fill=color, width=2)
            d.text((x+5,y), f"{p['owner']}:{p['kind'][0]}", fill=color, stroke_width=1, stroke_fill='white')
        canvas.paste(im, (i*640, 52))
        draw.text((i*640+8,8), name, fill='black')
        draw.text((i*640+8,28), 'gray X: withheld / colored: retained, NOT verified identity', fill='black')
    return canvas


def results(a):
    prov, _, labels, packet = source_contract(a)
    doc = prepared(a, prov); s = load_samples(a)
    classifiers = {arm: loaded(a, arm) for arm in cv.ARMS}
    old.seed()
    base = torch.nn.Conv2d(48, 17, 1)
    base.load_state_dict(torch.load(a.cache/'cache/common.pt', weights_only=True)['base'], strict=True)
    head = OwnerHead(base)
    cp = verify(a.negative/'nonjoint')
    head.load_state_dict(torch.load(a.negative/'nonjoint'/cp['state_file'], weights_only=True)['head'], strict=True)
    head = head.cuda().eval()
    api = vendor_api(a.vendor, a.runtime, 'prenet')
    fit = {arm: cv.training_fit(m((s['x']-s['mean'])/s['scale']), s['y']) for arm,m in classifiers.items()}
    counts = {arm: {str(t): dict(raw=0,retained=0) for t in cv.SETTINGS['margins']} for arm in cv.ARMS}
    outputs = {}; diagnostic = {}; matching = 0
    external_regions = {r['index']:r['regions'] for r in labels['external_diagnostics']['regions']}
    with torch.no_grad():
        for i, task in enumerate(packet['tasks']):
            if not task['slots']: continue
            row = torch.load(a.domain/'cache'/f'eval_{i:03d}.pt', weights_only=True)
            if row['role'] != 'external_development' or row['weak_train_only'] is not False:
                raise ValueError('Wrong development role')
            if row['source_image_sha256'] != task['image_sha256']:
                raise ValueError('Different development image')
            if i in external_regions:
                orig = torch.load(a.cache/'cache'/f'eval_{i:03d}_0.pt',weights_only=True)
                flip = torch.load(a.cache/'cache'/f'eval_{i:03d}_1.pt',weights_only=True)
                for key in ('features','teacher'):
                    if not torch.equal(row[key], orig[key]) or not torch.equal(row['flipped_'+key], flip[key]):
                        raise ValueError('Old development cache differs from audited features')
                if not torch.equal(row['centers'],orig['centers']) or not torch.equal(row['scales'],orig['scales']):
                    raise ValueError('Different cache geometry')
                matching += 1
            maps = merged(head(row['features'].cuda()), head(row['flipped_features'].cuda())).cpu()
            # Mirror and one-column correction matches the frozen heatmap decoder.
            features = merged(row['features'], row['flipped_features'])
            raw = candidate_peaks(maps, row['centers'].numpy(), row['scales'].numpy(), api[2])
            conditions = {'raw_nonjoint_head':raw}
            sweeps = {}
            for arm, m in classifiers.items():
                sweeps[arm] = {}
                for margin in cv.SETTINGS['margins']:
                    points = annotate(raw,row,features,m,s,api[2],margin)
                    sweeps[arm][str(margin)] = points
                    counts[arm][str(margin)]['raw'] += len(points)
                    counts[arm][str(margin)]['retained'] += sum(p['candidate_retained'] for p in points)
                conditions[arm] = sweeps[arm][str(cv.SETTINGS['display_margin'])]
            outputs[i] = dict(index=i,clip=task['clip'],frame=task['frame'],conditions=conditions,
                margin_sweeps=sweeps,role='development_only_not_independent_test',
                identity_verified=False, independent_accuracy=None, clinical_angles=None,risk_warning=None)
            if i in external_regions:
                diagnostic[i] = {}
                for name, points in conditions.items():
                    diagnostic[i][name] = dict(raw_near_AI_head_patch=sum(
                        any(np.linalg.norm(np.asarray(p['xy'])-np.array([x,y])) <= r for x,y,r,_ in external_regions[i])
                        for p in points), retained_near_AI_head_patch=sum(
                        p.get('candidate_retained',True) and any(np.linalg.norm(np.asarray(p['xy'])-np.array([x,y])) <= r
                        for x,y,r,_ in external_regions[i]) for p in points))
    summary = dict(settings=cv.SETTINGS,training= {k:v for k,v in doc.items() if k!='contract'},
        weak_label_training_fit_only=fit, development_candidate_counts=counts,
        development_frames=len(outputs), development_clips=2,new_independent_athlete_groups=0,
        old_vs_new_exact_feature_cache_checks=matching,external_AI_head_diagnostics=diagnostic,
        actual_main_optimizer_updates={arm:100 for arm in cv.ARMS},
        trainable_parameters={arm:sum(p.numel() for p in m.parameters()) for arm,m in classifiers.items()},
        new_full_backbone_forwards=0, head_cached_pair_forwards=len(outputs)*2,
        no_new_video_download=True,independent_accuracy=None, default_pipeline_changed=False,
        identity_verified=False,clinical_angles=None,risk_warning=None,
        caveat='Retention is not precision/recall. AI training labels and development head patches are not independent GT.')
    return prov,summary,outputs


def report(a):
    prov,summary,outputs=results(a)
    packet=read(a.source/'packet.json')
    files=[]
    for i,doc in outputs.items():
        name=a.output/f'external_{i:03d}.json';atomic_json(name,doc);files.append(name)
        if i in old.previous.SETTINGS['external_indices']:
            name=a.output/f'comparison_{i:03d}.jpg'
            comparison(np.asarray(Image.open(packet['tasks'][i]['image']).convert('RGB')),doc['conditions']).save(name,quality=95)
            files.append(name)
    atomic_json(a.output/'summary.json',summary);files.append(a.output/'summary.json')
    atomic_json(a.output/'report_manifest.json',dict(contract=prov,
        files={p.name:digest(p) for p in files}))
    print('training fit',summary['weak_label_training_fit_only'],flush=True)
    print('development retention',summary['development_candidate_counts'],flush=True)


def defaults():
    p=old.defaults()
    p.add_argument('--negative',type=Path,default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/nonjoint_v1'))
    p.set_defaults(output=Path('output/candidate_validator_v1'),arm='linear')
    next(x for x in p._actions if x.dest=='arm').choices=cv.ARMS
    return p


if __name__=='__main__':
    p=defaults();a=p.parse_args()
    if a.limit is not None and a.limit<1:p.error('Positive limit required')
    folder=a.output/a.arm if a.stage=='train' else a.output
    folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:dict(prepare=prepare,train=train,report=report)[a.stage](a)
    finally:lock.unlink()
