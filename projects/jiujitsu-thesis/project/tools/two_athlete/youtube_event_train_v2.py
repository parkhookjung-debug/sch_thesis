"""Capacity-matched diversity ablations and weak-only leave-session diagnostics."""
import argparse
from pathlib import Path
import numpy as np
import torch
from heel_hook_event_model_v1 import EventHead
from heel_hook_event_model_smoke_v1 import fingerprint
from heel_setup_geometry_probe_v1 import read, sha, write
from recovery_probe import atomic_json
from youtube_event_train_v1 import save_checkpoint
from youtube_event_weak_v1 import weak_loss, weak_targets
from youtube_event_diversity_v2 import ARMS, SETTINGS, folds, head_logits, prototype_contrast, weak_diagnostic


def validate(inputs, features):
    for folder in (inputs, features):
        for name, digest in read(folder / 'receipt.json')['files'].items():
            if sha(folder / name) != digest:
                raise ValueError('Frozen inputs/features changed')
    if read(features / 'plan.json')['input_receipt_sha256'] != sha(inputs / 'receipt.json'):
        raise ValueError('Features belong to another preparation')
    labels, windows = read(inputs / 'weak_labels_snapshot.json'), read(inputs / 'windows.json')
    y = np.array([w['weak_targets'] for w in windows], np.float32)
    weights = np.array([w['weak_weights'] for w in windows], np.float32)
    for clip in labels['clips']:
        pos = [i for i, w in enumerate(windows) if w['clip'] == clip['key']]
        expected_y, expected_weight = weak_targets([windows[i]['source_center_s'] for i in pos], clip, labels)
        if not np.array_equal(y[pos], expected_y) or not np.array_equal(weights[pos], expected_weight):
            raise ValueError('AI weak masks no longer reconstruct')
    if weights[:, [0, 2, 3]].any():
        raise ValueError('Unenabled event supervision')
    return labels, windows, y, weights


def objective(model, tensor, targets, weights, windows, labels, train_groups, arm):
    group_losses = []
    observed_indices = []
    observed_groups = []
    for group in train_groups:
        clip_losses = []
        for clip in labels['clips']:
            if clip['role'] != 'weak_train' or clip['group'] != group:
                continue
            pos = [i for i, w in enumerate(windows) if w['clip'] == clip['key']]
            clip_losses.append(weak_loss(head_logits(model, tensor[pos], arm), targets[pos], weights[pos]))
            observed = [i for i in pos if float(weights[i, 1]) > 0]
            observed_indices.extend(observed)
            observed_groups.extend([group] * len(observed))
        if not clip_losses:
            raise ValueError('Empty training group')
        group_losses.append(torch.stack(clip_losses).mean())
    fit = torch.stack(group_losses).mean()
    contrast = (prototype_contrast(model, tensor[observed_indices], targets[observed_indices, 1], observed_groups)
                if arm == 'window_cross_source' else fit * 0)
    return fit + SETTINGS['contrast_coefficient'] * contrast, fit, contrast


def score_clips(model, tensor, windows, labels, arm):
    scores = np.zeros(len(windows), np.float32)
    model.eval()
    for clip in labels['clips']:
        pos = [i for i, w in enumerate(windows) if w['clip'] == clip['key']]
        with torch.inference_mode():
            scores[pos] = torch.sigmoid(head_logits(model, tensor[pos], arm))[:, 1].numpy()
    return scores


def records(scores, windows):
    return [dict(key=w['key'], clip=w['clip'], source_group=w['source_group'], role=w['role'],
                 source_center_s=w['source_center_s'], weak_grip_score=float(p),
                 independent_ground_truth=False, score_calibrated=False, tap_score=None,
                 notifications=[]) for w, p in zip(windows, scores)]


def run(inputs, features, output):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    labels, windows, y, weights = validate(inputs, features)
    source = read(inputs / 'plan.json')
    tensor = torch.from_numpy(np.load(features / 'global_rgb.npy', allow_pickle=False))
    targets, weight_tensor = torch.from_numpy(y), torch.from_numpy(weights)
    if tensor.shape != (len(windows), 512):
        raise ValueError('All ablations require the same global RGB512 features')
    jobs = folds(labels['clips'])
    output.mkdir(parents=True, exist_ok=True)
    frozen = dict(settings=SETTINGS, input_receipt_sha256=sha(inputs / 'receipt.json'),
                  feature_receipt_sha256=sha(features / 'receipt.json'), folds=jobs, arms=list(ARMS),
                  torch=torch.__version__, same_input_and_parameter_count=True,
                  independent_ground_truth=False, clinical_warning=False, no_score_based_tuning=True,
                  labels_fixed_before_new_scores=True,
                  code_hashes={n: sha(Path(__file__).with_name(n)) for n in
                               ('youtube_event_train_v2.py', 'youtube_event_diversity_v2.py',
                                'youtube_event_weak_v1.py', 'heel_hook_event_model_v1.py')})
    write(output / 'plan.json', frozen)
    plan_sha = sha(output / 'plan.json')
    summaries = []
    new_steps = 0
    for job in jobs:
        for arm in ARMS:
            folder = output / job['name'] / arm
            folder.mkdir(parents=True, exist_ok=True)
            if arm == 'window_cross_source' and len(job['train_groups']) < 2:
                original_folder = folder.with_name('window_reset')
                original = read(original_folder / 'summary.json')
                alias = dict(original, arm=arm, alias_of='window_reset', actual_optimizer_steps=0,
                             checkpoint=original['checkpoint'],
                             reason='Only one training domain; cross-source contrast has no pairs')
                write(folder / 'summary.json', alias)
                write(folder / 'scores.json', read(original_folder / 'scores.json'))
                summaries.append(alias)
                continue
            torch.manual_seed(SETTINGS['seed'])
            model = EventHead(512, SETTINGS['hidden'])
            optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS['learning_rate'], weight_decay=SETTINGS['weight_decay'])
            initial = [float(v.detach()) for v in objective(model, tensor, targets, weight_tensor,
                        windows, labels, job['train_groups'], arm)]
            progress_path = folder / 'progress.json'
            progress = (read(progress_path) if progress_path.exists() else
                        dict(plan_sha256=plan_sha, step=0, checkpoint=None, checkpoint_sha256=None, fit_losses=[], contrast_losses=[]))
            if progress['plan_sha256'] != plan_sha:
                raise ValueError('Resume plan changed')
            if progress['step']:
                path = output / progress['checkpoint']
                if sha(path) != progress['checkpoint_sha256']:
                    raise ValueError('Resume checkpoint changed')
                state = torch.load(path, map_location='cpu', weights_only=True)
                if (state['plan_sha256'] != plan_sha or state['fold'] != job['name']
                        or state['arm'] != arm or state['step'] != progress['step']):
                    raise ValueError('Wrong checkpoint identity')
                model.load_state_dict(state['model'], strict=True)
                optimizer.load_state_dict(state['optimizer'])
            for step in range(progress['step'], SETTINGS['steps']):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss, fit, contrast = objective(model, tensor, targets, weight_tensor, windows,
                                               labels, job['train_groups'], arm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS['grad_clip'])
                optimizer.step()
                new_steps += 1
                progress['fit_losses'].append(float(fit.detach()))
                progress['contrast_losses'].append(float(contrast.detach()))
                progress['step'] = step + 1
                if progress['step'] % SETTINGS['checkpoint_every'] == 0:
                    path = folder / f"weak_step_{progress['step']:03d}.pt"
                    save_checkpoint(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                         plan_sha256=plan_sha, fold=job['name'], arm=arm, step=progress['step'],
                         purpose='AI_weak_development_pilot_not_validated_detector', route='diversity_v2'))
                    progress['checkpoint'] = str(path.relative_to(output))
                    progress['checkpoint_sha256'] = sha(path)
                    atomic_json(progress_path, progress)
            scores = score_clips(model, tensor, windows, labels, arm)
            write(folder / 'scores.json', records(scores, windows))
            held = np.array([w['source_group'] == job['held_group'] for w in windows])
            diagnostics = dict(held_source=weak_diagnostic(scores[held], y[held, 1], weights[held, 1]),
                               all_weak_labels=weak_diagnostic(scores, y[:, 1], weights[:, 1]))
            final = [float(v.detach()) for v in objective(model, tensor, targets, weight_tensor,
                       windows, labels, job['train_groups'], arm)]
            result = dict(fold=job['name'], arm=arm, train_groups=job['train_groups'], held_group=job['held_group'],
                          input_size=512, parameters=sum(p.numel() for p in model.parameters()),
                          actual_optimizer_steps=60, initial_objective=initial, final_objective=final,
                          parameter_fingerprint=fingerprint(model), checkpoint=progress['checkpoint'],
                          checkpoint_sha256=progress['checkpoint_sha256'], diagnostics=diagnostics,
                          independent_accuracy=None, calibrated=False, trained_tap=False,
                          production_model_promoted=False, alias_of=None)
            write(folder / 'summary.json', result)
            summaries.append(result)
            print(job['name'] + '/' + arm + ': completed fixed step60; not independently validated', flush=True)
    previous = Path('D:/Assign/JIUJITSU/data/derived/two_athlete/youtube_event_weak_v1/training/global')
    prior_summary = read(previous / 'summary.json')
    checkpoint = previous / prior_summary['final_checkpoint']
    if sha(checkpoint) != prior_summary['final_checkpoint_sha256']:
        raise ValueError('Previous model changed')
    prior = EventHead(512).eval()
    prior.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'], strict=True)
    prior_scores = score_clips(prior, tensor, windows, labels, 'sequence')
    write(output / 'prior_single_source_scores.json', records(prior_scores, windows))
    for path, digest in source['protected_before'].items():
        if sha(Path(path)) != digest:
            raise ValueError('Protected prior review/model changed')
    write(output / 'summary.json', dict(models=summaries, original_optimizer_steps=420,
          original_fitted_models=7, redundant_one_domain_contrast_runs_skipped=2,
          windows=len(windows), weak_positive=int(np.sum((weights[:, 1] > 0) & (y[:, 1] == 1))),
          weak_negative=int(np.sum((weights[:, 1] > 0) & (y[:, 1] == 0))),
          unknown_windows=int(np.sum(weights[:, 1] == 0)), input_size=512, parameters=22884,
          independent_accuracy=None, calibrated=False, trained_tap=False, notifications=[],
          status='source_group_development_diagnostics_not_independent_evaluation'))
    write(output / 'receipt.json', dict(plan_sha256=plan_sha,
          files={str(p.relative_to(output)): sha(p) for p in sorted(output.rglob('*'))
                 if p.is_file() and p.name in ('summary.json', 'scores.json', 'prior_single_source_scores.json')},
          model_fingerprints={r['fold'] + '/' + r['arm']: r['parameter_fingerprint'] for r in summaries},
          independent_ground_truth=False, production_model_promoted=False))
    print(dict(new_optimizer_steps_this_run=new_steps, independent_accuracy=None, notifications=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running.lock'
    with lock.open('x') as file:
        file.write('weak diversity training')
    try:
        run(args.inputs, args.features, args.output)
    finally:
        lock.unlink()
