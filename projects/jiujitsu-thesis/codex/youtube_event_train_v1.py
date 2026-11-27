"""Bounded real-video AI-weak training; no independent accuracy or deployment."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from heel_hook_event_model_v1 import EventHead
from heel_hook_event_learning_v1 import safe_notifications
from heel_hook_event_model_smoke_v1 import fingerprint
from youtube_event_weak_v1 import weak_targets, verify_groups, weak_loss
from recovery_probe import atomic_json
from heel_setup_geometry_probe_v1 import read, sha, write

SETTINGS = dict(steps=60, checkpoint_every=15, seed=721, learning_rate=.003,
                weight_decay=.001, grad_clip=1., hidden=32, weak_weight=.35,
                encoder_frozen=True, final_checkpoint_fixed=True,
                calibrated=False, independent_accuracy=None)
ARMS = ('global', 'global_dense', 'shuffled_label_control')


def save_checkpoint(path, payload):
    partial = path.with_suffix('.partial')
    with partial.open('wb') as file:
        torch.save(payload, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)


def run(inputs, features, output):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    source = read(inputs / 'plan.json')
    for name, digest in read(inputs / 'receipt.json')['files'].items():
        if sha(inputs / name) != digest:
            raise ValueError('Inputs or weak labels changed')
    feature_receipt = read(features / 'receipt.json')
    for name, digest in feature_receipt['files'].items():
        if sha(features / name) != digest:
            raise ValueError('Frozen features changed')
    labels = read(inputs / 'weak_labels_snapshot.json')
    verify_groups(labels['clips'])
    windows = read(inputs / 'windows.json')
    y = np.array([w['weak_targets'] for w in windows], np.float32)
    weights = np.array([w['weak_weights'] for w in windows], np.float32)
    for clip in labels['clips']:
        indices = [i for i, w in enumerate(windows) if w['clip'] == clip['key']]
        expected_y, expected_weight = weak_targets([windows[i]['source_center_s'] for i in indices], clip, labels)
        if not np.array_equal(y[indices], expected_y) or not np.array_equal(weights[indices], expected_weight):
            raise ValueError('Weak mask no longer reconstructs')
    if set(labels['enabled_events']) != {'heel_hook_grip_visible'} or weights[:, [0, 2, 3]].any():
        raise ValueError('Only observed weak grip pilot is enabled; tap/other classes must abstain')
    train_clips = [c for c in labels['clips'] if c['role'] == 'weak_train']
    groups = set(c['group'] for c in train_clips)
    if len(groups) != 1:
        raise ValueError('This bounded pilot expects one explicit training source group')
    selected = np.flatnonzero(weights[:, 1] > 0)
    if not np.any(y[selected, 1] == 1) or not np.any(y[selected, 1] == 0):
        raise ValueError('Weak positive and negative support required')
    shuffled = y.copy()
    shuffled[selected, 1] = np.random.default_rng(20261005).permutation(y[selected, 1])
    output.mkdir(parents=True, exist_ok=True)
    frozen = dict(settings=SETTINGS, input_receipt_sha256=sha(inputs / 'receipt.json'),
                  feature_receipt_sha256=sha(features / 'receipt.json'), arms=list(ARMS),
                  label_origin=labels['label_origin'], independent_ground_truth=False,
                  source_training_groups=sorted(groups), source_roles=verify_groups(labels['clips']),
                  torch=torch.__version__, optimizer_device='cpu',
                  code_hashes={n: sha(Path(__file__).with_name(n)) for n in
                               ('youtube_event_train_v1.py', 'youtube_event_weak_v1.py', 'heel_hook_event_model_v1.py')},
                  labels_frozen_before_new_scores=True, no_test_tuning=True,
                  enabled_events=labels['enabled_events'], clinical_warning=False)
    write(output / 'plan.json', frozen)
    plan_sha = sha(output / 'plan.json')
    results, all_scores = [], []
    new_steps = 0
    for arm in ARMS:
        arm_dir = output / arm
        arm_dir.mkdir(exist_ok=True)
        data = np.load(features / ('global_dense.npy' if arm == 'global_dense' else 'global_rgb.npy'), allow_pickle=False)
        target = shuffled if arm == 'shuffled_label_control' else y
        torch.manual_seed(SETTINGS['seed'])
        model = EventHead(data.shape[1], SETTINGS['hidden'])
        optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS['learning_rate'], weight_decay=SETTINGS['weight_decay'])
        tensor = torch.from_numpy(data)
        target_tensor, weight_tensor = torch.from_numpy(target), torch.from_numpy(weights)
        clip_positions = [[i for i, w in enumerate(windows) if w['clip'] == c['key']] for c in train_clips]

        def loss_on_train():
            losses = [weak_loss(model(tensor[pos][None]), target_tensor[pos][None], weight_tensor[pos][None]) for pos in clip_positions]
            return torch.stack(losses).mean()

        initial = float(loss_on_train().detach())
        progress_path = arm_dir / 'progress.json'
        progress = read(progress_path) if progress_path.exists() else dict(plan_sha256=plan_sha, step=0, checkpoint=None, checkpoint_sha256=None, losses=[])
        if progress['plan_sha256'] != plan_sha:
            raise ValueError('Resume plan changed')
        if progress['step']:
            checkpoint = arm_dir / progress['checkpoint']
            if sha(checkpoint) != progress['checkpoint_sha256']:
                raise ValueError('Checkpoint hash mismatch before deserialization')
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if state['plan_sha256'] != plan_sha or state['arm'] != arm or state['step'] != progress['step']:
                raise ValueError('Wrong weak model state')
            model.load_state_dict(state['model'], strict=True)
            optimizer.load_state_dict(state['optimizer'])
        for step in range(progress['step'], SETTINGS['steps']):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_on_train()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS['grad_clip'])
            optimizer.step()
            new_steps += 1
            progress['losses'].append(float(loss.detach()))
            progress['step'] = step + 1
            if progress['step'] % SETTINGS['checkpoint_every'] == 0:
                name = f"weak_step_{progress['step']:03d}.pt"
                save_checkpoint(arm_dir / name, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     plan_sha256=plan_sha, arm=arm, step=progress['step'],
                     purpose='AI_weak_development_pilot_not_validated_detector', supported_events=labels['enabled_events']))
                progress['checkpoint'] = name
                progress['checkpoint_sha256'] = sha(arm_dir / name)
                atomic_json(progress_path, progress)
        model.eval()
        final = float(loss_on_train().detach())
        scores = np.zeros((len(windows),), np.float32)
        for clip in labels['clips']:
            indices = [i for i, w in enumerate(windows) if w['clip'] == clip['key']]
            with torch.inference_mode():
                probabilities = torch.sigmoid(model(tensor[indices][None]))[0].numpy()
            if safe_notifications(probabilities, calibrated=False, event_model_trained=True)['notifications']:
                raise ValueError('Weak uncalibrated scores became production notifications')
            scores[indices] = probabilities[:, 1]
        records = [dict(key=w['key'], clip=w['clip'], role=w['role'], source_center_s=w['source_center_s'],
                        weak_grip_score=float(score), score_is_calibrated=False,
                        tap_score=None, other_event_scores=None, notifications=[], independent_ground_truth=False)
                   for w, score in zip(windows, scores)]
        write(arm_dir / 'scores.json', records)
        result = dict(arm=arm, input_size=data.shape[1], parameters=sum(p.numel() for p in model.parameters()),
                      initial_weak_training_loss=initial, final_weak_training_loss=final,
                      steps=60, parameter_fingerprint=fingerprint(model),
                      final_checkpoint=progress['checkpoint'], final_checkpoint_sha256=progress['checkpoint_sha256'],
                      trained_event='weak_grip_hypothesis_only', trained_tap=False,
                      semantic_accuracy=None, clinical_warning=None,
                      control_only=arm == 'shuffled_label_control')
        write(arm_dir / 'summary.json', result)
        results.append(result)
        all_scores.append(records)
    for path, digest in source['protected_before'].items():
        if sha(Path(path)) != digest:
            raise ValueError('Existing labels or base model changed')
    summary = dict(status='real_YouTube_AI_weak_head_training_complete_not_validated', arms=results,
                   original_weak_optimizer_steps=180, supervised_expert_training_steps=0,
                   weak_positive_windows=int(np.count_nonzero(weights[:, 1] > 0) - np.count_nonzero((weights[:, 1] > 0) & (y[:, 1] == 0))),
                   weak_negative_windows=int(np.count_nonzero((weights[:, 1] > 0) & (y[:, 1] == 0))),
                   unlabeled_probe_windows=sum(w['role'] != 'weak_train' for w in windows),
                   independent_ground_truth=False, independently_measured_accuracy=None,
                   calibrated=False, trained_tap=False, production_notifications=0,
                   note='Training loss on AI estimates is not detection accuracy; same-source/position/background/time shortcuts remain')
    write(output / 'summary.json', summary)
    write(output / 'receipt.json', dict(plan_sha256=plan_sha, summary_sha256=sha(output / 'summary.json'),
          final_models={r['arm']: r['final_checkpoint_sha256'] for r in results},
          scores={arm: sha(output / arm / 'scores.json') for arm in ARMS},
          independent_ground_truth=False, production_model_promoted=False))
    print(dict(new_weak_optimizer_steps_this_run=new_steps, expert_GT_training_steps=0, independent_accuracy=None))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running.lock'
    with lock.open('x') as file:
        file.write(str(os.getpid()))
    try:
        run(args.inputs, args.features, args.output)
    finally:
        lock.unlink()
