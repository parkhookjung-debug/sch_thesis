"""Fixed spatial ablations with weak source-held diagnostics and resumable heads."""
import argparse
from pathlib import Path
import numpy as np
import torch
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_hook_event_model_smoke_v1 import fingerprint
from youtube_event_train_v1 import save_checkpoint
from recovery_probe import atomic_json
from youtube_event_weak_v1 import weak_loss
from youtube_event_diversity_v2 import weak_diagnostic
from youtube_event_spatial_v3 import ARMS, SETTINGS, priority
from youtube_event_spatial_model_v3 import SpatialHead
from youtube_event_spatial_data_v3 import prepare, tutorial, ROOT


def objective(model, global_features, regions, targets, weights, windows, labels, train_groups):
    groups = []
    for group in train_groups:
        losses = []
        for clip in labels['clips']:
            if clip['role'] == 'weak_train' and clip['group'] == group:
                pos = [i for i, w in enumerate(windows) if w['clip'] == clip['key']]
                logits, _ = model(global_features[pos], regions[pos])
                losses.append(weak_loss(logits, targets[pos], weights[pos]))
        if not losses:
            raise ValueError('Training group lacks observed weak support')
        groups.append(torch.stack(losses).mean())
    return torch.stack(groups).mean()


def score(model, global_features, regions):
    model.eval()
    with torch.inference_mode():
        logits, attention = model(global_features, regions)
    return torch.sigmoid(logits)[:, 1].numpy(), attention.numpy()


def records(scores, attention, windows):
    return [dict(key=w['key'], clip=w['clip'], source_group=w['source_group'], role=w['role'],
                 source_center_s=w['source_center_s'], weak_grip_score=float(p),
                 region_weights=a.tolist(), region_priority=priority(a),
                 independent_ground_truth=False, calibrated=False, tap_score=None, notifications=[])
            for w, p, a in zip(windows, scores, attention)]


def run(phase):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    inputs = prepare(phase)
    labels, windows, y, weights, arrays = tutorial(phase)
    global_features = torch.from_numpy(arrays['global_features'])
    targets, weight_tensor = torch.from_numpy(y), torch.from_numpy(weights)
    regions = {name: torch.from_numpy(arrays[name]) for name in ('coarse', 'fine')}
    source = read(inputs / 'plan.json')
    output = phase / 'training'
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'plan.json', dict(settings=SETTINGS, arms=list(ARMS), folds=source['folds'],
          input_receipt_sha256=sha(inputs / 'receipt.json'),
          fine_feature_receipt_sha256=sha(phase / 'features/tutorial/receipt.json'),
          torch=torch.__version__, same_capacity_coarse_and_fine_attention=True,
          uniform_and_attention_capacity_different=True, all_source_groups_development_used=True,
          independent_ground_truth=False, optimizer_includes_competition=False,
          code_hashes={n: sha(Path(__file__).with_name(n)) for n in
                      ('youtube_event_spatial_train_v3.py', 'youtube_event_spatial_model_v3.py',
                       'youtube_event_spatial_v3.py', 'youtube_event_spatial_data_v3.py')}))
    plan_sha = sha(output / 'plan.json')
    results, new_steps = [], 0
    for job in source['folds']:
        for arm in ARMS:
            folder = output / job['name'] / arm
            folder.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(SETTINGS['seed'])
            model = SpatialHead(arm)
            optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS['learning_rate'], weight_decay=SETTINGS['weight_decay'])
            data = regions['coarse' if arm == 'coarse_attention' else 'fine']
            initial = float(objective(model, global_features, data, targets, weight_tensor,
                                     windows, labels, job['train_groups']).detach())
            progress_path = folder / 'progress.json'
            progress = read(progress_path) if progress_path.exists() else dict(plan_sha256=plan_sha, step=0,
                        checkpoint=None, checkpoint_sha256=None, losses=[])
            if progress['plan_sha256'] != plan_sha:
                raise ValueError('Checkpoint plan changed')
            if progress['step']:
                checkpoint = output / progress['checkpoint']
                if sha(checkpoint) != progress['checkpoint_sha256']:
                    raise ValueError('Checkpoint changed')
                state = torch.load(checkpoint, map_location='cpu', weights_only=True)
                if state['arm'] != arm or state['fold'] != job['name'] or state['step'] != progress['step'] or state['plan_sha256'] != plan_sha:
                    raise ValueError('Wrong checkpoint identity')
                model.load_state_dict(state['model'], strict=True)
                optimizer.load_state_dict(state['optimizer'])
            for step in range(progress['step'], SETTINGS['steps']):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model, global_features, data, targets, weight_tensor, windows, labels, job['train_groups'])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS['grad_clip'])
                optimizer.step()
                progress['losses'].append(float(loss.detach()))
                progress['step'] = step + 1
                new_steps += 1
                if progress['step'] % SETTINGS['checkpoint_every'] == 0:
                    checkpoint = folder / f"weak_step_{progress['step']:03d}.pt"
                    save_checkpoint(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        step=progress['step'], arm=arm, fold=job['name'], plan_sha256=plan_sha,
                        purpose='AI_weak_development_pilot_not_validated_detector', route='spatial_v3'))
                    progress['checkpoint'] = str(checkpoint.relative_to(output))
                    progress['checkpoint_sha256'] = sha(checkpoint)
                    atomic_json(progress_path, progress)
            scores, attention = score(model, global_features, data)
            write(folder / 'scores.json', records(scores, attention, windows))
            held = np.array([w['source_group'] == job['held_group'] for w in windows])
            final = float(objective(model, global_features, data, targets, weight_tensor,
                                   windows, labels, job['train_groups']).detach())
            result = dict(fold=job['name'], arm=arm, train_groups=job['train_groups'], held_group=job['held_group'],
                          parameters=sum(p.numel() for p in model.parameters()), initial_weak_loss=initial,
                          final_weak_loss=final, original_optimizer_steps=60,
                          checkpoint=progress['checkpoint'], checkpoint_sha256=progress['checkpoint_sha256'],
                          parameter_fingerprint=fingerprint(model),
                          held_diagnostic=weak_diagnostic(scores[held], y[held, 1], weights[held, 1]),
                          all_weak_diagnostic=weak_diagnostic(scores, y[:, 1], weights[:, 1]),
                          mean_attention_entropy=float(np.mean(-np.sum(attention * np.log(np.maximum(attention, 1e-9)), axis=1))),
                          distinct_priority_windows=sum(priority(a)['priority_distinct'] for a in attention),
                          attention_is_not_part_localization=True, independent_accuracy=None,
                          calibrated=False, trained_tap=False, notifications=[], production_model_promoted=False)
            write(folder / 'summary.json', result)
            results.append(result)
            print(job['name'] + '/' + arm + ': fixed step60 complete', flush=True)
    old = ROOT / 'youtube_event_diversity_v2/training'
    baselines = []
    for job in source['folds']:
        folder = old / job['name'] / 'window_reset'
        summary = read(folder / 'summary.json')
        records_path = folder / 'scores.json'
        if sha(records_path) != read(old / 'receipt.json')['files'][str(records_path.relative_to(old))]:
            raise ValueError('Baseline scores changed')
        baselines.append(dict(fold=job['name'], held_group=job['held_group'],
                        parameters=summary['parameters'], held_diagnostic=summary['diagnostics']['held_source'],
                        all_weak_diagnostic=summary['diagnostics']['all_weak_labels'],
                        baseline_scores_sha256=sha(records_path), independent_accuracy=None))
    if any(sha(Path(p)) != h for p, h in source['protected_before'].items()):
        raise ValueError('Protected reviews/previous models changed')
    write(output / 'summary.json', dict(models=results, reused_global_baselines=baselines,
          original_optimizer_steps=540, original_fitted_models=9, existing_labels_unchanged=True,
          weak_positive=36, weak_negative=54, unknown_windows=214, windows=304,
          semantic_part_localization_accuracy=None, independent_accuracy=None,
          calibrated=False, trained_tap=False, production_model_promoted=False, notifications=[]))
    write(output / 'receipt.json', dict(plan_sha256=plan_sha,
          files={str(p.relative_to(output)): sha(p) for p in sorted(output.rglob('*'))
          if p.is_file() and p.name in ('summary.json', 'scores.json')},
          fingerprints={r['fold'] + '/' + r['arm']: r['parameter_fingerprint'] for r in results},
          independent_accuracy=None, production_model_promoted=False))
    print(dict(new_optimizer_steps_this_run=new_steps, new_labels=0, independent_accuracy=None))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    args = parser.parse_args()
    folder = args.phase / 'training'
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / '.running.lock'
    with lock.open('x') as file:
        file.write('weak spatial head training')
    try:
        run(args.phase)
    finally:
        lock.unlink()
