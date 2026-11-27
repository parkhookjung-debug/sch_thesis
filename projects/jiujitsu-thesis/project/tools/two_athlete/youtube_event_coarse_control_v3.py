"""Additional uniform-coarse control, disclosed as added after initial spatial results."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from heel_hook_event_model_v1 import EventHead
from heel_hook_event_model_smoke_v1 import fingerprint
from heel_setup_geometry_probe_v1 import read, sha, write
from recovery_probe import atomic_json
from youtube_event_train_v1 import save_checkpoint
from youtube_event_spatial_data_v3 import tutorial
from youtube_event_spatial_train_v3 import objective, score, records
from youtube_event_spatial_v3 import SETTINGS
from youtube_event_diversity_v2 import weak_diagnostic


class CoarseUniformHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = EventHead(512, SETTINGS['hidden'])

    def forward(self, global_features, region_features):
        if (global_features.shape != (len(region_features), 512) or region_features.shape != (len(global_features), 6, 512)
                or not torch.isfinite(global_features).all() or not torch.isfinite(region_features).all()
                or torch.any(torch.linalg.vector_norm(global_features, dim=1) < 1e-8)
                or torch.any(torch.linalg.vector_norm(region_features, dim=2) < 1e-8)):
            raise ValueError('Finite nonzero six-region inputs required')
        regions = torch.nn.functional.normalize(region_features, dim=2)
        attention = torch.full(regions.shape[:2], 1/6, dtype=regions.dtype, device=regions.device)
        pooled = torch.nn.functional.normalize((regions * attention[..., None]).sum(1), dim=1)
        context = torch.nn.functional.normalize(global_features, dim=1)
        mixed = torch.nn.functional.normalize(SETTINGS['global_context_weight'] * context +
                                              (1 - SETTINGS['global_context_weight']) * pooled, dim=1)
        return self.head(mixed[:, None])[:, 0], attention


def run(phase):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    labels, windows, y, weights, arrays = tutorial(phase)
    global_features, regions = (torch.from_numpy(arrays[k]) for k in ('global_features', 'coarse'))
    targets, weight_tensor = torch.from_numpy(y), torch.from_numpy(weights)
    source = read(phase / 'inputs/plan.json')
    output = phase / 'coarse_uniform_control'
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'plan.json', dict(settings=SETTINGS, input_receipt_sha256=sha(phase / 'inputs/receipt.json'),
          added_after_initial_spatial_results=True, reason='Separate crop geometry from attention/capacity effects',
          no_hyperparameter_search=True, no_independent_test=True, torch=torch.__version__,
          code_sha256=sha(Path(__file__)), independent_accuracy=None))
    plan_sha = sha(output / 'plan.json')
    results, new_steps = [], 0
    for job in source['folds']:
        folder = output / job['name']
        folder.mkdir(exist_ok=True)
        torch.manual_seed(SETTINGS['seed'])
        model = CoarseUniformHead()
        optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS['learning_rate'], weight_decay=SETTINGS['weight_decay'])
        progress_path = folder / 'progress.json'
        progress = read(progress_path) if progress_path.exists() else dict(plan_sha256=plan_sha, step=0, losses=[], checkpoint=None, checkpoint_sha256=None)
        if progress['plan_sha256'] != plan_sha:
            raise ValueError('Control resume plan changed')
        if progress['step']:
            checkpoint = output / progress['checkpoint']
            if sha(checkpoint) != progress['checkpoint_sha256']:
                raise ValueError('Control checkpoint changed')
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if state['step'] != progress['step'] or state['fold'] != job['name'] or state['plan_sha256'] != plan_sha:
                raise ValueError('Wrong control checkpoint')
            model.load_state_dict(state['model'], strict=True)
            optimizer.load_state_dict(state['optimizer'])
        for step in range(progress['step'], 60):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, global_features, regions, targets, weight_tensor, windows, labels, job['train_groups'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS['grad_clip'])
            optimizer.step()
            progress['losses'].append(float(loss.detach()))
            progress['step'] = step + 1
            new_steps += 1
            if progress['step'] % 15 == 0:
                checkpoint = folder / f"weak_step_{progress['step']:03d}.pt"
                save_checkpoint(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    step=progress['step'], fold=job['name'], plan_sha256=plan_sha,
                    purpose='AI_weak_development_pilot_not_validated_detector', route='spatial_coarse_control_v3'))
                progress['checkpoint'] = str(checkpoint.relative_to(output))
                progress['checkpoint_sha256'] = sha(checkpoint)
                atomic_json(progress_path, progress)
        scores, attention = score(model, global_features, regions)
        write(folder / 'scores.json', records(scores, attention, windows))
        held = np.array([w['source_group'] == job['held_group'] for w in windows])
        result = dict(fold=job['name'], arm='coarse_uniform', held_group=job['held_group'], parameters=22884,
                      final_weak_loss=float(objective(model, global_features, regions, targets, weight_tensor,
                                            windows, labels, job['train_groups']).detach()),
                      checkpoint=progress['checkpoint'], checkpoint_sha256=progress['checkpoint_sha256'],
                      parameter_fingerprint=fingerprint(model), original_optimizer_steps=60,
                      held_diagnostic=weak_diagnostic(scores[held], y[held, 1], weights[held, 1]),
                      independent_accuracy=None, production_model_promoted=False)
        write(folder / 'summary.json', result)
        results.append(result)
    write(output / 'summary.json', dict(models=results, original_optimizer_steps=180,
          added_after_initial_results=True, independent_accuracy=None, production_model_promoted=False))
    print(dict(new_control_optimizer_steps_this_run=new_steps, independent_accuracy=None))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    args = parser.parse_args()
    folder = args.phase / 'coarse_uniform_control'
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / '.running.lock'
    with lock.open('x') as file:
        file.write('uniform coarse control')
    try:
        run(args.phase)
    finally:
        lock.unlink()
