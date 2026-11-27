"""Actual step45 restart check for the fine attention head, without promoting it."""
import argparse
from pathlib import Path
import numpy as np
import torch
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_hook_event_model_smoke_v1 import fingerprint
from youtube_event_spatial_v3 import SETTINGS
from youtube_event_spatial_model_v3 import SpatialHead
from youtube_event_spatial_train_v3 import objective, score
from youtube_event_spatial_data_v3 import tutorial


def verify(phase, output):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    folder = phase / 'training/all_sources/fine_attention'
    summary = read(folder / 'summary.json')
    checkpoint = folder / 'weak_step_045.pt'
    protected = dict(checkpoint_sha256=sha(checkpoint), model_fingerprint=summary['parameter_fingerprint'],
                     input_receipt_sha256=sha(phase / 'inputs/receipt.json'),
                     fine_receipt_sha256=sha(phase / 'features/tutorial/receipt.json'),
                     scores_sha256=sha(folder / 'scores.json'), code_sha256=sha(Path(__file__)))
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / 'resume_verification.json'
    if receipt.exists():
        if read(receipt)['protected'] != protected:
            raise ValueError('Resume verification provenance changed')
        print('Completed spatial restart cache; new_optimizer_steps_this_run=0')
        return
    labels, windows, y, weights, arrays = tutorial(phase)
    global_features, regions = (torch.from_numpy(arrays[k]) for k in ('global_features', 'fine'))
    targets, weight_tensor = torch.from_numpy(y), torch.from_numpy(weights)
    groups = read(phase / 'inputs/plan.json')['folds'][-1]['train_groups']
    model = SpatialHead('fine_attention')
    optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS['learning_rate'], weight_decay=SETTINGS['weight_decay'])
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['step'] != 45 or state['arm'] != 'fine_attention' or state['fold'] != 'all_sources' or state['plan_sha256'] != sha(phase / 'training/plan.json'):
        raise ValueError('Wrong spatial resume identity')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    for _ in range(15):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, global_features, regions, targets, weight_tensor, windows, labels, groups)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS['grad_clip'])
        optimizer.step()
    probabilities, attention = score(model, global_features, regions)
    rows = read(folder / 'scores.json')
    expected_scores = np.array([r['weak_grip_score'] for r in rows], np.float32)
    expected_attention = np.array([r['region_weights'] for r in rows], np.float32)
    if (fingerprint(model) != summary['parameter_fingerprint'] or not np.array_equal(probabilities, expected_scores)
            or not np.array_equal(attention, expected_attention)):
        raise ValueError('Spatial restart differs from fixed step60 result')
    write(receipt, dict(protected=protected, restart_step=45, final_step=60,
          original_verification_steps=15, model_scores_attention_exact=True,
          independent_accuracy=None, production_model_promoted=False))
    print('Spatial model/scores/attention restart exact; new_optimizer_steps_this_run=15')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.phase, args.output)
