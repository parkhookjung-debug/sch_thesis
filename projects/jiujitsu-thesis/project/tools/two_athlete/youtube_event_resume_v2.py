"""Verify one actual diversity model restarts exactly from step45, without replacing it."""
import argparse
from pathlib import Path
import numpy as np
import torch
from heel_hook_event_model_v1 import EventHead
from heel_hook_event_model_smoke_v1 import fingerprint
from heel_setup_geometry_probe_v1 import read, sha, write
from youtube_event_train_v2 import validate, objective, score_clips
from youtube_event_diversity_v2 import SETTINGS, training_groups


def verify(inputs, features, training, output):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    arm = 'window_cross_source'
    folder = training / 'all_sources' / arm
    original = read(folder / 'summary.json')
    checkpoint = folder / 'weak_step_045.pt'
    protected = dict(input_receipt_sha256=sha(inputs / 'receipt.json'),
                     feature_receipt_sha256=sha(features / 'receipt.json'),
                     starting_checkpoint_sha256=sha(checkpoint), final_fingerprint=original['parameter_fingerprint'],
                     original_scores_sha256=sha(folder / 'scores.json'), code_sha256=sha(Path(__file__)))
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / 'resume_verification.json'
    if receipt.exists():
        if read(receipt)['protected'] != protected:
            raise ValueError('Resume verification provenance changed')
        print('Verified completed restart cache; new_optimizer_steps_this_run=0')
        return
    labels, windows, y, weights = validate(inputs, features)
    tensor = torch.from_numpy(np.load(features / 'global_rgb.npy', allow_pickle=False))
    targets, weight_tensor = torch.from_numpy(y), torch.from_numpy(weights)
    model = EventHead(512)
    optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS['learning_rate'], weight_decay=SETTINGS['weight_decay'])
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['step'] != 45 or state['arm'] != arm or state['fold'] != 'all_sources' or state['plan_sha256'] != sha(training / 'plan.json'):
        raise ValueError('Wrong restart identity')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    for _ in range(15):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = objective(model, tensor, targets, weight_tensor, windows, labels, training_groups(labels['clips']), arm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS['grad_clip'])
        optimizer.step()
    actual_scores = score_clips(model, tensor, windows, labels, arm)
    expected_scores = np.array([r['weak_grip_score'] for r in read(folder / 'scores.json')], np.float32)
    if fingerprint(model) != original['parameter_fingerprint'] or not np.array_equal(actual_scores, expected_scores):
        raise ValueError('Step45 restart differs from fixed step60 result')
    write(receipt, dict(protected=protected, restart_step=45, final_step=60,
          original_verification_optimizer_steps=15, parameter_and_scores_exact=True,
          independent_accuracy=None, production_model_promoted=False))
    print('Actual weak restart exact; new_optimizer_steps_this_run=15')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.inputs, args.features, args.training, args.output)
