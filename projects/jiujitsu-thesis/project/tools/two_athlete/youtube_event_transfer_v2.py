"""Competition development comparison for capacity-matched weak models; alerts disabled."""
import argparse
from pathlib import Path
import numpy as np
import torch
from heel_hook_event_model_v1 import EventHead
from heel_hook_event_learning_v1 import safe_notifications
from youtube_event_diversity_v2 import ARMS, head_logits
from heel_setup_geometry_probe_v1 import read, sha, write


def transfer(training, output):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    root = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    source = root / 'heel_hook_rgb_tiles_v1'
    matrix = source / 'features/comparison_inputs.npz'
    if sha(matrix) != read(source / 'features/analysis_receipt.json')['comparison_inputs_sha256']:
        raise ValueError('Competition features changed')
    plan = read(source / 'inputs_ready/input_plan.json')
    windows = read(source / 'inputs_ready/windows.json')
    with np.load(matrix, allow_pickle=False) as features:
        tensor = torch.from_numpy(features['global_rgb'].copy())
    output.mkdir(parents=True, exist_ok=True)
    models = {}
    for arm in ARMS:
        summary = read(training / 'all_sources' / arm / 'summary.json')
        checkpoint = training / summary['checkpoint']
        if sha(checkpoint) != summary['checkpoint_sha256']:
            raise ValueError('Weak head changed')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['purpose'] != 'AI_weak_development_pilot_not_validated_detector' or state['route'] != 'diversity_v2':
            raise ValueError('Wrong model route')
        model = EventHead(512).eval()
        model.load_state_dict(state['model'], strict=True)
        records = []
        for clip in plan['clips']:
            pos = [i for i, w in enumerate(windows) if w['clip'] == clip['name']]
            with torch.inference_mode():
                probabilities = torch.sigmoid(head_logits(model, tensor[pos], arm)).numpy()
            if safe_notifications(probabilities, calibrated=False, event_model_trained=True)['notifications']:
                raise ValueError('Uncalibrated weak scores became alerts')
            records.extend(dict(key=windows[i]['key'], clip=clip['name'],
                source_center_s=clip['source_range'][0] + (windows[i]['start_s'] + windows[i]['end_s']) / 2,
                weak_grip_score=float(probabilities[j, 1]), role='development_transfer_not_test',
                independent_ground_truth=False, calibrated=False, tap_score=None, notifications=[])
                for j, i in enumerate(pos))
        path = output / (arm + '_scores.json')
        write(path, records)
        models[arm] = dict(checkpoint_sha256=sha(checkpoint), scores_sha256=sha(path))
    previous = root / 'youtube_event_weak_v1/transfer/global_scores.json'
    write(output / 'prior_single_source_scores.json', read(previous))
    write(output / 'receipt.json', dict(models=models, competition_feature_sha256=sha(matrix),
          prior_scores_sha256=sha(previous), temporal_windows=74, independent_accuracy=None,
          calibrated=False, trained_tap=False, production_alerts=0, new_optimizer_steps=0,
          code_sha256=sha(Path(__file__))))
    print('Three weak models compared on 74 development competition windows; no GT/alerts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    transfer(args.training, args.output)
