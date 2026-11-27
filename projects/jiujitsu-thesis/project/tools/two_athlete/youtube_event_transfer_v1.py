"""Apply weak grip heads to prior competition features; no event GT or alerts."""
import argparse
from pathlib import Path
import numpy as np
import torch
from heel_hook_event_model_v1 import EventHead
from heel_hook_event_learning_v1 import safe_notifications
from heel_setup_geometry_probe_v1 import read, sha, write


def transfer(training, output):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    base = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
    old = base / 'heel_hook_rgb_tiles_v1'
    source = read(old / 'inputs_ready/input_plan.json')
    windows = read(old / 'inputs_ready/windows.json')
    analysis = read(old / 'features/analysis_receipt.json')
    matrix_path = old / 'features/comparison_inputs.npz'
    if sha(matrix_path) != analysis['comparison_inputs_sha256']:
        raise ValueError('Existing competition RGB changed')
    output.mkdir(parents=True, exist_ok=True)
    provenance = {}
    with np.load(matrix_path, allow_pickle=False) as matrices:
        for arm, matrix in (('global', 'global_rgb'), ('global_dense', 'global_dense')):
            summary = read(training / arm / 'summary.json')
            checkpoint = training / arm / summary['final_checkpoint']
            if sha(checkpoint) != summary['final_checkpoint_sha256']:
                raise ValueError('Weak model changed')
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if state['purpose'] != 'AI_weak_development_pilot_not_validated_detector':
                raise ValueError('Wrong model route')
            data = torch.from_numpy(matrices[matrix])
            model = EventHead(data.shape[1]).eval()
            model.load_state_dict(state['model'], strict=True)
            rows = []
            for clip in source['clips']:
                indices = [i for i, w in enumerate(windows) if w['clip'] == clip['name']]
                with torch.inference_mode():
                    probabilities = torch.sigmoid(model(data[indices][None]))[0].numpy()
                if safe_notifications(probabilities, calibrated=False, event_model_trained=True)['notifications']:
                    raise ValueError('Uncalibrated weak scores became alerts')
                rows.extend(dict(key=windows[i]['key'], clip=clip['name'], source_group=clip['source_group'],
                                 source_center_s=clip['source_range'][0] + (windows[i]['start_s'] + windows[i]['end_s']) / 2,
                                 clip_center_s=(windows[i]['start_s'] + windows[i]['end_s']) / 2,
                                 weak_grip_score=float(probabilities[offset, 1]), role='development_transfer_not_test',
                                 independent_ground_truth=False, score_calibrated=False,
                                 tap_score=None, notifications=[]) for offset, i in enumerate(indices))
            write(output / (arm + '_scores.json'), rows)
            provenance[arm] = dict(checkpoint_sha256=sha(checkpoint), records_sha256=sha(output / (arm + '_scores.json')))
    write(output / 'receipt.json', dict(models=provenance, input_feature_sha256=sha(matrix_path),
          temporal_windows=74, trained_tap=False, independent_event_accuracy=None, production_notifications=0,
          code_sha256=sha(Path(__file__)), new_optimizer_steps=0))
    print('Weak heads applied to 74 competition windows; calibration/GT absent; no alerts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    transfer(args.training, args.output)
