"""Four spatial heads on prior competition footage; no optimization or event GT."""
import argparse
from pathlib import Path
import numpy as np
import torch
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_hook_event_learning_v1 import safe_notifications
from youtube_event_spatial_v3 import ARMS, priority
from youtube_event_spatial_model_v3 import SpatialHead
from youtube_event_coarse_control_v3 import CoarseUniformHead
from youtube_event_spatial_data_v3 import competition, ROOT


def transfer(phase):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    plan, windows, arrays = competition(phase)
    tensors = {k: torch.from_numpy(v) for k, v in arrays.items()}
    output = phase / 'transfer'
    output.mkdir(parents=True, exist_ok=True)
    models = {}
    for arm in (*ARMS, 'coarse_uniform'):
        if arm == 'coarse_uniform':
            training = phase / 'coarse_uniform_control'
            folder = training / 'all_sources'
            model = CoarseUniformHead().eval()
        else:
            training = phase / 'training'
            folder = training / 'all_sources' / arm
            model = SpatialHead(arm).eval()
        summary = read(folder / 'summary.json')
        checkpoint = training / summary['checkpoint']
        if sha(checkpoint) != summary['checkpoint_sha256']:
            raise ValueError('Spatial head changed')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['purpose'] != 'AI_weak_development_pilot_not_validated_detector':
            raise ValueError('Wrong model purpose')
        model.load_state_dict(state['model'], strict=True)
        data = tensors['coarse' if arm.startswith('coarse') else 'fine']
        with torch.inference_mode():
            logits, attention = model(tensors['global_features'], data)
            probabilities = torch.sigmoid(logits).numpy()
        if safe_notifications(probabilities, calibrated=False, event_model_trained=True)['notifications']:
            raise ValueError('Uncalibrated weak scores became alerts')
        clip_meta = {c['name']: c for c in plan['clips']}
        rows = []
        for i, window in enumerate(windows):
            clip = clip_meta[window['clip']]
            a = attention[i].numpy()
            rows.append(dict(key=window['key'], clip=window['clip'],
                        source_center_s=clip['source_range'][0] + (window['start_s'] + window['end_s']) / 2,
                        weak_grip_score=float(probabilities[i, 1]), region_weights=a.tolist(),
                        region_priority=priority(a), role='development_transfer_not_test',
                        independent_ground_truth=False, calibrated=False, tap_score=None, notifications=[]))
        path = output / (arm + '_scores.json')
        write(path, rows)
        models[arm] = dict(checkpoint_sha256=sha(checkpoint), scores_sha256=sha(path))
    previous = ROOT / 'youtube_event_diversity_v2/transfer/window_reset_scores.json'
    write(output / 'global_baseline_scores.json', read(previous))
    write(output / 'receipt.json', dict(models=models, global_baseline_sha256=sha(previous),
          fine_feature_receipt_sha256=sha(phase / 'features/competition/receipt.json'),
          windows=74, new_optimizer_steps=0, independent_accuracy=None, calibrated=False,
          trained_tap=False, notifications=[], code_sha256=sha(Path(__file__))))
    print('Four spatial models applied to74 competition windows; independent accuracy/part localization unavailable')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    transfer(parser.parse_args().phase)
