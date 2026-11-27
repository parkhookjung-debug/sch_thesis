"""Untrained real-feature forward checks only; refuse optimization/alerts."""
import argparse
from pathlib import Path
import numpy as np
import torch
from heel_hook_event_model_v1 import EventHead, masked_loss
from heel_hook_event_learning_v1 import safe_notifications
from heel_setup_geometry_probe_v1 import read, sha, write


def run(inputs, output):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    receipt = read(inputs / 'receipt.json')
    for name, digest in receipt['files'].items():
        if sha(inputs / name) != digest:
            raise ValueError('Prepared data changed')
    summary = read(inputs / 'summary.json')
    if summary['readiness']['ready'] or summary['observed_event_targets']:
        raise ValueError('This bounded probe handles untrained/current-unknown inputs only')
    timeline = read(inputs / 'timeline.json')
    y = torch.from_numpy(np.load(inputs / 'event_targets.npy', allow_pickle=False))
    mask = torch.from_numpy(np.load(inputs / 'event_mask.npy', allow_pickle=False))
    results = []
    for arm, shape in summary['arms'].items():
        torch.manual_seed(721)
        model = EventHead(shape[1]).eval()
        data = np.load(inputs / (arm + '.npy'), allow_pickle=False)
        output_windows = 0
        for clip in sorted(set(r['clip'] for r in timeline)):
            positions = [r['index'] for r in timeline if r['clip'] == clip]
            with torch.inference_mode():
                logits = model(torch.from_numpy(data[positions])[None])
                probabilities = torch.sigmoid(logits)[0].numpy()
            if logits.shape != (1, len(positions), 4) or not torch.isfinite(logits).all():
                raise ValueError('Temporal head shape/finite check failed')
            if safe_notifications(probabilities)['notifications']:
                raise ValueError('Untrained events escaped abstention gate')
            try:
                masked_loss(logits, y[positions][None], mask[positions][None])
            except ValueError as error:
                if 'No observed event supervision' not in str(error):
                    raise
            else:
                raise ValueError('Unknown-only inputs accepted as optimization targets')
            output_windows += len(positions)
        results.append(dict(arm=arm, input_size=shape[1], hidden=32,
                            parameters=sum(p.numel() for p in model.parameters()),
                            forward_windows=output_windows, event_channels=4,
                            actual_event_notifications=0, probabilities_not_published=True))
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'summary.json', dict(status='common_head_shape_checks_and_abstention_passed',
          arms=results, real_feature_forward_windows=sum(r['forward_windows'] for r in results),
          real_BJJ_optimizer_steps=0, trained_model_saved=False,
          semantic_accuracy=None, semantic_event_notifications=0, clinical_warning=None))
    write(output / 'receipt.json', dict(input_receipt_sha256=sha(inputs / 'receipt.json'),
          summary_sha256=sha(output / 'summary.json'), torch=torch.__version__,
          code_hashes={n: sha(Path(__file__).with_name(n)) for n in
                      ('heel_hook_event_learning_probe_v1.py', 'heel_hook_event_model_v1.py')},
          untrained=True))
    print('Five heads / three clips / 370 window forwards; real optimization0; all notifications abstained')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.output)
