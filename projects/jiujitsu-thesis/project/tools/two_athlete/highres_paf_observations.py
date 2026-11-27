"""Same author model/preprocessing at height 736; immutable observation source."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

from recovery_probe import atomic_json, digest, read
from torso_temporal import validate_progress
from torso_paf_probe import MODEL_SHA

CODE = ('highres_paf_observations.py', 'torso_paf_probe.py', 'torso_temporal.py',
        'temporal_flow_probe.py', 'recovery_probe.py')


def run(args):
    common = args.root/'data/derived/two_athlete'
    source = common/'torso_temporal_observations_v1'
    source_cp = read(source/'progress.json')
    validate_progress(source, source_cp)
    if source_cp['status'] != 'complete':
        raise ValueError('Incomplete source')
    vendor = common/'vendor/lightweight-openpose'
    hashes = read(common/'torso_paf_v1/progress.json')['provenance']['vendor_python_hashes']
    for name, sha in hashes.items():
        if digest(vendor/name) != sha:
            raise ValueError('Changed author code: '+name)
    model_path = common/'models/lightweight_openpose_370000.pth'
    if digest(model_path) != MODEL_SHA:
        raise ValueError('Changed model')
    provenance = dict(observations=digest(source/'progress.json'), model_sha256=MODEL_SHA,
                      author_code=hashes, height=736, stride=8, upsample=4, cpu_threads=4,
                      code={n: digest(Path(__file__).with_name(n)) for n in CODE},
                      packages={n: importlib.metadata.version(n) for n in ('torch', 'numpy', 'opencv-python')})
    output = args.output
    cp_path = output/'progress.json'
    if cp_path.exists():
        cp = read(cp_path)
        if cp['provenance'] != provenance:
            raise ValueError('Changed inputs; use new output')
        validate_progress(output, cp)
        if cp['status'] == 'complete':
            print('Completed 42 high-resolution observations verified without inference')
            return
    else:
        if any(p.name != '.running.lock' for p in output.iterdir()):
            raise ValueError('Nonempty output')
        cp = dict(provenance=provenance, completed=[], files={}, status='in_progress')
        for n in CODE:
            shutil.copyfile(Path(__file__).with_name(n), output/n)
            cp['files'][n] = digest(output/n)
        atomic_json(cp_path, cp)
    import torch
    sys.path.insert(0, str(vendor))
    from models.with_mobilenet import PoseEstimationWithMobileNet
    from demo import infer_fast
    torch.set_num_threads(4)
    model = PoseEstimationWithMobileNet().eval()
    weights = torch.load(model_path, map_location='cpu', weights_only=True)['state_dict']
    target = model.state_dict()
    if any(k not in weights or weights[k].shape != v.shape for k, v in target.items()):
        raise ValueError('Missing model weights')
    if any(k not in target and not k.startswith(('refinement_stages.1.', 'refinement_stages.2.')) for k in weights):
        raise ValueError('Unexpected model keys')
    model.load_state_dict({k: weights[k] for k in target}, strict=True)
    inputs = []
    def capture(module, values):
        value = values[0].detach().cpu().numpy()[0].transpose(1, 2, 0)
        inputs.append(np.rint(value*256+128).clip(0, 255).astype(np.uint8))
    hook = model.register_forward_pre_hook(capture)
    try:
        for i in range(len(cp['completed']), min(42, len(cp['completed'])+args.batch_size)):
            record = read(source/f'frame_{i:03d}.json')
            frame = cv2.imread(str(source/record['image']))
            inputs.clear()
            with torch.inference_mode():
                heatmaps, pafs, scale, pad = infer_fast(model, frame, 736, 8, 4, True)
            if len(inputs) != 1 or not np.isfinite(heatmaps).all() or not np.isfinite(pafs).all():
                raise ValueError('Invalid model output')
            names = [f'raw_{i:03d}.npz', f'input_{i:03d}.png']
            np.savez_compressed(output/names[0], heatmaps=heatmaps, pafs=pafs, scale=scale, pad=pad)
            if not cv2.imwrite(str(output/names[1]), inputs[0]):
                raise ValueError('Input image write failed')
            for n in names:
                cp['files'][n] = digest(output/n)
            cp['completed'].append(i)
            atomic_json(cp_path, cp)
            print(f'High-resolution observation {i+1}/42, maps={heatmaps.shape}', flush=True)
    finally:
        hook.remove()
    if len(cp['completed']) == 42:
        cp['status'] = 'complete'
        atomic_json(cp_path, cp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=14, choices=range(1, 43))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output/'.running.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode('ascii'))
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
