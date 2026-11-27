"""Reparse saved PAF tensors without model inference and inspect actual inputs."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw
from recovery_probe import atomic_json, digest, read
from torso_paf_probe import to_image, to_map, verify


def run(args):
    root, output = args.root.resolve(), args.output.resolve()
    packet = root/'data/derived/two_athlete/torso_paf_v1'
    state = read(packet/'progress.json')
    verify(packet, state)
    if state['status'] != 'complete':
        raise ValueError('Incomplete inference packet')
    vendor = root/'data/derived/two_athlete/vendor/lightweight-openpose'
    for name, sha in state['provenance']['vendor_python_hashes'].items():
        if digest(vendor/name) != sha:
            raise ValueError('Changed parser vendor')
    sys.path.insert(0, str(vendor))
    from modules.keypoints import extract_keypoints, group_keypoints
    source_hash = digest(packet/'progress.json')
    files = ('torso_paf_audit.py', 'torso_paf_probe.py', 'recovery_probe.py')
    code_hashes = {n: digest(Path(__file__).with_name(n)) for n in files}
    done = output/'audit.json'
    if done.exists():
        old = read(done)
        if old['source_sha256'] != source_hash or old['code_hashes'] != code_hashes:
            raise ValueError('Changed audit source')
        for n, sha in {**old['code_hashes'], **old['files']}.items():
            if digest(output/n) != sha:
                raise ValueError('Changed audit artifact')
        print('Completed audit verified without inference or reparsing.')
        return
    if any(output.iterdir()):
        raise ValueError('Nonempty audit directory')
    canvas = Image.new('RGB', (1200, 1080), 'white')
    max_roundtrip = 0.
    max_input_error = 0.
    for i in range(12):
        with np.load(packet/f'case_{i:02d}.npz', allow_pickle=False) as arrays:
            count, typed = 0, []
            for j in range(18):
                count += extract_keypoints(arrays['heatmaps'][:, :, j].copy(), typed, count)
            entries, keypoints = group_keypoints(typed, arrays['pafs'])
            if not np.array_equal(entries, arrays['entries']) or not np.array_equal(keypoints, arrays['keypoints']):
                raise ValueError('Saved raw arrays do not reproduce official grouping')
            record = read(packet/f'case_{i:02d}.json')
            for entry, candidate in zip(entries, record['candidates']):
                for j, index in enumerate(entry[:18]):
                    if index < 0:
                        if candidate['xy_openpose18'][j] is not None:
                            raise ValueError('Invented missing joint')
                        continue
                    p = keypoints[int(index), :2]
                    q = to_image(p, float(arrays['scale']), arrays['pad'], arrays['crop'][:2])
                    np.testing.assert_allclose(q, candidate['xy_openpose18'][j], atol=1e-8, rtol=0)
                    restored = to_map(q, float(arrays['scale']), arrays['pad'], arrays['crop'][:2])
                    max_roundtrip = max(max_roundtrip, float(np.max(np.abs(p-restored))))
            png = Image.open(packet/f'case_{i:02d}_input.png').convert('RGB')
            reconstructed = (np.asarray(png)[:, :, ::-1].astype(float)-128)/256
            error = float(np.max(np.abs(reconstructed-arrays['model_input'][0].transpose(1, 2, 0))))
            if error > .5/256+1e-5:
                raise ValueError('Actual input preview differs from tensor')
            max_input_error = max(max_input_error, error)
            png.thumbnail((288, 315))
            x, y = (i % 4)*300, (i//4)*360
            canvas.paste(png, (x+(300-png.width)//2, y+36))
            d = ImageDraw.Draw(canvas)
            task = record['task']
            d.text((x+5, y+5), f"{i:02d} {task['video_id']} {task['frame']}", fill='black')
            d.text((x+5, y+20), record['condition']+' | actual network input', fill='black')
    canvas.save(output/'actual_inputs.jpg', quality=95)
    for name in files:
        shutil.copyfile(Path(__file__).with_name(name), output/name)
    audit = dict(source_sha256=source_hash, cases_reparsed=12, parser_outputs_exact=True,
                 coordinate_roundtrip_max_px=max_roundtrip, actual_input_max_error=max_input_error,
                 new_model_inferences=0, accuracy=None, code_hashes=code_hashes,
                 files={'actual_inputs.jpg': digest(output/'actual_inputs.jpg')})
    atomic_json(done, audit)
    print(audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('data/derived/two_athlete/torso_paf_audit_v1'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)
