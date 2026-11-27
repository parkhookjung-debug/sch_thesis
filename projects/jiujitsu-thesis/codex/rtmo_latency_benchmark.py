"""ABBA CPU threading microbenchmark with output equivalence checks, not live camera FPS."""
import argparse
import gc
import importlib.metadata
import platform
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import onnxruntime as ort

from environment_pose_probe import read_image, RTMO_SHA, verify_vendor
from recovery_probe import read, digest, atomic_json
from rtmo_probe import decode, VENDOR_COMMIT


def run(root, output):
    common = root/'data/derived/two_athlete'
    planpath = common/'upper_sequence_frames_v1/sequence_plan.json'
    plan = read(planpath)
    vendor, modelpath = common/'vendor/rtmlib', common/'models/rtmo_l_body7_640/end2end.onnx'
    verify_vendor(vendor, VENDOR_COMMIT)
    if digest(modelpath) != RTMO_SHA:
        raise ValueError('Changed model')
    selected = [c['observations'][i]['task'] for c in plan['clips'] for i in (0, 4, 8, 12, 16, 20)]
    for t in selected:
        if digest(Path(t['image'])) != t['image_sha256']:
            raise ValueError('Changed image')
    contract = dict(plan_sha256=digest(planpath), model_sha256=RTMO_SHA, vendor_commit=VENDOR_COMMIT,
                    code_sha256=digest(Path(__file__)), order=[0, 4, 4, 0], selected=selected,
                    warmups_per_block=3, cpu=platform.processor(), logical_cpus=__import__('os').cpu_count(),
                    packages={x: importlib.metadata.version(x) for x in ('onnxruntime', 'numpy', 'opencv-python')})
    output.mkdir(parents=True, exist_ok=True)
    cp = output/'checkpoint.json'
    if cp.exists():
        saved = read(cp)
        if saved['contract'] != contract:
            raise ValueError('Changed benchmark contract')
        for name, sha in saved['files'].items():
            if digest(output/name) != sha:
                raise ValueError('Changed benchmark artifact')
        if saved['status'] == 'complete':
            print('Completed benchmark verified without inference.')
            return
    else:
        if any(output.iterdir()):
            raise ValueError('Nonempty output')
        shutil.copyfile(__file__, output/Path(__file__).name)
        saved = dict(contract=contract, status='in_progress', completed=[], files={Path(__file__).name: digest(output/Path(__file__).name)})
        atomic_json(cp, saved)
    sys.path.insert(0, str(vendor))
    from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    images = [read_image(t['image']) for t in selected]
    model = RTMO(str(modelpath), model_input_size=(640, 640), backend='onnxruntime', device='cpu')
    for block, threads in enumerate(contract['order']):
        if block in saved['completed']:
            continue
        del model.session
        gc.collect()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        model.session = ort.InferenceSession(str(modelpath), sess_options=options, providers=['CPUExecutionProvider'])
        for _ in range(3):
            actual, ratio = model.preprocess(images[0])
            model.inference(actual)
        rows = []
        for i, frame in enumerate(images):
            start = time.perf_counter()
            actual, ratio = model.preprocess(frame)
            raw = model.inference(actual)
            candidates = decode(raw, ratio, [0, 0], multiclass_nms)
            elapsed = time.perf_counter()-start
            name = f'b{block}_{i:02d}.npz'
            np.savez_compressed(output/name, dets=raw[0], poses=raw[1])
            saved['files'][name] = digest(output/name)
            rows.append(dict(index=i, elapsed_s=elapsed, candidates=candidates))
        name = f'block_{block}.json'
        atomic_json(output/name, dict(threads=threads, rows=rows))
        saved['files'][name] = digest(output/name)
        saved['completed'].append(block)
        atomic_json(cp, saved)
        print(f'block {block}: threads={threads}, median={np.median([r["elapsed_s"] for r in rows]):.4f}s', flush=True)
    stats = {}
    for threads in (0, 4):
        times = [r['elapsed_s'] for b, mode in enumerate(contract['order']) if mode == threads for r in read(output/f'block_{b}.json')['rows']]
        stats[str(threads)] = dict(n=len(times), median_ms=float(np.median(times)*1000), p95_ms=float(np.percentile(times,95)*1000),
                                  mean_ms=float(np.mean(times)*1000), sustainable_compute_fps=1/float(np.mean(times)))
    comparisons = []
    for b in (1, 2, 3):
        baseline, other = read(output/'block_0.json')['rows'], read(output/f'block_{b}.json')['rows']
        for i in range(len(images)):
            with np.load(output/f'b0_{i:02d}.npz') as a, np.load(output/f'b{b}_{i:02d}.npz') as c:
                diffs = {k: float(np.max(np.abs(a[k]-c[k]))) for k in ('dets', 'poses')}
            same_count = len(baseline[i]['candidates']) == len(other[i]['candidates'])
            coordinate_delta = None
            if same_count and baseline[i]['candidates']:
                coordinate_delta = max(float(np.max(np.abs(np.asarray(x['raw_xy'])-np.asarray(y['raw_xy']))))
                                       for x,y in zip(baseline[i]['candidates'], other[i]['candidates']))
            comparisons.append(dict(block=b, index=i, raw_max_abs_difference=diffs, same_candidate_count=same_count,
                                    decoded_ordered_coordinate_max_difference_px=coordinate_delta))
    atomic_json(output/'summary.json', dict(stats=stats, comparisons=comparisons,
                timed_forwards=96, warmup_forwards=12, scope='preprocess + ONNX CPU forward + decode; no capture, tracking, warning, queue, display or file IO',
                note='ABBA development microbenchmark on one host, NOT an accuracy or live warning validation.'))
    saved['files']['summary.json'] = digest(output/'summary.json')
    saved['status'] = 'complete'
    atomic_json(cp, saved)
    print(stats, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.output)
