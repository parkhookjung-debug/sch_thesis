"""Re-infer the first changed-crop frame of each clip, not an accuracy test."""
import argparse
import os
from pathlib import Path
import shutil

import numpy as np

from flow_roi_experiment import load_packet, runtime_contract, make_model, infer_task
from flow_roi_pose import ARMS
from recovery_probe import read, digest, atomic_json


def run(args):
    packet = load_packet(args.packet, args.root)
    cp = read(args.comparison/'checkpoint.json')
    if cp['status'] != 'complete' or runtime_contract(args, packet) != cp['contract']:
        raise ValueError('Changed completed inference contract')
    contract = dict(packet_sha256=digest(args.packet), comparison_sha256=digest(args.comparison/'checkpoint.json'),
                    code_sha256=digest(Path(__file__)), tolerance=1e-5)
    path = args.output/'verification.json'
    if path.exists():
        report = read(path)
        if report['contract'] != contract or digest(args.output/'runner_snapshot.py') != contract['code_sha256']:
            raise ValueError('Changed verification')
        print('Verification already complete; additional model load/forward 0'); return
    selected = []
    for clip in dict.fromkeys(t['clip'] for t in packet['tasks']):
        t = next((t for t in packet['tasks'] if t['clip'] == clip and any(s['flow_box'] != s['detector_box'] for s in t['slots'])), None)
        if t is not None:
            selected.append(t)
    model = make_model(args) if selected else None
    results, forwards = [], 0
    for t in selected:
        saved_path = args.comparison/f'case_{t["index"]:03d}.json'
        if digest(saved_path) != cp['files'][saved_path.name]:
            raise ValueError('Changed saved prediction')
        old, new = read(saved_path), infer_task(model, t)
        if old['task'] != new['task'] or old['pose_forwards'] != new['pose_forwards']:
            raise ValueError('Different replay inputs')
        xy_error, score_error = 0., 0.
        for a, b in zip(old['outputs'], new['outputs']):
            for arm in ARMS:
                xy_error = max(xy_error, float(np.abs(np.asarray(a[arm]['xy'])-b[arm]['xy']).max()))
                score_error = max(score_error, float(np.abs(np.asarray(a[arm]['scores'])-b[arm]['scores']).max()))
        if max(xy_error, score_error) > contract['tolerance']:
            raise ValueError('Re-inferred prediction differs')
        forwards += new['pose_forwards']
        results.append(dict(clip=t['clip'], frame=t['frame'], slots=len(t['slots']),
                            new_forwards=new['pose_forwards'], max_xy_error_px=xy_error,
                            max_raw_score_error=score_error))
        print('Re-inferred', t['clip'], t['frame'], xy_error, score_error, flush=True)
    shutil.copyfile(Path(__file__), args.output/'runner_snapshot.py')
    atomic_json(path, dict(contract=contract, selection='first changed-input-box frame per clip, not output-selected',
        frames=results, new_pose_forwards=forwards, identity_correctness_verified=False,
        accuracy=None, training_updates=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--packet', type=Path, required=True); p.add_argument('--comparison', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', type=Path, default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/models/rtmw_dw_x_l_384x288/end2end.onnx'))
    p.add_argument('--vendor', type=Path, default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/vendor/rtmlib'))
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output/'.running.lock'; fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode('ascii')); os.close(fd); run(args)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
