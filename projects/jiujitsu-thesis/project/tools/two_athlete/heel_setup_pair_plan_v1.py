"""Build separate native-PTS inference plans without changing reviewed packets."""
import argparse
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from heel_setup_geometry_probe_v1 import read, sha, write


def prepare(packet_dir, intake, output, stride=6):
    packet = read(packet_dir / 'packet.json')
    source = intake / 'source.mp4'
    timing = read(intake / 'timestamps.json')
    if sha(source) != packet['source_sha256'] or timing['sha256'] != sha(source):
        raise ValueError('Source mismatch')
    if output.exists() or not 1 <= stride <= 12:
        raise ValueError('New output and bounded stride required')
    output.mkdir(parents=True)
    shutil.copyfile(packet_dir / 'packet.json', output / 'packet.json')
    (output / 'analysis_frames').mkdir()
    first, last = packet['source_first_frame'], packet['source_last_frame']
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    tasks, deltas, previous = [], [], None
    try:
        for index in range(first, last + 1):
            ok, image = cap.read()
            if not ok:
                raise ValueError('Incomplete decode')
            h, w = image.shape[:2]
            if abs(w / h - 16 / 9) > .01:
                raise ValueError('This plan only supports landscape 16:9, not stretched portrait')
            image = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
            if previous is not None:
                deltas.append({'frame': index, 'mean_gray_change': float(np.abs(gray - previous).mean())})
            previous = gray
            if (index - first) % stride:
                continue
            key = f'f_{index}'
            path = output / 'analysis_frames' / f'{key}.png'
            ok, png = cv2.imencode('.png', image)
            if not ok:
                raise ValueError('PNG encode failed')
            png.tofile(str(path))
            tasks.append(dict(key=key, frame=index, source_pts_s=timing['frames'][index]['pts_s'],
                              time_s=timing['frames'][index]['pts_s'] - packet['source_start_s'],
                              image_sha256=sha(path)))
    finally:
        cap.release()
    write(output / 'plan.json', dict(packet_id=packet['packet_id'], stride_native_frames=stride,
          tasks=tasks, packet_path=str(packet_dir.resolve()), source_sha256=sha(source),
          developer_selection=True, training_steps=0, labels_used_for_training=False))
    write(output / 'raw_screen_review.json', dict(packet_id=packet['packet_id'],
          review_type='developer raw screening, not expert event labels',
          sampled_frames_seen=True, native_cut_free_verified=False,
          maximum_native_gray_change=max(deltas, key=lambda x:x['mean_gray_change']),
          transition_candidates=sorted(deltas, key=lambda x:-x['mean_gray_change'])[:5]))
    print(json.dumps(dict(samples=len(tasks), duration_s=packet['duration_s'],
                         cut_diagnostic=max(deltas, key=lambda x:x['mean_gray_change']))))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--packet', type=Path, required=True)
    p.add_argument('--intake', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stride', type=int, default=6)
    a = p.parse_args()
    prepare(a.packet, a.intake, a.output, a.stride)
