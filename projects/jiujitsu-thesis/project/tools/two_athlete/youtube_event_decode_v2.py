"""Bounded native-index selection, with exact arithmetic-run compression."""
import subprocess
import numpy as np
from youtube_event_screen_v1 import FFMPEG


def selection_runs(indices):
    if not indices or any(not isinstance(i, (int, np.integer)) or i < 0 for i in indices):
        raise ValueError('Nonempty nonnegative native frame indices required')
    indices = sorted(set(int(i) for i in indices))
    runs, offset = [], 0
    while offset < len(indices):
        start = indices[offset]
        if offset + 2 < len(indices) and indices[offset + 1] - start == indices[offset + 2] - indices[offset + 1]:
            stride = indices[offset + 1] - start
            end = offset + 2
            while end + 1 < len(indices) and indices[end + 1] - indices[end] == stride:
                end += 1
            runs.append((start, indices[end], stride))
            offset = end + 1
        else:
            runs.append((start, start, 1))
            offset += 1
    return runs


def decode(source, indices):
    runs = selection_runs(indices)
    result_frames = {}
    for offset in range(0, len(runs), 48):
        subset = runs[offset:offset + 48]
        wanted = [i for start, end, step in subset for i in range(start, end + 1, step)]
        terms = [f'eq(n,{start})' if start == end else
                 f'between(n,{start},{end})*not(mod(n-{start},{step}))' for start, end, step in subset]
        filters = "select='" + '+'.join(terms) + "',scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2"
        result = subprocess.run([str(FFMPEG), '-v', 'error', '-threads', '2', '-i', str(source),
                                '-vf', filters, '-frames:v', str(len(wanted)), '-fps_mode', 'passthrough',
                                '-an', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'],
                               capture_output=True, timeout=180)
        if result.returncode or len(result.stdout) != len(wanted) * 640 * 360 * 3:
            raise ValueError('Bounded native RGB decode failed: ' + result.stderr.decode('utf-8', errors='replace')[-600:])
        arrays = np.frombuffer(result.stdout, np.uint8).reshape(len(wanted), 360, 640, 3)
        result_frames.update(zip(wanted, arrays))
    if set(result_frames) != set(indices):
        raise ValueError('Frame selection changed')
    return result_frames
