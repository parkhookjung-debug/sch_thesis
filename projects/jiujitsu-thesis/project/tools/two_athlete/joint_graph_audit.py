"""Recompute graph contracts, compare replay hashes, and render all observations."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import joint_ownership_graph as graph
from recovery_probe import atomic_json, digest, read
from torso_temporal import validate_progress


def verified(folder, expected):
    cp = read(folder/'progress.json')
    validate_progress(folder, cp, expected)
    if cp['status'] != 'complete':
        raise ValueError('Incomplete packet')
    return cp


def audit(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use empty audit output')
    args.output.mkdir(parents=True, exist_ok=True)
    low, high = verified(args.low, 2), verified(args.high, 2)
    direct = verified(args.direct, 2)
    if low != direct:
        raise ValueError('Split and direct differ')
    for name in low['files']:
        if digest(args.low/name) != digest(args.direct/name):
            raise ValueError('Replay mismatch')
    verified(args.raw_high, 42)
    common = args.root/'data/derived/two_athlete'
    observations = common/'torso_temporal_observations_v1'
    verified(observations, 42)
    results = {}
    for label, folder in (('low', args.low), ('high', args.high)):
        all_counts = []
        for clip in range(2):
            records = [read(folder/f'frame_{i:03d}.json') for i in range(clip*21, (clip+1)*21)]
            frames = [r['graph'] for r in records]
            counts = Counter()
            for mode in ('spatial', 'temporal'):
                result = graph.decode(frames, mode == 'temporal')
                for i, r in enumerate(records):
                    if r[mode] != result['decisions'][i] or r[mode+'_selected'] != result['selected'][i]:
                        raise ValueError('Replay decision mismatch')
                    approved = []
                    for slot, d in enumerate(r[mode]):
                        if d['measurement_eligible'] or d['identity_verified']:
                            raise ValueError('Unexpected approval')
                        if d['xy'] is not None:
                            option = frames[i]['options'][slot][d['option']-1]
                            if d['xy'] != option['xy']:
                                raise ValueError('Synthetic or altered joint')
                            if not all(e['supported'] for e in option['limb_evidence']):
                                raise ValueError('Unsupported leg')
                            if not all(graph.exclusive(option, other, frames[i]['conflict_radius']) for other in approved):
                                raise ValueError('Duplicate ownership')
                            approved.append(option)
                            counts[mode+'_unverified_legs'] += 1
                            counts[mode+'_'+d['reason']] += 1
                        counts[mode+'_opportunities'] += 1
                    if mode == 'temporal':
                        counts['frames_without_any_leg_pool'] += not any(frames[i]['diagnostics']['whole_leg_pool'].values())
            all_counts.append(dict(counts))
        results[label] = all_counts
    # Verify actual captured network inputs against the author's preprocessing.
    for i in range(42):
        obs = read(observations/f'frame_{i:03d}.json')
        bgr = cv2.imread(str(observations/obs['image']))
        captured = cv2.imread(str(args.raw_high/f'input_{i:03d}.png'))
        with np.load(args.raw_high/f'raw_{i:03d}.npz', allow_pickle=False) as raw:
            scale, pad = float(raw['scale']), raw['pad'].astype(int)
            resized = cv2.resize(bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            expected = cv2.copyMakeBorder(resized, int(pad[0]), int(pad[2]), int(pad[1]), int(pad[3]),
                                          cv2.BORDER_CONSTANT, value=(128, 128, 128))
            if not np.array_equal(captured, expected):
                raise ValueError('Actual input mismatch')
            if raw['heatmaps'].shape[:2] != (captured.shape[0]//2, captured.shape[1]//2):
                raise ValueError('Map coordinate mismatch')
    for label, folder in (('low', args.low), ('high', args.high)):
        for page in range(7):
            sheet = Image.new('RGB', (1440, 1320), 'white')
            for k in range(6):
                i = page*6+k
                with Image.open(folder/f'compare_{i:03d}.jpg') as pic:
                    pic.thumbnail((720, 440))
                    sheet.paste(pic, ((k%2)*720, (k//2)*440))
            sheet.save(args.output/f'{label}_sheet_{page}.jpg', quality=95)
    for clip in range(2):
        panels = []
        for i in range(clip*21, (clip+1)*21):
            panel = Image.new('RGB', (960, 620), 'white')
            for column, (label, folder) in enumerate((('368 input', args.low), ('736 input', args.high))):
                with Image.open(folder/f'compare_{i:03d}.jpg') as pic:
                    pic = pic.crop((960, 35, 1440, 840))
                    pic.thumbnail((480, 580))
                    panel.paste(pic, (column*480+(480-pic.width)//2, 35))
                ImageDraw.Draw(panel).text((column*480+8, 8), label+' | UNVERIFIED temporal graph', fill='black')
            panels.append(panel)
        panels[0].save(args.output/f'clip_{clip}_comparison.gif', save_all=True, append_images=panels[1:],
                       duration=300, loop=0, optimize=False)
    result = dict(counts=results, split_direct_equal=True, current_candidate_coordinates_exact=True,
                  duplicate_assignments=0, actual_inputs_checked=42, accuracy=None,
                  source_sha={label: digest(folder/'progress.json') for label, folder in
                              (('low', args.low), ('high', args.high), ('high_raw', args.raw_high))},
                  files={p.name: digest(p) for p in args.output.iterdir() if p.is_file()})
    atomic_json(args.output/'audit.json', result)
    print(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    for arg in ('low', 'high', 'direct', 'raw-high', 'output'):
        parser.add_argument('--'+arg, type=Path, required=True)
    audit(parser.parse_args())
