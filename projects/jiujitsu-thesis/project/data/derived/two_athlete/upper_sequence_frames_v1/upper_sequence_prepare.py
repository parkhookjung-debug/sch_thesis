"""Prepare four fixed development windows; reuse only pixel-identical cached starts."""
import argparse
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw

from environment_pose_probe import read_image, RTMO_SHA
from recovery_probe import read, digest, atomic_json

WINDOWS = ((18, 'gym_seated'), (22, 'gym_inverted'),
           (24, 'competition_referee'), (25, 'competition_merged'))


def prepare(root, output):
    common = root/'data/derived/two_athlete'
    portable = common/'environment_review_v1/portable_plan.json'
    previous = read(portable)
    cache = common/'environment_pose_v1/rtmo'
    checkpoint = read(cache/'checkpoint.json')
    if checkpoint['status'] != 'complete' or checkpoint['provenance']['model_sha256'] != RTMO_SHA:
        raise ValueError('Unexpected frozen RTMO cache')
    if (output/'sequence_plan.json').exists():
        raise ValueError('Prepared output already exists; do not overwrite')
    output.mkdir(parents=True, exist_ok=True)
    tasks, clips, files = [], [], {}
    for old_index, name in WINDOWS:
        old = previous['tasks'][old_index]
        folder = root/'data/derived/environment_video_batch_v2'/old['video_id']
        receipt = read(folder/'receipt.json')
        source, timestamps = folder/'source.mp4', folder/'timestamps.json'
        if digest(source) != receipt['source_sha256'] or digest(timestamps) != receipt['files']['timestamps.json']:
            raise ValueError('Source/timestamps changed')
        timing = read(timestamps)
        if timing['sha256'] != receipt['source_sha256'] or timing['status'] != 'ok':
            raise ValueError('Timestamp contract changed')
        for suffix in ('.json', '.npz'):
            key = f'case_{old_index:03d}'+suffix
            if digest(cache/key) != checkpoint['files'][key]:
                raise ValueError('Cached result changed')
        cached = read(cache/f'case_{old_index:03d}.json')
        if any(cached['task'][k] != old[k] for k in ('video_id', 'frame', 'pts_s', 'image_sha256')):
            raise ValueError('Cache frame mismatch')
        cap = cv2.VideoCapture(str(source))
        cap.set(cv2.CAP_PROP_POS_FRAMES, old['frame'])
        observations, preview = [], []
        try:
            for offset in range(61):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError('Frame decode failed')
                if offset % 3:
                    continue
                index = old['frame']+offset
                png = output/f'{name}_{index:05d}.png'
                ok, encoded = cv2.imencode('.png', frame)
                if not ok:
                    raise ValueError('PNG encode failed')
                encoded.tofile(png)
                files[png.name] = digest(png)
                t = dict(index=len(tasks), video_id=old['video_id'], clip=name,
                         frame=index, pts_s=timing['frames'][index]['pts_s'],
                         width=frame.shape[1], height=frame.shape[0],
                         image=str(png.resolve()), image_sha256=digest(png))
                if not offset:
                    if not np.array_equal(frame, read_image(old['image'])):
                        raise ValueError('Start frame pixels differ; cache cannot be reused')
                    record = dict(task=t, result=str(cache/f'case_{old_index:03d}.json'),
                                  result_sha256=digest(cache/f'case_{old_index:03d}.json'), reused=True)
                else:
                    tasks.append(t)
                    record = dict(task=t, result_index=t['index'], reused=False)
                observations.append(record)
                im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                ImageDraw.Draw(im).text((5, 5), f'{name} f{index} PTS {t["pts_s"]:.3f}', fill='yellow')
                preview.append(im)
        finally:
            cap.release()
        preview[0].save(output/(name+'_raw.gif'), save_all=True, append_images=preview[1:],
                        duration=120, loop=0)
        sheet = Image.new('RGB', (1280, 360*11), 'white')
        for i, im in enumerate(preview):
            sheet.paste(im, (640*(i%2), 360*(i//2)))
        sheet.save(output/(name+'_raw.jpg'), quality=92)
        for suffix in ('_raw.gif', '_raw.jpg'):
            files[name+suffix] = digest(output/(name+suffix))
        clips.append(dict(name=name, video_id=old['video_id'], source=str(source),
                          source_sha256=digest(source), observations=observations))
    plan = dict(tasks=tasks, split='development_only', manual_boxes=False,
                automatic_tracking=False, training_eligible=False)
    atomic_json(output/'inference_plan.json', plan)
    files['inference_plan.json'] = digest(output/'inference_plan.json')
    shutil.copyfile(__file__, output/'upper_sequence_prepare.py')
    files['upper_sequence_prepare.py'] = digest(output/'upper_sequence_prepare.py')
    atomic_json(output/'sequence_plan.json', dict(clips=clips, files=files,
        frozen_starts=list(WINDOWS), stride_frames=3, observations_per_clip=21,
        new_forwards_required=len(tasks), reused_forwards=4,
        previous_plan_sha256=digest(portable), cache_checkpoint_sha256=digest(cache/'checkpoint.json'),
        split='development_only', accuracy=None, training_eligible=False,
        selection='Previously inspected development scenes, NOT held-out evaluation'))
    print('Prepared 84 observations: 4 cache reuses + 80 new forwards.', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    prepare(args.root, args.output)
