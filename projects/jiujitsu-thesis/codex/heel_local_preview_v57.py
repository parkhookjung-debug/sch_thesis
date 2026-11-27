"""Scientific preprocessing sheet: fixed crops from one frame per source group."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from heel_local_views_v57 import VIEWS, crop_pixels
from heel_setup_geometry_probe_v1 import read, sha, write


def preview(features, out):
    plan = read(features/'method_plan.json'); selected = []; seen = set()
    for task in plan['tasks']:
        if task['source_group'] not in seen:
            seen.add(task['source_group']); selected.append(task)
    out.mkdir(parents=True, exist_ok=True)
    canvas = Image.new('RGB', (944, 42+len(selected)*260), 'white')
    draw = ImageDraw.Draw(canvas)
    for j, name in enumerate(('full scene 224x126', *VIEWS)):
        draw.text((j*236+6, 12), name, fill='black')
    inputs = {}
    for row, task in enumerate(selected):
        f = task['frames'][8]; path = Path(f['image'])
        if sha(path) != f['image_sha256']: raise ValueError('Native image changed')
        with Image.open(path) as im: pixels = np.asarray(im.convert('RGB')).copy()
        y = 42+row*260
        draw.text((6, y), task['key'], fill='black')
        canvas.paste(Image.fromarray(pixels).resize((224, 126), Image.Resampling.BILINEAR), (6, y+30+49))
        for j, view in enumerate(VIEWS):
            canvas.paste(Image.fromarray(crop_pixels(pixels, view)).resize((224, 224), Image.Resampling.BILINEAR), ((j+1)*236+6, y+30))
        inputs[str(path)] = sha(path)
    target = out/'crop_sheet.png'
    if target.exists(): raise ValueError('Preserve prior preview')
    canvas.save(target)
    write(out/'receipt.json', dict(method_sha256=sha(features/'method_plan.json'), selected_keys=[t['key'] for t in selected],
        inputs=inputs, image_sha256=sha(target), human_labels_shown=False, crop_selection_by_labels=False))
    print(dict(preview=True, source_groups=len(selected), path=str(target.resolve())), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--features', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); preview(a.features, a.output)
