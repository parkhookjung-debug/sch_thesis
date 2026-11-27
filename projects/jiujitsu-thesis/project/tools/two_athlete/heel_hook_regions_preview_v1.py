"""Actual spatial inputs chosen before features; not semantic detection output."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision.models.video import R3D_18_Weights
from heel_hook_regions_probe_v1 import views
from heel_setup_geometry_probe_v1 import read, sha, write


def preview(inputs, output):
    windows = read(inputs / 'windows.json')
    source = read(inputs / 'input_plan.json')
    selected = []
    for clip in source['clips']:
        options = [w for w in windows if w['clip'] == clip['name']]
        selected.append(next((w for w in options if w['regions']['contact_status'] != 'full_scene_fallback'), options[len(options) // 2]))
    canvas = Image.new('RGB', (1076, 1040), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 18)
    title = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 22)
    draw.text((18, 12), 'Automatic spatial inputs - NOT heel-grip / tap predictions', font=title, fill='#222222')
    draw.text((18, 46), 'First supported context per clip; selected without RGB model scores', font=font, fill='#555555')
    for x, label in ((18, 'Raw + context bounds'), (516, 'Pair context (112 x 112)'), (804, 'Wrist-ankle (112 x 112)')):
        draw.text((x, 76), label, font=font, fill='#222222')
    weights = R3D_18_Weights.KINETICS400_V1
    mean = torch.tensor(weights.transforms().mean).reshape(3, 1, 1)
    std = torch.tensor(weights.transforms().std).reshape(3, 1, 1)
    refs = []
    for row, window in enumerate(selected):
        indexes = read(inputs / window['clip'] / 'rgb_index.json')
        frames = []
        for index in window['native_indices']:
            item = indexes[index]
            path = inputs / window['clip'] / item['rgb_file']
            if sha(path) != item['rgb_sha256']:
                raise ValueError('RGB changed')
            bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        tensor = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
        batch = views(tensor, window, weights)
        y = 120 + row * 304
        item = indexes[window['native_indices'][8]]
        draw.text((18, y - 23), f"{window['clip']} | source {item['source_pts_s']:.2f}s", font=font, fill='#555555')
        raw = Image.fromarray(frames[8])
        rawdraw = ImageDraw.Draw(raw)
        bounds = window['regions']['contact_bounds']
        rawdraw.rectangle((bounds[0], bounds[1], bounds[2] - 1, bounds[3] - 1), outline='#ffcf24', width=3)
        canvas.paste(raw.resize((480, 270)), (18, y))
        for arm, x in ((2, 516), (3, 804)):
            restored = ((batch[arm, :, 8] * std + mean).clamp(0, 1) * 255).round().to(torch.uint8)
            canvas.paste(Image.fromarray(restored.permute(1, 2, 0).numpy()).resize((270, 270), Image.Resampling.NEAREST), (x, y))
        refs.append(dict(key=window['key'], native_index=item['native_index'], rgb_sha256=item['rgb_sha256'], regions=window['regions']))
    draw.text((18, 1010), 'Yellow = geometric wrist-ankle context hypothesis; not a verified heel-hook.', font=font, fill='#555555')
    path = output / 'spatial_inputs.png'
    if path.exists():
        with Image.open(path) as old:
            if not np.array_equal(np.asarray(old), np.asarray(canvas)):
                raise ValueError('Frozen preview changed')
    else:
        canvas.save(path)
    write(output / 'preview_receipt.json', dict(selected=refs, image_sha256=sha(path),
          selection='first supported geometric context per clip, otherwise middle window',
          model_scores_used=False, script_sha256=sha(Path(__file__)),
          new_model_examples=0, semantic_predictions=False))
    print('Spatial input preview rendered; no model inference')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    preview(args.inputs, args.output)
