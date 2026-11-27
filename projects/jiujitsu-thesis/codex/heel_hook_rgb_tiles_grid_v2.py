"""Corrected scientific grid layout; original v1 artifact stays preserved."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.video import R3D_18_Weights
from heel_hook_rgb_tiles_v1 import TILES
from heel_hook_regions_probe_v1 import letterbox
from heel_setup_geometry_probe_v1 import read, sha, write


def render(inputs, output):
    windows = [w for w in read(inputs / 'windows.json') if w['clip'] == 'polaris_pair']
    window = windows[len(windows) // 2]
    item = read(inputs / 'polaris_pair/rgb_index.json')[str(window['native_indices'][8])]
    path = inputs / 'polaris_pair' / item['rgb_file']
    if sha(path) != item['rgb_sha256']:
        raise ValueError('RGB frame changed')
    bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.repeat(rgb[None], 16, axis=0)).permute(0, 3, 1, 2)
    weights = R3D_18_Weights.KINETICS400_V1
    mean = torch.tensor(weights.transforms().mean).reshape(3, 1, 1)
    std = torch.tensor(weights.transforms().std).reshape(3, 1, 1)
    canvas = Image.new('RGB', (878, 728), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 18)
    title = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 22)
    draw.text((18, 12), 'Polaris: all six retained RGB regions (not detections)', font=title, fill='#222222')
    for tile, (x1, y1, x2, y2) in enumerate(TILES):
        data = letterbox(tensor[:, :, y1:y2, x1:x2], weights)[:, 8]
        restored = ((data * std + mean).clamp(0, 1) * 255).round().to(torch.uint8)
        image = Image.fromarray(restored.permute(1, 2, 0).numpy())
        x, y = 18 + tile % 3 * 288, 96 + tile // 3 * 294
        draw.text((x, y - 23), f'T{tile} {list(TILES[tile])}', font=font, fill='#555555')
        canvas.paste(image.resize((270, 270), Image.Resampling.NEAREST), (x, y))
    draw.text((18, 690), 'Screen coverage is not verified ankle visibility or player identity.', font=font, fill='#555555')
    target = output / 'all_tiles_polaris_v2.png'
    if target.exists():
        with Image.open(target) as old:
            if not np.array_equal(np.asarray(old), np.asarray(canvas)):
                raise ValueError('Frozen grid changed')
    else:
        canvas.save(target)
    write(output / 'grid_v2_receipt.json', dict(image_sha256=sha(target),
          replaces_preview_layout='all_tiles_polaris.png footer overlapping last tile row',
          original_image_preserved=True, footer_top=690, tile_bottom=660,
          script_sha256=sha(Path(__file__)), new_model_examples=0, semantic_predictions=False))
    print('Grid v2 rendered; footer separated from tile images; no inference')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    render(args.inputs, args.output)
