"""Show actual RGB preprocessing, without model inference or event labels."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision.models.video import R3D_18_Weights
from heel_hook_rgb_probe_v1 import preprocessor
from heel_hook_rgb_features_v1 import selected_indices, permutation
from heel_setup_geometry_probe_v1 import read, sha, write


def preview(inputs, output):
    rows = read(inputs / 'rgb_index.json')
    windows = read(output / 'window_index.json')
    plan = read(output / 'inference_plan.json')
    if sha(inputs / 'receipt.json') != plan['input_receipt_sha256']:
        raise ValueError('Input receipt changed')
    selected = [0, 23, 46]
    canvas = Image.new('RGB', (1076, 1040), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 18)
    title = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 23)
    draw.text((18, 12), 'Actual model inputs - NOT heel-hook / tap detections', font=title, fill='#222222')
    draw.text((18, 48), 'Fixed windows 0 / 23 / 46; no model scores used for selection', font=font, fill='#555555')
    for x, label in ((18, 'Source frame (640 x 360)'), (516, 'Official crop (112 x 112)'), (804, 'Full scene (112 x 112)')):
        draw.text((x, 78), label, font=font, fill='#222222')
    weights = R3D_18_Weights.KINETICS400_V1
    mean = torch.tensor(weights.transforms().mean).reshape(3, 1, 1)
    std = torch.tensor(weights.transforms().std).reshape(3, 1, 1)
    refs = []
    for row, ordinal in enumerate(selected):
        window = windows[ordinal]
        indices = selected_indices(window)
        frames = []
        for index in indices:
            path = inputs / rows[index]['rgb_file']
            if sha(path) != rows[index]['rgb_sha256']:
                raise ValueError('Frame changed')
            frame = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.shape != (360, 640, 3):
                raise ValueError('Frame shape')
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        tensor = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
        batch = preprocessor(tensor, weights)
        if not torch.equal(batch[2], batch[1, :, permutation()]):
            raise ValueError('Order-control permutation changed')
        if batch[1, :, :, :24].count_nonzero() or batch[1, :, :, 87:].count_nonzero():
            raise ValueError('Unexpected full-scene padding')
        y = 120 + row * 304
        index = indices[8]
        draw.text((18, y - 23), f"Clip {rows[index]['time_s']:.2f}s | source {rows[index]['source_pts_s']:.2f}s", font=font, fill='#555555')
        canvas.paste(Image.fromarray(frames[8]).resize((480, 270)), (18, y))
        for arm, x in ((0, 516), (1, 804)):
            restored = ((batch[arm, :, 8] * std + mean).clamp(0, 1) * 255).round().to(torch.uint8)
            array = restored.permute(1, 2, 0).numpy()
            canvas.paste(Image.fromarray(array).resize((270, 270), Image.Resampling.NEAREST), (x, y))
        refs.append(dict(window=window['key'], native_index=index, rgb_sha256=rows[index]['rgb_sha256']))
    draw.text((18, 1012), 'Local development clip; referee finish context is not a two-athlete benchmark.', font=font, fill='#555555')
    target = output / 'actual_rgb_inputs.png'
    if not target.exists():
        canvas.save(target)
    else:
        with Image.open(target) as old:
            if not np.array_equal(np.asarray(old), np.asarray(canvas)):
                raise ValueError('Frozen preview differs')
    write(output / 'preview_receipt.json', dict(
        frames=refs, fixed_window_ordinals=selected, selection_uses_model_scores=False,
        image_sha256=sha(target), script_sha256=sha(Path(__file__)),
        preprocessor_sha256=sha(Path(__file__).with_name('heel_hook_rgb_probe_v1.py')),
        order_permutation_exact=True, full_scene_padding_exact=True,
        new_model_examples=0, event_labels=None, semantic_detections=0))
    print('Actual RGB inputs rendered; transform checks passed; no model inference')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    preview(args.inputs, args.output)
