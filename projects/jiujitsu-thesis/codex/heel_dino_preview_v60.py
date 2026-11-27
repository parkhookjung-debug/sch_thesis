"""Illustrate full-scene input and fixed tile geometry, not anatomical attention."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from heel_setup_geometry_probe_v1 import read, sha, write


def preview(features, out):
    plan = read(features/'method_plan.json'); selected = []; seen = set()
    for w in plan['windows']:
        if w['source_group'] not in seen:
            seen.add(w['source_group']); selected.append(w)
    out.mkdir(parents=True, exist_ok=True); inputs = {}; outputs = {}
    for page in range(2):
        canvas = Image.new('RGB', (924, 44+4*480), 'white'); draw = ImageDraw.Draw(canvas)
        draw.text((8, 12), '224px layout, display enlarged', fill='black')
        draw.text((474, 12), '448px layout / 12 fixed tiles (not joints)', fill='black')
        for row, window in enumerate(selected[page*4:(page+1)*4]):
            f = plan['frames'][window['frames'][8]]; path = Path(f['image'])
            if sha(path) != f['image_sha256']: raise ValueError('Native image changed')
            with Image.open(path) as im: original = im.convert('RGB')
            top = 44+row*480; draw.text((8, top), window['key'], fill='black')
            for size, x in ((224, 8), (448, 474)):
                height = size*9//16; pad = (size-height)//2
                image = Image.new('RGB', (size, size), (123, 116, 103))
                image.paste(original.resize((size, height), Image.Resampling.BILINEAR), (0, pad))
                if size == 224: image = image.resize((448, 448), Image.Resampling.NEAREST)
                else:
                    overlay = ImageDraw.Draw(image)
                    for r in range(3):
                        for c in range(4):
                            left, y = c*112, 98+r*84
                            overlay.rectangle((left, y, left+111, y+83), outline='white', width=1)
                            overlay.rectangle((left+3, y+3, left+25, y+17), fill='black')
                            overlay.text((left+6, y+4), str(r*4+c+1), fill='white')
                canvas.paste(image, (x, top+24))
            inputs[str(path)] = sha(path)
        p = out/(f'input_layout_{page+1}.png')
        if p.exists(): raise ValueError('Preserve prior preview')
        canvas.save(p); outputs[p.name] = sha(p)
    write(out/'receipt.json', dict(outputs=outputs, inputs=inputs, selected_keys=[w['key'] for w in selected],
        method_sha256=sha(features/'method_plan.json'), schematic_rgb_layout_not_exact_tensor=True,
        model_attention_shown=False, human_labels_shown=False, selection_by_model_score=False))
    print(dict(preview=True, source_groups=len(selected), images=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--features', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); preview(a.features, a.output)
