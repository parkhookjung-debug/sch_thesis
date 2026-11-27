"""Automatic upper-only detections on pre-screened source-held-out class footage."""
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from recovery_probe import read, digest, atomic_json
from rtmo_probe import ARCHIVE_HASH, VENDOR_COMMIT, decode

SELECTED = [120, 300, 1199, 1379]
EXCLUDED = {480: 'background practitioners; more than two people',
            659: 'tight upper-body crop; lower limbs unavailable',
            839: 'tight moving camera crop and blur',
            1019: 'single-body tight crop; pair association unavailable'}


def run(root, intake, output):
    import subprocess
    vendor = root/'data/derived/two_athlete/vendor/rtmlib'
    git = ['git', '-c', f'safe.directory={vendor.as_posix()}', '-C', str(vendor)]
    if subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip() != VENDOR_COMMIT:
        raise ValueError('Changed RTMO vendor')
    if subprocess.check_output([*git, 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
        raise ValueError('Modified detector vendor code')
    models = root/'data/derived/two_athlete/models'
    if digest(models/'rtmo_l_body7_640.zip') != ARCHIVE_HASH:
        raise ValueError('Changed official detector archive')
    model_file = models/'rtmo_l_body7_640/end2end.onnx'
    if digest(model_file) != read(models/'rtmo_l_body7_640/receipt.json')['files']['end2end.onnx']:
        raise ValueError('Changed detector weights')
    doc = read(intake/'intake.json')
    if doc['used_for_optimizer'] or doc['license'] != 'CC BY-SA 4.0':
        raise ValueError('Expected licensed held-out source')
    sys.path.insert(0, str(vendor))
    from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    model = RTMO(str(model_file), model_input_size=(640, 640), backend='onnxruntime', device='cpu')
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for ref in doc['rows']:
        if ref['frame'] not in SELECTED:
            continue
        path = intake/ref['file']
        if digest(path) != ref['sha256']:
            raise ValueError('Changed held-out pixels')
        bgr = cv2.imread(str(path))
        tensor, ratio = model.preprocess(bgr)
        candidates = decode(model.inference(tensor), ratio, [0, 0], multiclass_nms)
        candidates.sort(key=lambda c: (c['box_xyxy'][0], c['candidate_id']))
        eligible = len(candidates) == 2
        for c in candidates:
            xy = np.asarray(c['raw_xy'])
            score = np.asarray(c['raw_keypoint_scores'])
            valid = (score >= .3) & (xy[:, 0] >= 0) & (xy[:, 0] < 640) & (xy[:, 1] >= 0) & (xy[:, 1] < 360)
            valid[11:] = False
            c['upper_valid'] = valid.tolist()
            eligible &= int(valid.sum()) >= 2
        im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(im)
        for owner, c in enumerate(candidates):
            color = '#007d91' if owner == 0 else '#c45500'
            draw.rectangle(c['box_xyxy'], outline=color, width=2)
            for j in np.flatnonzero(c['upper_valid']):
                x, y = c['raw_xy'][j]
                draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
                draw.text((x+4, y), str(j), fill=color)
        draw.text((8, 8), f"frame {ref['frame']} | detected={len(candidates)} | upper-only | NOT GT", fill='black')
        im.save(output/f"upper_{ref['frame']:06d}.png")
        results.append(dict(frame=ref['frame'], file=ref['file'], image_sha256=ref['sha256'],
            candidates=candidates, eligible=bool(eligible), provisional_order='left-box first; NOT persistent identity',
            exclusion=None if eligible else 'not exactly two detections with two upper points each'))
        print(ref['frame'], 'detections', len(candidates), 'eligible', bool(eligible), flush=True)
    atomic_json(output/'upper.json', dict(intake_sha256=digest(intake/'intake.json'),
        source_split='source_held_out_development_only', used_for_optimizer=False,
        predefined_selected=SELECTED, raw_screen_exclusions=EXCLUDED, rows=results,
        rtmo_sha256=digest(model_file), code_sha256=digest(Path(__file__)),
        detector_forwards=len(results), independent_accuracy=None, verified_new_athlete_groups=0))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--intake', type=Path, default=Path('output/demo_intake_v1'))
    p.add_argument('--output', type=Path, default=Path('output/demo_upper_v1'))
    a = p.parse_args(); run(a.root, a.intake, a.output)
