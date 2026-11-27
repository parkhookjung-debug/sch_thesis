"""Offline numerical audit of the frozen weak-loader packet, not accuracy."""
import argparse
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw
from publisher_weak_data import FLIP17, load_candidates, weak_targets23
from recovery_probe import atomic_json, digest, read
from weak_loader_probe import verify


def run(root, output):
    packet = root/'data/derived/two_athlete/weak_loader_v1'
    progress = read(packet/'progress.json')
    verify(packet,progress)
    if progress['status'] != 'complete':
        raise ValueError('Complete loader packet required')
    review = root/'config/weak_crop_review_v1.json'
    if digest(review) != progress['provenance']['review_sha256']:
        raise ValueError('Review changed')
    source = root/'data/derived/two_athlete/ground_candidates_v1'
    rows,_,_ = load_candidates(source,review)
    provenance = dict(progress_sha256=digest(packet/'progress.json'),runner_sha256=digest(Path(__file__)))
    if output.exists():
        saved = read(output/'manifest.json')
        if saved['provenance'] != provenance:
            raise ValueError('Audit input/code changed')
        for name,sha in saved['files'].items():
            if digest(output/name) != sha:
                raise ValueError('Audit file changed')
        print('Weak-loader audit verified offline.')
        return
    building = output.with_name(output.name+'.building')
    building.mkdir(parents=True,exist_ok=False)
    checks = []
    perm = FLIP17+list(range(17,23))
    for i in range(len(rows)):
        with np.load(packet/f'tensors_{i:02d}_original.npz',allow_pickle=False) as a, np.load(packet/f'tensors_{i:02d}_horizontal_flip.npz',allow_pickle=False) as b:
            exact = np.array_equal(a['weights'][:,perm],b['weights'])
            if not exact:
                raise ValueError('Flip weight mismatch')
            checks.append(dict(sample_id=rows[i]['sample_id'],masks_permute_exactly=exact,
                input_mirror_max_abs=float(np.abs(a['inputs'][...,::-1]-b['inputs']).max()),
                selected_heatmap_mirror_max_abs=float(np.abs((a['heatmaps'][:,perm,...,::-1]-b['heatmaps'])*b['weights'][...,None,None]).max())))
    sensitivity = {str(t):dict(body=int(sum(weak_targets23(r,t)[1].sum() for r in rows)),
                              lower=int(sum(weak_targets23(r,t)[1][0,11:17].sum() for r in rows))) for t in (.3,.5,.7,.9)}
    overlaps = []
    for first in range(0,len(rows),2):
        a,b = (np.asarray(rows[first+j]['bbox_xyxy'],dtype=float) for j in (0,1))
        intersection = np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
        union = (a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-intersection
        overlaps.append(dict(image_id=rows[first]['image_id'],developer_box_iou=float(intersection/union)))
        canvas = Image.new('RGB',(788,1110),'white')
        draw = ImageDraw.Draw(canvas)
        for slot in range(2):
            for col,condition in enumerate(('original','horizontal_flip')):
                i = first+slot
                with Image.open(packet/f'preview_{i:02d}_{condition}.jpg') as preview:
                    canvas.paste(preview.crop((808,85,1192,597)),(col*394,slot*555+40))
                draw.text((col*394+4,slot*555+5),rows[i]['sample_id']+' | '+condition,fill='black')
                draw.text((col*394+4,slot*555+22),'Weak target peaks, NOT predictions',fill='black')
        canvas.save(building/f'inputs_{first//2:02d}.jpg',quality=95)
    atomic_json(building/'audit.json',dict(purpose='numerical_input_loss_audit_not_accuracy',
                mirror_checks=checks,threshold_sensitivity=sensitivity,crop_overlap=overlaps,
                source_summary=read(packet/'summary.json'),input_mirror_bitwise_equal=False,
                observations='Small resampling differences remain in mirrored inputs; report values, do not call them model errors. Overlapping developer boxes do not establish identity.'))
    shutil.copyfile(Path(__file__),building/Path(__file__).name)
    atomic_json(building/'manifest.json',dict(provenance=provenance,files={p.name:digest(p) for p in building.iterdir()}))
    building.rename(output)
    print('Weak-loader numerical audit and five input sheets saved.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,default=Path('data/derived/two_athlete/weak_loader_audit_v1'))
    args = parser.parse_args()
    run(args.root.resolve(),args.output.resolve())
