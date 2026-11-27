"""Separate bounded COCO train2017 packet; older validation/BJJ answers stay immutable."""
import argparse
from collections import defaultdict
import io
from pathlib import Path
from urllib.parse import urlparse
import zipfile
import zlib

import numpy as np
from PIL import Image
from heel_setup_geometry_probe_v1 import read, sha, write
from lower_aux_data_v25 import ARCHIVE, OFFICIAL, KEYPOINTS, bounded_get, iou, pose
from public_bjj_prepare import RangeFile
from heel_pose_refiner_v72 import SIZE

POLICY = dict(schema='heel-refiner-data-v72', source='COCO_train2017',
    train_images=32, validation_images=16, overlap_boundary=.05, license_ids=[4, 5],
    lower_visibility=2, torso_visibility=2, pair='exactly two keypoint-annotation instances; not proof of only two visible people',
    split='stable image-ID hash rank within bbox-overlap strata, two train then one validation',
    grouping='Flickr photo ID; capture-session grouping unknown; not independent BJJ test',
    target='human visible COCO17; synthetic lower errors; GT upper inputs explicit',
    real_baseline_inference=False, clinical_results=None, model_promoted=False,
    annotation_member='annotations/person_keypoints_train2017.json',
    annotation_transfer_limit=64*1024*1024, image_transfer_limit=32*1024*1024,
    image_redistribution_cleared=False, photographer_attribution_verification='pending before public image redistribution')


def photo_group(image):
    value = Path(urlparse(image['flickr_url']).path).name.split('_')[0]
    if not value.isdecimal():
        raise ValueError('Flickr photo grouping unavailable')
    return 'flickr:'+value


def select(data):
    category = next(c for c in data['categories'] if c['id'] == 1)
    if tuple(category['keypoints']) != KEYPOINTS:
        raise ValueError('Anatomical joint order changed')
    licenses = {r['id']: r for r in data['licenses']}
    if not licenses[4]['url'].endswith('/by/2.0/') or not licenses[5]['url'].endswith('/by-sa/2.0/'):
        raise ValueError('Unexpected source image license')
    people = defaultdict(list)
    for a in data['annotations']:
        if a['category_id'] == 1:
            people[a['image_id']].append(a)
    eligible, seen = [], set()
    for image in sorted(data['images'], key=lambda r:r['id']):
        rows = sorted(people[image['id']], key=lambda r:r['id'])
        if image['license'] not in POLICY['license_ids'] or len(rows) != 2 or any(a['iscrowd'] for a in rows):
            continue
        try:
            points = [pose(a, image) for a in rows]
            group = photo_group(image)
        except ValueError:
            continue
        if any((p[[5, 6, 11, 12, 13, 14, 15, 16], 2] != 2).any() for p in points) or group in seen:
            continue
        overlap = iou(rows[0]['bbox'], rows[1]['bbox']) > POLICY['overlap_boundary']
        eligible.append(dict(image=image, annotations=rows, license=licenses[image['license']],
                             group=group, overlap=overlap))
        seen.add(group)
    chosen = []
    import hashlib
    for overlap in (True, False):
        candidates = sorted((r for r in eligible if r['overlap'] == overlap),
                            key=lambda r:hashlib.sha256(f"v72:{r['image']['id']}".encode()).hexdigest())
        if len(candidates) < 24:
            raise ValueError('Need 24 eligible images per stratum; never relax after seeing outputs')
        for i, row in enumerate(candidates[:24]):
            chosen.append(dict(**row, split='validation' if i%3 == 2 else 'train'))
    validate_split(chosen)
    return dict(policy=POLICY, eligible_images=len(eligible), selected=chosen,
                eligible_per_stratum={str(k):sum(r['overlap']==k for r in eligible) for k in (True, False)})


def validate_split(rows):
    if len({r['image']['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate source photo')
    groups = {}
    for r in rows:
        if r['split'] not in ('train', 'validation'):
            raise ValueError('Unassigned/invalid optimizer split')
        if r['group'] in groups:
            raise ValueError('Duplicate photo group')
        groups[r['group']] = r['split']


def acquire(output):
    output.mkdir(parents=True, exist_ok=True)
    official = output/'official'; official.mkdir(exist_ok=True)
    target = official/'person_keypoints_train2017.json'
    receipt = official/'acquisition.json'
    if not receipt.exists():
        remote = RangeFile(ARCHIVE, budget=POLICY['annotation_transfer_limit'])
        with zipfile.ZipFile(remote) as z:
            info = z.getinfo(POLICY['annotation_member'])
            if info.file_size > 300*1024*1024 or info.compress_size > 60*1024*1024:
                raise ValueError('Annotation bound exceeded')
            if target.exists():
                raw = target.read_bytes()
                if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
                    raise ValueError('Partial annotation mismatch')
            else:
                raw = z.read(info)
                import json
                parsed = json.loads(raw)
                if not parsed.get('images') or not parsed.get('annotations'):
                    raise ValueError('Malformed official annotation')
                target.write_bytes(raw)
        for name in ('termsofuse.htm', 'format-data.htm', 'download.htm'):
            path = official/name
            if not path.exists():
                path.write_bytes(bounded_get(OFFICIAL+name, 256*1024))
        write(receipt, dict(url=ARCHIVE, etag=remote.etag, member=POLICY['annotation_member'],
                            transferred_bytes=remote.transferred, full_archive_download=False,
                            files={p.name:sha(p) for p in (target, *(official/n for n in ('termsofuse.htm','format-data.htm','download.htm')))}))
    for name, digest in read(receipt)['files'].items():
        if sha(official/name) != digest:
            raise ValueError('Source document changed')
    plan = select(read(target))
    write(output/'selection_plan.json', dict(**plan, annotation_sha256=sha(target), data_code_sha256=sha(Path(__file__))))
    images = output/'originals'; images.mkdir(exist_ok=True)
    transferred = 0
    prepared = []
    for row in plan['selected']:
        info = row['image']; filename = f"{info['id']:012d}.jpg"
        u = urlparse(info['coco_url'])
        if u.hostname != 'images.cocodataset.org' or u.path != '/train2017/'+filename:
            raise ValueError('Unexpected image URL')
        path = images/filename
        if not path.exists():
            raw = bounded_get(info['coco_url'], min(8*1024*1024, POLICY['image_transfer_limit']-transferred))
            transferred += len(raw)
            with Image.open(io.BytesIO(raw)) as im:
                if im.size != (info['width'], info['height']) or im.format != 'JPEG':
                    raise ValueError('Photo does not match source metadata')
                im.verify()
            path.write_bytes(raw)
        with Image.open(path) as im:
            if im.size != (info['width'], info['height']):
                raise ValueError('Cached photo mismatch')
            im.verify()
        prepared.append(dict(**row, original='originals/'+filename, image_sha256=sha(path)))
        print(dict(image=filename, split=row['split'], overlap=row['overlap']), flush=True)
    if sum((images/Path(r['original']).name).stat().st_size for r in prepared) > POLICY['image_transfer_limit']:
        raise ValueError('Stored image budget exceeded')
    write(output/'packet.json', dict(policy=POLICY, rows=prepared,
                                     selection_plan_sha256=sha(output/'selection_plan.json'),
                                     acquisition_sha256=sha(receipt), training_steps=0))
    print(dict(complete=True, images=len(prepared), new_image_bytes=transferred), flush=True)


def load_row(packet, row):
    path = packet/row['original']
    if path.resolve().parent != (packet/'originals').resolve() or sha(path) != row['image_sha256']:
        raise ValueError('Photo path/hash changed')
    info = row['image']
    scale = min(SIZE[0]/info['width'], SIZE[1]/info['height'])
    resized = (max(1, round(info['width']*scale)), max(1, round(info['height']*scale)))
    factor = np.asarray(resized)/[info['width'], info['height']]
    offset = (np.asarray(SIZE)-resized)//2
    with Image.open(path) as source:
        source = source.convert('RGB')
        if source.size != (info['width'], info['height']):
            raise ValueError('Source dimensions changed')
        rgb = Image.new('RGB', SIZE)
        rgb.paste(source.resize(resized, Image.Resampling.BILINEAR), tuple(offset))
    poses = np.stack([pose(a, info) for a in row['annotations']])
    valid = poses[..., 2] == 2
    xy = (poses[..., :2]+.5)*factor-.5+offset
    xy[~valid] = 0
    diagonal = np.array([np.linalg.norm(np.asarray(a['bbox'][2:])*factor) for a in row['annotations']])
    radii = np.repeat(.05*diagonal, 4).astype(np.float32)
    return np.asarray(rgb), xy.astype(np.float32), valid, radii


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', required=True, type=Path)
    acquire(parser.parse_args().output)
