"""Bounded official human-annotation diagnostic, never BJJ ground truth."""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import urllib.request
from urllib.parse import urlparse
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from heel_setup_geometry_probe_v1 import read, sha, write
from public_bjj_prepare import RangeFile

ARCHIVE = 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
MEMBERS = ('annotations/person_keypoints_val2017.json', 'annotations/instances_val2017.json')
OFFICIAL = 'https://raw.githubusercontent.com/cocodataset/cocodataset.github.io/master/dataset/'
KEYPOINTS = ('nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder',
             'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
             'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle')
POLICY = dict(schema='lower-aux-policy-v25', purpose='development_diagnostic_only',
    split='COCO_val2017_not_for_optimizer', optimizer_approved=False,
    independent_test=False, bjj_data=False, pretraining_overlap='possible_COCO_or_body7',
    max_images_per_stratum=6, image_license_ids=[4, 5], annotation_license='CC BY 4.0',
    selection='exactly two person instances, no crowds, all torso/lower labeled; deterministic bbox-overlap strata before inference',
    bbox_overlap_boundary=.05, negative_distance_px=40.,
    negative_rule='visible elbow/wrist, all eight lower points visible, distance >40px from every lower point; derived geometric proxy, not a manually labeled nonjoint',
    owner_definition='per-image annotation ID ordered by ID, not a physical tracking identity',
    unknown_visibility='v=0 omitted, never negative; v=1 scored separately',
    image_transform='full-image letterbox 640x360; pixel-center exact rounded scale')


def bounded_get(url, limit):
    with urllib.request.urlopen(url, timeout=60) as r:
        if r.status != 200:
            raise ValueError('HTTP response not successful')
        data = r.read(limit+1)
    if len(data) > limit:
        raise ValueError('Download exceeds bound')
    return data


def acquire(output):
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output/'acquisition.json'
    if receipt_path.exists():
        receipt = read(receipt_path)
        for name, h in receipt['files'].items():
            if sha(output/name) != h:
                raise ValueError('Downloaded content changed')
        return receipt
    files = []
    for name in ('download.htm', 'termsofuse.htm', 'format-data.htm'):
        target = output/name
        if not target.exists():
            target.write_bytes(bounded_get(OFFICIAL+name, 256*1024))
        files.append(name)
    archive = RangeFile(ARCHIVE, budget=32*1024*1024)
    with zipfile.ZipFile(archive) as z:
        for member in MEMBERS:
            info = z.getinfo(member)
            if info.file_size > 40*1024*1024 or info.compress_size > 16*1024*1024:
                raise ValueError('Unexpected annotation member size')
            target = output/Path(member).name
            if target.exists():
                import zlib
                content = target.read_bytes()
                if len(content) != info.file_size or zlib.crc32(content) != info.CRC:
                    raise ValueError('Partial member mismatch')
            else:
                content = z.read(info)  # zipfile checks member CRC; no archive path extraction.
                json.loads(content)
                target.write_bytes(content)
            files.append(target.name)
    result = dict(schema='lower-aux-acquisition-v25', url=ARCHIVE, archive_etag=archive.etag,
                  archive_bytes=archive.size, transferred_bytes=archive.transferred,
                  members=list(MEMBERS), official_sources=[OFFICIAL+n for n in files if n.endswith('.htm')],
                  files={name:sha(output/name) for name in files}, full_archive_download=False)
    write(receipt_path, result)
    return result


def pose(annotation, image):
    values = np.asarray(annotation.get('keypoints'), float)
    if values.shape != (51,) or not np.isfinite(values).all():
        raise ValueError('COCO17 finite annotations required')
    p = values.reshape(17, 3)
    if not np.isin(p[:, 2], (0, 1, 2)).all():
        raise ValueError('Invalid COCO visibility')
    known = p[:, 2] > 0
    if np.any(p[~known, :2] != 0) or np.any(p[known, :2] < 0) or np.any(p[known, :2] >= [image['width'], image['height']]):
        raise ValueError('Invalid annotated coordinate')
    return p


def iou(a, b):
    x = max(0., min(a[0]+a[2], b[0]+b[2])-max(a[0], b[0]))
    y = max(0., min(a[1]+a[3], b[1]+b[3])-max(a[1], b[1]))
    area = x*y
    return area/(a[2]*a[3]+b[2]*b[3]-area)


def selection(keypoints, instances):
    cat = next(c for c in keypoints['categories'] if c['id'] == 1)
    if tuple(cat['keypoints']) != KEYPOINTS:
        raise ValueError('Unexpected anatomical keypoint ordering')
    licenses = {l['id']:l for l in keypoints['licenses']}
    for ident, suffix in ((4, '/by/2.0/'), (5, '/by-sa/2.0/')):
        if suffix not in licenses[ident]['url']:
            raise ValueError('License ID meaning changed')
    people = defaultdict(list)
    for a in instances['annotations']:
        if a['category_id'] == 1:
            people[a['image_id']].append(a)
    annotated = {a['id']:a for a in keypoints['annotations']}
    eligible = []
    for image in sorted(keypoints['images'], key=lambda x:x['id']):
        rows = people[image['id']]
        if image['license'] not in POLICY['image_license_ids'] or len(rows) != 2 or any(a['iscrowd'] for a in rows):
            continue
        rows = [annotated.get(a['id']) for a in sorted(rows, key=lambda a:a['id'])]
        if any(a is None for a in rows):
            continue
        try:
            poses = [pose(a, image) for a in rows]
        except ValueError:
            continue
        if any(np.any(p[[5, 6, 11, 12, 13, 14, 15, 16], 2] == 0) for p in poses):
            continue
        overlap = iou(rows[0]['bbox'], rows[1]['bbox'])
        eligible.append(dict(image=image, annotations=rows, license=licenses[image['license']],
                             bbox_iou=overlap, stratum='overlap' if overlap > .05 else 'separated'))
    selected = []
    for stratum in ('overlap', 'separated'):
        group = [r for r in eligible if r['stratum'] == stratum]
        group.sort(key=lambda r:(-r['bbox_iou'] if stratum == 'overlap' else r['bbox_iou'], r['image']['id']))
        selected.extend(group[:POLICY['max_images_per_stratum']])
    if any(sum(r['stratum']==s for r in selected) < 2 for s in ('overlap', 'separated')):
        raise ValueError('Insufficient eligible images; do not relax scene/annotation/license criteria')
    return dict(policy=POLICY, selected=selected, eligible_images=len(eligible),
                available_per_stratum={s:sum(r['stratum']==s for r in eligible) for s in ('overlap','separated')},
                planning_note='Initial 6+6 target unavailable: two overlap images qualify. Cap-only smaller diagnostic chosen before inference; no license or annotation condition relaxed.',
                purpose='development_diagnostic_only', optimizer_approved=False, training_steps=0)


def transform(image):
    w, h = image.size
    scale = min(640/w, 360/h)
    nw, nh = round(w*scale), round(h*scale)
    offset = [(640-nw)//2, (360-nh)//2]
    out = Image.new('RGB', (640, 360), 'black')
    out.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), tuple(offset))
    return out, dict(native=[w, h], resized=[nw, nh], offset=offset, factor=[nw/w, nh/h])


def xy_transform(xy, t):
    return ((np.asarray(xy, float)+.5)*t['factor']-.5+t['offset']).tolist()


def labels(row, t):
    people = []
    for owner, a in zip(('A', 'B'), row['annotations']):
        p = pose(a, row['image'])
        people.append(dict(owner=owner, annotation_id=a['id'],
            points=[dict(joint=j, kind='knee' if j<15 else 'ankle', owner=owner,
                         xy=xy_transform(p[j, :2], t), visibility=int(p[j, 2])) for j in range(13, 17)],
            torso=xy_transform(p[[5, 6, 11, 12], :2].mean(0), t),
            upper_other=[dict(joint=j, xy=xy_transform(p[j, :2], t), visibility=int(p[j, 2]))
                         for j in (7, 8, 9, 10) if p[j, 2] == 2]))
    lower = [g for p in people for g in p['points']]
    negatives = []
    if all(g['visibility'] == 2 for g in lower):
        for p in people:
            for g in p['upper_other']:
                distance = min(np.linalg.norm(np.asarray(g['xy'])-k['xy']) for k in lower)
                if distance > POLICY['negative_distance_px']:
                    negatives.append(dict(g, owner=p['owner'], kind='nonjoint_proxy',
                        min_lower_distance_px=float(distance),
                        provenance='derived_visible_human_elbow_or_wrist_not_manual_nonjoint',
                        optimizer_approved=False))
    return dict(people=people, negatives=negatives)


def prepare(output):
    data = output/'official'; acquire(data)
    plan = selection(read(data/'person_keypoints_val2017.json'), read(data/'instances_val2017.json'))
    write(output/'selection_plan.json', plan)
    frames = output/'frames'; originals = output/'originals'
    frames.mkdir(exist_ok=True); originals.mkdir(exist_ok=True)
    packet_rows = []
    for row in plan['selected']:
        info = row['image']; ident = str(info['id']).zfill(12)
        dest = originals/(ident+'.jpg')
        if not dest.exists():
            u = urlparse(info['coco_url'])
            if u.hostname != 'images.cocodataset.org' or u.path != '/val2017/'+info['file_name']:
                raise ValueError('Unexpected official photo URL')
            dest.write_bytes(bounded_get(info['coco_url'], 8*1024*1024))
        with Image.open(dest) as opened:
            picture = opened.convert('RGB')
            if picture.size != (info['width'], info['height']):
                raise ValueError('Photo dimensions disagree with original annotation')
            resized, t = transform(picture)
        path = frames/(ident+'.png')
        buf = io.BytesIO(); resized.save(buf, format='PNG'); content = buf.getvalue()
        if path.exists() and path.read_bytes() != content:
            raise ValueError('Prepared image changed')
        if not path.exists():
            path.write_bytes(content)
        packet_rows.append(dict(key=ident, image='frames/'+path.name, image_sha256=sha(path),
            original='originals/'+dest.name, original_sha256=sha(dest), transform=t,
            license=row['license'], flickr_url=info['flickr_url'], coco_url=info['coco_url'],
            bbox_iou=row['bbox_iou'], stratum=row['stratum'], annotation_source='official_COCO_human',
            **labels(row, t)))
        print(dict(image=ident, stratum=row['stratum'], negatives=len(packet_rows[-1]['negatives'])), flush=True)
    packet = dict(schema='lower-aux-packet-v25', policy=POLICY, rows=packet_rows,
        selection_plan_sha256=sha(output/'selection_plan.json'), acquisition_sha256=sha(data/'acquisition.json'),
        runner_sha256=sha(Path(__file__)), human_review_required=False, training_steps=0,
        image_scene_verified=False, images_to_be_screened_before_inference=True)
    write(output/'packet.json', packet)
    sheet = Image.new('RGB', (1280, 390*((len(packet_rows)+1)//2)), 'white'); draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(packet_rows):
        x, y = (i%2)*640, (i//2)*390
        sheet.paste(Image.open(output/r['image']), (x, y+30))
        draw.text((x+10, y+9), r['key']+' '+r['stratum'], fill='black')
    sheet.save(output/'raw_screen.png')
    print(dict(images=len(packet_rows), lower_points=sum(len(p['points']) for r in packet_rows for p in r['people']),
               derived_negatives=sum(len(r['negatives']) for r in packet_rows), training_steps=0), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    prepare(p.parse_args().output)
