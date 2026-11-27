"""Local BJJ ground-contact candidates, preserving publisher-label uncertainty."""
import argparse
import math
from pathlib import Path
import shutil

from PIL import Image, ImageDraw
from recovery_probe import atomic_json, digest, read

POSITIONS = ('5050_guard', 'half_guard1', 'half_guard2', 'closed_guard1', 'closed_guard2')
CODE = ('ground_candidate_packet.py', 'recovery_probe.py')


def adapt_points(points, width, height):
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError('Invalid dimensions')
    if not isinstance(points, list) or len(points) != 17:
        raise ValueError('Expected COCO17 publisher candidates')
    result = []
    for point in points:
        xy, score = point.get('xy'), point.get('model_score')
        if (not isinstance(xy, list) or len(xy) != 2
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in xy)
                or type(score) not in (float, int) or not math.isfinite(score)):
            raise ValueError('Invalid publisher coordinate/score')
        result.append(dict(xy=xy, publisher_score=score, score_in_unit_interval=0 <= score <= 1, visibility=None,
                           in_image=0 <= xy[0] < width and 0 <= xy[1] < height,
                           training_loss_weight=0, label_origin='publisher_auto_pose_with_manual_selection'))
    return result


def select(rows):
    selected = []
    for position in POSITIONS:
        matching = [r for r in rows if r.get('publisher_position_label') == position]
        if len(matching) != 1:
            raise ValueError('Expected one previously fixed local sample: ' + position)
        if set(matching[0]['poses']) != {'pose1', 'pose2'}:
            raise ValueError('Expected two publisher person instances')
        selected.append(matching[0])
    return selected


def overlay(source, subjects, output, label):
    with Image.open(source) as original:
        original = original.convert('RGB')
        rendered = original.copy()
    draw = ImageDraw.Draw(rendered)
    edges = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
             (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
    for subject, color in zip(subjects, ('red', 'cyan')):
        points = subject['keypoints']
        shown = [p['in_image'] and p['publisher_score'] >= .5 for p in points]
        for a, b in edges:
            if shown[a] and shown[b]:
                draw.line([tuple(points[a]['xy']), tuple(points[b]['xy'])], fill=color, width=3)
        for j, point in enumerate(points):
            if shown[j]:
                x, y = point['xy']
                draw.ellipse((x-4, y-4, x+4, y+4), fill=color)
                draw.text((x+5, y), f"{subject['publisher_instance_id']}:{j}", fill=color)
    canvas = Image.new('RGB', (1600, 660), 'white')
    title = ImageDraw.Draw(canvas)
    title.text((12, 10), label + ' | red=pose1, cyan=pose2 | NOT independent pose GT', fill='black')
    for i, picture in enumerate((original, rendered)):
        picture.thumbnail((790, 570))
        canvas.paste(picture, (i*800+(800-picture.width)//2, 50+(570-picture.height)//2))
    title.text((12, 635), 'Display score >= 0.5 only; score is NOT visibility. Raw 17 points preserved; all training weights zero.', fill='black')
    canvas.save(output, quality=95)


def run(root, output):
    source = root / 'data/external/vicos_bjj_v1/subset_v1'
    manifest = read(source / 'manifest.json')
    for name, sha in manifest['files'].items():
        path = (source / name).resolve()
        if not path.is_relative_to(source.resolve()) or digest(path) != sha:
            raise ValueError('Published source packet changed')
    provenance = dict(source_manifest_sha256=digest(source / 'manifest.json'),
                      positions=list(POSITIONS), code_hashes={n: digest(Path(__file__).with_name(n)) for n in CODE})
    if output.exists():
        meta = read(output / 'manifest.json')
        if meta['provenance'] != provenance:
            raise ValueError('Input/code changed')
        for name, sha in meta['files'].items():
            if digest(output / name) != sha:
                raise ValueError('Ground packet changed')
        print('Ground candidate packet verified offline.')
        return
    building = output.with_name(output.name + '.building')
    building.mkdir(parents=True, exist_ok=True)
    if any(building.iterdir()):
        raise ValueError('Partial ground packet exists; preserve it and use a new output')
    selected = select(read(source / 'candidates.json')['items'])
    rows = []
    for index, source_row in enumerate(selected):
        relative = source_row['image_file']
        path = (source / relative).resolve()
        if not path.is_relative_to(source.resolve()) or digest(path) != source_row['image_sha256']:
            raise ValueError('Image provenance changed')
        subjects = [dict(publisher_instance_id=key, global_athlete_id=None,
                         keypoints=adapt_points(source_row['poses'][key]['coco17_candidates'],
                                                source_row['width'], source_row['height']))
                    for key in ('pose1', 'pose2')]
        image_file = f'image_{index:02d}.jpg'
        shutil.copyfile(path, building / image_file)
        preview = f'preview_{index:02d}.jpg'
        overlay(path, subjects, building / preview,
                source_row['image_id'] + ' | publisher position: ' + source_row['publisher_position_label'])
        rows.append(dict(image_id=source_row['image_id'], source_archive_member=source_row['archive_member'],
                         image_file=image_file, image_sha256=digest(building / image_file), preview_file=preview,
                         width=source_row['width'], height=source_row['height'],
                         publisher_position_label=source_row['publisher_position_label'], subjects=subjects,
                         intended_route='publisher_weak_pretraining_candidate_not_reviewed_bjj',
                         split='development_quarantine', training_eligible=False, independent_pose_review='pending',
                         heel_hook_label=None, injury_risk_label=None, foot_landmarks=None,
                         conservative_subject_pool_group='ViCoS_BJJ:unresolved_subject_pool',
                         global_subjects_verified=False))
    atomic_json(building / 'candidates.json', dict(dataset_kind='publisher_weak_pretraining_candidates',
                rows=rows, images=len(rows), person_instances=2*len(rows), optimizer_steps=0,
                training_eligible=0, accuracy=None, independent_test=False,
                source_url='https://www2.vicos.si/resources/jiujitsu/',
                publisher_license='CC BY-NC-SA 4.0; scope review pending',
                note='Position labels are publisher annotations. Pose coordinates are automatic with publisher manual selection, not our manual GT.'))
    for name in CODE:
        shutil.copyfile(Path(__file__).with_name(name), building / name)
    atomic_json(building / 'manifest.json', dict(provenance=provenance,
                files={p.name: digest(p) for p in building.iterdir() if p.is_file()}))
    building.rename(output)
    print(f'Prepared {len(rows)} local ground candidates; no download or training.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('data/derived/two_athlete/ground_candidates_v1'))
    args = parser.parse_args()
    run(args.root.resolve(), args.output.resolve())
