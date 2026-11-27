"""Visible-only AI ownership candidates, deliberately separate from human GT."""
import argparse
import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil

KINDS = {'knee', 'ankle'}
OWNERS = {'A', 'B'}
STATUSES = {'visible', 'owner_uncertain', 'withheld'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n', encoding='utf-8')


def inside(base, relative):
    base = Path(base).resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ValueError('Path escapes packet/project')
    return path


def coordinate(xy, width, height):
    if not isinstance(xy, list) or len(xy) != 2:
        raise ValueError('Expected two pixel-center coordinates')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
           not math.isfinite(v) for v in xy):
        raise ValueError('Nonfinite coordinate')
    if not (0 <= xy[0] < width and 0 <= xy[1] < height):
        raise ValueError('Coordinate outside image')


def validate(doc, folder=None):
    if doc.get('schema_version') != 1 or doc.get('dataset_kind') != 'ai_visible_ownership_candidates':
        raise ValueError('Not the quarantined AI annotation schema')
    if doc.get('label_origin') not in {'AI_visual_approximation', 'user_revision_of_AI_candidate'}:
        raise ValueError('AI candidates cannot be promoted to human GT')
    for key in ('independent_ground_truth', 'training_eligible', 'identity_verified',
                'coco_pose_export_eligible'):
        if doc.get(key) is not False:
            raise ValueError('Unsafe candidate promotion: ' + key)
    if doc.get('independent_accuracy') is not None or doc.get('risk_label') is not None:
        raise ValueError('No accuracy or clinical labels from AI answers')
    if doc.get('split') != 'ai_weak_train_candidate_only':
        raise ValueError('AI answers must not enter validation/test GT')
    if doc.get('label_origin') == 'user_revision_of_AI_candidate':
        parent = doc.get('parent_ai_sha256', '')
        if len(parent) != 64 or any(c not in '0123456789abcdef' for c in parent):
            raise ValueError('Missing AI parent provenance')
    frames = doc.get('frames', [])
    if not frames:
        raise ValueError('Empty packet')
    seen, points_seen = set(), set()
    summary = dict(frames=0, videos=0, athlete_instances=0, upper_anchors=0,
                   visible_owned_lower_points=0, owner_uncertain_points=0,
                   withheld_slots=0, trainable_points=0)
    videos = set()
    for frame in frames:
        fid = frame['id']
        if fid in seen:
            raise ValueError('Duplicate frame')
        seen.add(fid)
        videos.add(frame['video_id'])
        if frame.get('people_visible') != 2 or frame.get('referee_visible') is not False:
            raise ValueError('Only visually screened two-person samples allowed')
        if frame.get('usage_permission') != 'unverified' or frame.get('training_eligible') is not False:
            raise ValueError('Do not silently clear source permissions')
        if frame.get('leakage_group') not in doc.get('reserved_source_groups', []):
            raise ValueError('Unreserved source group')
        if frame.get('source_group_independence_verified') is not False:
            raise ValueError('Local athlete IDs are not globally independent IDs')
        w, h = frame['width'], frame['height']
        if type(w) is not int or type(h) is not int or min(w, h) <= 0:
            raise ValueError('Invalid dimensions')
        if set(frame['athletes']) != OWNERS:
            raise ValueError('Exactly two local appearance owners required')
        for athlete in frame['athletes'].values():
            for key in ('head', 'torso'):
                if athlete[key] is not None:
                    coordinate(athlete[key], w, h)
                    summary['upper_anchors'] += 1
        for point in frame['points']:
            if point['id'] in points_seen:
                raise ValueError('Duplicate point ID')
            points_seen.add(point['id'])
            if point['kind'] not in KINDS or point['status'] not in STATUSES:
                raise ValueError('Invalid landmark kind/status')
            if point['owner'] not in OWNERS | {None} or point.get('side') != 'unknown':
                raise ValueError('Unknown owner/unsupported anatomical side')
            if point.get('review_origin') not in {'AI_visual_approximation', 'user_candidate_edit'}:
                raise ValueError('Missing point provenance')
            if doc['label_origin'] == 'AI_visual_approximation' and point['review_origin'] != doc['label_origin']:
                raise ValueError('User changes need a separate revision')
            if point['status'] == 'withheld':
                if point['xy'] is not None or point['uncertainty_radius_px'] is not None:
                    raise ValueError('Hidden/withheld landmarks must have no coordinate')
                summary['withheld_slots'] += 1
            else:
                coordinate(point['xy'], w, h)
                radius = point['uncertainty_radius_px']
                if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not math.isfinite(radius) or not 1 <= radius <= 64:
                    raise ValueError('Invalid approximate region radius')
                if point['status'] == 'visible':
                    if point['owner'] not in OWNERS:
                        raise ValueError('Visible training candidate needs an owner')
                    summary['visible_owned_lower_points'] += 1
                else:
                    if point['owner'] is not None:
                        raise ValueError('Uncertain ownership must be null')
                    summary['owner_uncertain_points'] += 1
        if folder is not None:
            from PIL import Image
            path = inside(folder, frame['image_file'])
            if sha(path) != frame['image_sha256']:
                raise ValueError('Changed source frame')
            with Image.open(path) as img:
                if img.size != (w, h):
                    raise ValueError('Wrong source dimensions')
        summary['frames'] += 1
        summary['athlete_instances'] += 2
    summary['videos'] = len(videos)
    return summary


def reserve_against_eval(doc, video_ids=(), leakage_groups=(), image_hashes=()):
    """Reject reuse even when frames differ but athletes/source pool are unresolved."""
    for f in doc['frames']:
        if f['video_id'] in video_ids or f['leakage_group'] in leakage_groups or f['image_sha256'] in image_hashes:
            raise ValueError('AI annotation source overlaps independent evaluation')


def ownership_records(doc):
    validate(doc)
    return [dict(frame_id=f['id'], video_id=f['video_id'], image_file=f['image_file'],
                 image_sha256=f['image_sha256'], leakage_group=f['leakage_group'],
                 point_id=p['id'], kind=p['kind'], owner=p['owner'], xy=p['xy'],
                 uncertainty_radius_px=p['uncertainty_radius_px'], side='unknown',
                 upper_anchors=copy.deepcopy(f['athletes']),
                 label_origin=doc['label_origin'], training_eligible=False,
                 blockers=['source_usage_unverified'], independent_ground_truth=False)
            for f in doc['frames'] for p in f['points'] if p['status'] == 'visible']


def require_trainable(doc):
    validate(doc)
    raise ValueError('Annotation candidates only: source usage remains unverified; no optimizer input')


def validate_revision(doc, original, parent_sha256):
    validate(doc)
    if doc.get('label_origin') != 'user_revision_of_AI_candidate' or doc.get('parent_ai_sha256') != parent_sha256:
        raise ValueError('Revision belongs to a different AI packet')
    for key, value in original.items():
        if key not in {'frames', 'label_origin'} and doc.get(key) != value:
            raise ValueError('Revision changed immutable document metadata: ' + key)
    if len(doc['frames']) != len(original['frames']):
        raise ValueError('Revision changed frame set')
    for f, src in zip(doc['frames'], original['frames']):
        for key, value in src.items():
            if key not in {'points', 'athletes'} and f.get(key) != value:
                raise ValueError('Revision changed immutable source metadata: ' + key)
        for owner in OWNERS:
            for key, value in src['athletes'][owner].items():
                if key not in {'head', 'torso'} and f['athletes'][owner].get(key) != value:
                    raise ValueError('Revision changed local athlete appearance metadata')
        originals = {p['id']:p for p in src['points']}
        for p in f['points']:
            if p['review_origin'] == 'AI_visual_approximation' and p != originals.get(p['id']):
                raise ValueError('Edited/new point needs user edit provenance')


def build(root, seed_path, template, icons, output):
    from PIL import Image, ImageDraw
    root, output = Path(root), Path(output)
    if output.exists():
        raise ValueError('Fresh output required; original AI packet is immutable')
    seed = read(seed_path)
    doc = dict(schema_version=1, dataset_kind='ai_visible_ownership_candidates',
               label_origin='AI_visual_approximation', annotation_author=seed['annotation_author'],
               review_method=seed['review_method'], date=seed['date'],
               independent_ground_truth=False, identity_verified=False,
               training_eligible=False, coco_pose_export_eligible=False,
               split='ai_weak_train_candidate_only', independent_accuracy=None, risk_label=None,
               reserved_source_groups=[], frames=[], exclusions=seed['excluded_original_user_video_ids'],
               exclusion_reason=seed['exclusion_reason'],
               source_group_note='Two videos share an instructor/unresolved pool; not two independent athlete groups.',
               seed_sha256=sha(seed_path))
    output.mkdir(parents=True)
    (output / 'frames').mkdir()
    for source in seed['sources']:
        receipt_path = inside(root, source['receipt'])
        receipt = read(receipt_path)
        if receipt['video_id'] != source['video_id'] or receipt['training_eligible'] is not False:
            raise ValueError('Source receipt changed')
        if 'unverified' not in receipt['usage_permission']:
            raise ValueError('Review source permission explicitly, not by implication')
        group = receipt['leakage_group']
        doc['reserved_source_groups'].append(group)
        for row in source['frames']:
            sample = next(s for s in receipt['samples'] if s['source_frame_index'] == row['index'])
            path = inside(receipt_path.parent, sample['file'])
            if sha(path) != sample['sha256']:
                raise ValueError('Raw sample differs from intake receipt')
            fid = f"{source['video_id']}_{row['index']:05d}"
            image_file = f'frames/{fid}.png'
            shutil.copyfile(path, output / image_file)
            anchors = row['anchors']
            athletes = {owner: dict(appearance=source['athletes'][owner],
                                     head=anchors[2*i], torso=anchors[2*i+1],
                                     identity_scope='local_visual_hypothesis_not_tracking_GT')
                        for i, owner in enumerate(('A', 'B'))}
            points = []
            for owner, kind, x, y, radius in row['points']:
                points.append(dict(id=f'{fid}_p{len(points):02d}', owner=owner, kind=kind,
                                   xy=[x,y], uncertainty_radius_px=radius, side='unknown',
                                   status='visible' if owner else 'owner_uncertain',
                                   review_origin='AI_visual_approximation'))
            for owner, kind in row['withheld']:
                points.append(dict(id=f'{fid}_p{len(points):02d}', owner=owner, kind=kind,
                                   xy=None, uncertainty_radius_px=None, side='unknown',
                                   status='withheld', review_origin='AI_visual_approximation'))
            doc['frames'].append(dict(id=fid, video_id=source['video_id'],
                source_frame_index=row['index'], pts_s=sample['pts_s'], pose=row['pose'],
                image_file=image_file, image_sha256=sample['sha256'], width=sample['width'],
                height=sample['height'], source_receipt_sha256=sha(receipt_path),
                source_video_sha256=receipt['source_sha256'], leakage_group=group,
                source_group_independence_verified=False, people_visible=2, referee_visible=False,
                training_eligible=False, usage_permission='unverified', athletes=athletes, points=points))
    doc['reserved_source_groups'] = sorted(set(doc['reserved_source_groups']))
    summary = validate(doc, output)
    write(output / 'annotations_ai.json', doc)
    records = ownership_records(doc)
    write(output / 'ownership_candidates.json', dict(records=records, summary=summary,
          training_eligible=False, independent_ground_truth=False, risk_label=None))
    # Embed local PNGs so review works without a server or additional downloads.
    payload = dict(document=doc, parent_sha256=sha(output / 'annotations_ai.json'), images={})
    for f in doc['frames']:
        payload['images'][f['id']] = 'data:image/png;base64,' + base64.b64encode((output/f['image_file']).read_bytes()).decode()
    html = Path(template).read_text(encoding='utf-8')
    html = html.replace('__PAYLOAD__', json.dumps(payload, ensure_ascii=True).replace('</', '<\\/'))
    html = html.replace('__ICONS__', Path(icons).read_text(encoding='utf-8'))
    (output / 'review.html').write_text(html, encoding='utf-8')
    tiles = []
    colors = {'A': '#007d91', 'B': '#c45500', None: '#666666'}
    for f in doc['frames']:
        with Image.open(output/f['image_file']) as raw:
            tile = raw.convert('RGB')
        draw = ImageDraw.Draw(tile)
        for owner, athlete in f['athletes'].items():
            for xy in (athlete['head'], athlete['torso']):
                if xy:
                    x,y=xy
                    draw.rectangle((x-3,y-3,x+3,y+3),fill=colors[owner])
        for p in f['points']:
            if p['xy'] is not None:
                x,y=p['xy']; radius=p['uncertainty_radius_px']
                draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=colors[p['owner']],width=2)
                draw.text((x+4,y+4), f"{p['owner'] or '?'} {p['kind']}",fill=colors[p['owner']],stroke_width=1,stroke_fill='white')
        tile = tile.resize((480,270))
        framed = Image.new('RGB',(480,300),'white')
        framed.paste(tile,(0,30));ImageDraw.Draw(framed).text((8,8),f"{f['video_id']} f{f['source_frame_index']} / {f['pose']}",fill='black')
        tiles.append(framed)
    montage = Image.new('RGB',(1440,1200),'white')
    for i,tile in enumerate(tiles):
        montage.paste(tile,((i%3)*480,(i//3)*300))
    montage.save(output / 'ai_labels_contact_sheet.jpg',quality=94)
    write(output / 'summary.json',summary)
    manifest = {str(p.relative_to(output)).replace('\\','/'):sha(p)
                for p in sorted(output.rglob('*')) if p.is_file()}
    write(output / 'manifest.json',dict(files=manifest, summary=summary, optimizer_updates=0,
          expert_heads_modified=0, original_models_modified=0, independent_accuracy=None))
    print(json.dumps(summary))


def main():
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest='command',required=True)
    build_parser=sub.add_parser('build')
    build_parser.add_argument('--root',type=Path,required=True)
    build_parser.add_argument('--output',type=Path,required=True)
    build_parser.add_argument('--seed',type=Path,default=Path(__file__).with_name('ai_video_seed_v1.json'))
    build_parser.add_argument('--template',type=Path,default=Path(__file__).with_name('ai_video_review.html'))
    build_parser.add_argument('--icons',type=Path,required=True)
    check=sub.add_parser('validate')
    check.add_argument('--packet',type=Path,required=True)
    check.add_argument('--labels',type=Path)
    check.add_argument('--require-trainable',action='store_true')
    args=ap.parse_args()
    if args.command=='build':
        build(args.root,args.seed,args.template,args.icons,args.output)
    else:
        doc=read(args.labels or args.packet/'annotations_ai.json')
        if args.labels:
            validate_revision(doc, read(args.packet/'annotations_ai.json'), sha(args.packet/'annotations_ai.json'))
        result=validate(doc,args.packet)
        for relative,expected in read(args.packet/'manifest.json')['files'].items():
            if sha(inside(args.packet,relative)) != expected:
                raise ValueError('Changed immutable packet file: '+relative)
        if args.require_trainable:
            require_trainable(doc)
        print(json.dumps(result))


if __name__=='__main__':
    main()
