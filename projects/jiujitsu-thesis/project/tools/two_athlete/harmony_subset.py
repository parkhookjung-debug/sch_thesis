"""Small publisher-label inspection packet; not reviewed BJJ training data."""
import argparse
import io
import os
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import zipfile
import zlib

import numpy as np
from PIL import Image, ImageDraw

from harmony_index import URL, SIZE
from public_bjj_prepare import RangeFile, HARMONY_REVISION
from recovery_probe import atomic_json, digest, read

COMMIT = '88065b1b0b89b92b824615e1ea930f317e5b1367'
MAPPING = [(1, 11, 'left_hip'), (2, 12, 'right_hip'), (4, 13, 'left_knee'),
           (5, 14, 'right_knee'), (7, 15, 'left_ankle'), (8, 16, 'right_ankle')]
CODE_FILES = ('harmony_subset.py', 'harmony_index.py', 'public_bjj_prepare.py', 'recovery_probe.py')


class ArrayUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {('numpy', 'ndarray'): np.ndarray, ('numpy', 'dtype'): np.dtype}
        multiarray = getattr(getattr(np, '_core', None), 'multiarray', None)
        if multiarray is None:
            multiarray = np.core.multiarray
        for prefix in ('numpy.core.multiarray', 'numpy._core.multiarray'):
            allowed[(prefix, '_reconstruct')] = multiarray._reconstruct
            allowed[(prefix, 'scalar')] = multiarray.scalar
        if (module, name) not in allowed:
            raise ValueError('Disallowed pickle global: ' + module + '.' + name)
        return allowed[(module, name)]


def load_publisher_npy(data):
    if len(data) > 128 * 1024:
        raise ValueError('Annotation too large')
    stream = io.BytesIO(data)
    version = np.lib.format.read_magic(stream)
    if version != (1, 0):
        raise ValueError('Unreviewed NPY version')
    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    if shape != () or dtype != np.dtype('O'):
        raise ValueError('Expected publisher scalar object array')
    value = ArrayUnpickler(stream).load()
    if stream.read() or not isinstance(value, np.ndarray) or value.shape != () or value.dtype != object:
        raise ValueError('Unexpected object container')
    result = value.item()
    if not isinstance(result, dict) or set(result) != {'aria01', 'aria02'}:
        raise ValueError('Expected two publisher instance IDs')
    return result


def adapt(poses, boxes, width, height):
    if set(poses) != set(boxes) or set(poses) != {'aria01', 'aria02'}:
        raise ValueError('Pose/box subject mismatch')
    rows = []
    for subject in sorted(poses):
        xy, box = np.asarray(poses[subject]), np.asarray(boxes[subject])
        if (xy.shape != (45, 2) or box.shape != (4,) or xy.dtype.kind not in 'fi'
                or box.dtype.kind not in 'fi' or not np.isfinite(xy).all() or not np.isfinite(box).all()
                or box[2] <= box[0] or box[3] <= box[1] or width <= 0 or height <= 0):
            raise ValueError('Invalid SMPL45 projection or mesh box')
        candidates = [None] * 17
        for source, target, name in MAPPING:
            x, y = map(float, xy[source])
            candidates[target] = {'xy': [x, y], 'source_index': source, 'name': name,
                                  'in_image': 0 <= x < width and 0 <= y < height,
                                  'visibility': None, 'confidence': None,
                                  'origin': 'publisher_smpl_projection_not_manual_landmark'}
        rows.append({'publisher_instance_id': subject, 'global_athlete_id': None,
                     'smpl45_xy': xy.tolist(), 'publisher_mesh_box_xyxy': box.tolist(),
                     'coco17_semantic_candidates': candidates, 'training_loss_weights': [0] * 17,
                     'foot_mapping': None, 'independent_review': 'pending', 'training_eligible': False})
    return rows


def select(index):
    names = {row['name'] for row in index}
    sequences = sorted({n.split('/')[1] for n in names if n.startswith('03_grappling2/') and len(n.split('/')) > 2})[:2]
    if len(sequences) != 2:
        raise ValueError('Need two sequences')
    plan = []
    for sequence in sequences:
        prefix = f'03_grappling2/{sequence}'
        images = sorted(n for n in names if re.fullmatch(re.escape(prefix) + r'/exo/cam01/images/\d{5}\.jpg', n))
        matched = []
        for image in images:
            frame = Path(image).stem
            pose = f'{prefix}/processed_data/poses2d/cam01/{frame}.npy'
            box = f'{prefix}/processed_data/bbox/cam01/{frame}.npy'
            if pose in names and box in names:
                matched.append({'sequence': sequence, 'camera': 'cam01', 'frame': int(frame),
                                'image': image, 'poses': pose, 'boxes': box})
        if len(matched) < 10:
            raise ValueError('Insufficient matching samples')
        plan += [matched[int((len(matched) - 1) * q)] for q in (.1, .5, .9)]
    if len({r['image'] for r in plan}) != 6:
        raise ValueError('Expected six unique fixed samples')
    return plan


def preview(image, task, subjects, output):
    canvas = Image.new('RGB', (1600, 660), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), f"Harmony4D | {task['sequence']} {task['camera']} frame {task['frame']} | NOT independent GT", fill='black')
    original = image.copy()
    original.thumbnail((790, 580))
    overlay = image.copy()
    marks = ImageDraw.Draw(overlay)
    for i, subject in enumerate(subjects):
        color = ('red', 'cyan')[i]
        points = subject['coco17_semantic_candidates']
        for a, b in ((11, 13), (13, 15), (12, 14), (14, 16), (11, 12)):
            if points[a]['in_image'] and points[b]['in_image']:
                marks.line([tuple(points[a]['xy']), tuple(points[b]['xy'])], fill=color, width=4)
        for target in range(11, 17):
            p = points[target]
            if p['in_image']:
                x, y = p['xy']
                marks.ellipse((x-6, y-6, x+6, y+6), fill=color)
                marks.text((x+8, y), f"{subject['publisher_instance_id']}:{p['source_index']}", fill=color)
    overlay.thumbnail((790, 580))
    canvas.paste(original, ((800-original.width)//2, 55+(580-original.height)//2))
    canvas.paste(overlay, (800+(800-overlay.width)//2, 55+(580-overlay.height)//2))
    draw.text((12, 640), 'Left: original. Right: six lower-body SMPL projections per publisher ID. In-image does NOT mean visible.', fill='black')
    canvas.save(output, quality=95)


def verify(output, checkpoint):
    for name, expected in checkpoint.get('artifacts', {}).items():
        if digest(output / name) != expected:
            raise ValueError('Packet artifact changed: ' + name)
    for name, expected in checkpoint['provenance']['code_hashes'].items():
        if digest(output / name) != expected:
            raise ValueError('Code snapshot changed')
    for index, sha in checkpoint['completed'].items():
        path = output / f'sample_{int(index):02d}.json'
        if digest(path) != sha:
            raise ValueError('Completed row changed')
        for name, expected in read(path)['files'].items():
            if Path(name).name != name or digest(output / name) != expected:
                raise ValueError('Sample source/preview changed')


def run(args):
    root = args.root.resolve()
    index_dir = root / 'data/external/harmony4d_v1/index'
    receipt = read(index_dir / 'index_receipt.json')
    if digest(index_dir / 'index.json') != receipt['files']['index.json']:
        raise ValueError('Pinned archive index changed')
    plan = select(read(index_dir / 'index.json'))
    vendor = root / 'data/derived/two_athlete/vendor/harmony4d'
    commit = subprocess.check_output(['git', '-C', str(vendor), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != COMMIT or subprocess.check_output(['git', '-C', str(vendor), 'status', '--porcelain'], text=True).strip():
        raise ValueError('Official data loader changed')
    provenance = {'revision': HARMONY_REVISION, 'code_commit': COMMIT, 'url': URL,
                  'index_sha256': digest(index_dir / 'index.json'), 'plan': plan,
                  'mapping': [list(v) for v in MAPPING], 'numpy': np.__version__,
                  'code_hashes': {n: digest(Path(__file__).with_name(n)) for n in CODE_FILES},
                  'per_run_archive_transfer_limit': 48*1024*1024,
                  'selection': 'first_two_sequences_cam01_at_10_50_90_percent_before_inspection'}
    checkpoint_path = args.output / 'checkpoint.json'
    if checkpoint_path.exists():
        checkpoint = read(checkpoint_path)
        if checkpoint['provenance'] != provenance:
            raise ValueError('Provenance changed; use new output')
        verify(args.output, checkpoint)
        if checkpoint['status'] == 'complete':
            print('Harmony packet verified offline; no download or conversion.')
            return
    else:
        if any(p.name != '.running.lock' for p in args.output.iterdir()):
            raise ValueError('Nonempty output without checkpoint')
        for name in CODE_FILES:
            shutil.copyfile(Path(__file__).with_name(name), args.output / name)
        checkpoint = {'provenance': provenance, 'completed': {}, 'transfers': [], 'status': 'in_progress'}
        atomic_json(checkpoint_path, checkpoint)
    pending = [i for i in range(6) if str(i) not in checkpoint['completed']]
    remote = RangeFile(URL, budget=48*1024*1024)
    if remote.size != SIZE or remote.etag != receipt['archive_etag']:
        raise ValueError('Archive identity changed')
    transfer = {'bytes': 0, 'finished': False}
    checkpoint['transfers'].append(transfer)
    try:
        with zipfile.ZipFile(remote) as archive:
            for i in pending[:args.max_samples]:
                task = plan[i]
                files, local = {}, {}
                for kind in ('image', 'poses', 'boxes'):
                    info = archive.getinfo(task[kind])
                    if info.file_size > 4*1024*1024 or info.compress_size > 4*1024*1024:
                        raise ValueError('Oversized selected member')
                    name = f'{i:02d}_{kind}' + Path(info.filename).suffix
                    path = args.output / name
                    if path.exists():
                        data = path.read_bytes()
                        if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                            raise ValueError('Partial source file changed')
                    else:
                        data = archive.read(info)
                        temporary = path.with_suffix(path.suffix + '.part')
                        temporary.write_bytes(data)
                        os.replace(temporary, path)
                    files[name] = digest(path)
                    local[kind] = path
                image = Image.open(local['image']).convert('RGB')
                image.load()
                subjects = adapt(load_publisher_npy(local['poses'].read_bytes()),
                                 load_publisher_npy(local['boxes'].read_bytes()), image.width, image.height)
                name = f'preview_{i:02d}.jpg'
                preview(image, task, subjects, args.output / name)
                files[name] = digest(args.output / name)
                row = {'source': task, 'width': image.width, 'height': image.height,
                       'subjects': subjects, 'files': files, 'image_verified': True,
                       'label_origin': 'publisher_multi_view_model_derived',
                       'split': 'development_quarantine', 'all_camera_group': f"Harmony4D:03_grappling2:{task['sequence']}",
                       'conservative_subject_pool_group': 'Harmony4D:03_grappling2:unresolved_subject_pool',
                       'usage_clearance': 'pending_data_component_scope_review',
                       'global_subjects_verified': False, 'training_eligible': False}
                path = args.output / f'sample_{i:02d}.json'
                atomic_json(path, row)
                checkpoint['completed'][str(i)] = digest(path)
                transfer['bytes'] = remote.transferred
                atomic_json(checkpoint_path, checkpoint)
                print(f"Prepared {i}: {task['sequence']}:{task['frame']} {image.size}; two SMPL45 projections", flush=True)
        transfer.update(bytes=remote.transferred, finished=True)
    finally:
        transfer['bytes'] = remote.transferred
        atomic_json(checkpoint_path, checkpoint)
    if len(checkpoint['completed']) == 6:
        rows = [read(args.output / f'sample_{i:02d}.json') for i in range(6)]
        summary = {'status': 'complete_preparation_only', 'images': 6, 'publisher_instances': 12,
                   'mapped_lower_body_candidates': 72,
                   'in_image_lower_body_candidates': sum(p['in_image'] for r in rows for s in r['subjects'] for p in s['coco17_semantic_candidates'] if p),
                   'training_eligible': 0, 'optimizer_steps': 0, 'accuracy': None,
                   'range_bytes_this_subset': sum(t['bytes'] for t in checkpoint['transfers']),
                   'index_range_bytes_separate': receipt['range_bytes'],
                   'full_archive_downloaded': False, 'held_out_test': False}
        atomic_json(args.output / 'summary.json', summary)
        checkpoint.update(status='complete', artifacts={'summary.json': digest(args.output / 'summary.json')})
        atomic_json(checkpoint_path, checkpoint)
    print(f"Checkpoint {len(checkpoint['completed'])}/6; range bytes this run {remote.transferred}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('data/external/harmony4d_v1/subset_v1'))
    parser.add_argument('--max-samples', type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.max_samples <= 6:
        parser.error('max-samples must be 1..6')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running.lock'
    with lock.open('x', encoding='ascii') as stream:
        stream.write(str(os.getpid()))
    try:
        run(args)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
