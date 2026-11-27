"""Fixed development-only screening of previously uninspected Harmony sequences."""
import argparse
import io
import os
from pathlib import Path
import re
import shutil
import zipfile
import zlib

from PIL import Image, ImageDraw
from harmony_index import URL, SIZE
from public_bjj_prepare import RangeFile
from recovery_probe import atomic_json, digest, read

CODE = ('harmony_screen.py', 'harmony_index.py', 'public_bjj_prepare.py', 'recovery_probe.py')
BUDGET = 64 * 1024 * 1024
EXCLUDED = ('001_grappling2', '003_grappling2')


def select(index):
    names = {r['name'] for r in index}
    groups = {}
    for name in sorted(names):
        match = re.fullmatch(r'03_grappling2/(\d{3}_grappling2)/exo/cam01/images/(\d{5})\.jpg', name)
        if not match or match[1] in EXCLUDED:
            continue
        sequence, frame = match.groups()
        prefix = f'03_grappling2/{sequence}/processed_data'
        pose, box = f'{prefix}/poses2d/cam01/{frame}.npy', f'{prefix}/bbox/cam01/{frame}.npy'
        if pose in names and box in names:
            groups.setdefault(sequence, []).append(dict(sequence=sequence, camera='cam01',
                                                       frame=int(frame), image=name, poses=pose, boxes=box))
    if not groups:
        raise ValueError('No uninspected matching sequences')
    plan = []
    for sequence, rows in sorted(groups.items()):
        if len(rows) < 10:
            raise ValueError('Too few matched frames: ' + sequence)
        plan.extend(rows[int((len(rows)-1)*q)] for q in (.1, .5, .9))
    if len({r['image'] for r in plan}) != len(plan):
        raise ValueError('Duplicate selection')
    return plan


def verify(output, checkpoint):
    allowed = {str(i) for i in range(len(checkpoint['provenance']['plan']))}
    if not set(checkpoint['completed']) <= allowed:
        raise ValueError('Unexpected completed index')
    for name, sha in checkpoint['provenance']['code_hashes'].items():
        if Path(name).name != name or digest(output / name) != sha:
            raise ValueError('Code snapshot changed')
    for key, sha in checkpoint['completed'].items():
        row = output / f'sample_{int(key):02d}.json'
        if digest(row) != sha:
            raise ValueError('Completed sample changed')
        data = read(row)
        if data['source'] != checkpoint['provenance']['plan'][int(key)]:
            raise ValueError('Source differs from plan')
        for name, expected in data['files'].items():
            if Path(name).name != name or digest(output / name) != expected:
                raise ValueError('Completed image changed')
    for name, sha in checkpoint.get('artifacts', {}).items():
        if Path(name).name != name or digest(output / name) != sha:
            raise ValueError('Screen artifact changed')
    if checkpoint['status'] == 'complete' and set(checkpoint['completed']) != allowed:
        raise ValueError('Incomplete completion marker')


def sheets(output, rows):
    files = {}
    for first in range(0, len(rows), 6):
        canvas = Image.new('RGB', (1600, 1530), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, row in enumerate(rows[first:first+6]):
            x, y = (j % 2)*800, (j // 2)*510
            source = row['source']
            draw.text((x+10, y+8), f"{first+j:02d} | {source['sequence']} | cam01 | {source['frame']}", fill='black')
            draw.text((x+10, y+25), 'Development screening only; no action or visibility GT', fill='black')
            with Image.open(output / row['image_file']) as image:
                image = image.convert('RGB')
                image.thumbnail((790, 455))
                canvas.paste(image, (x+(800-image.width)//2, y+48))
        name = f'sheet_{first//6:02d}.jpg'
        canvas.save(output / name, quality=95)
        files[name] = digest(output / name)
    return files


def prepare(output, index, receipt, provenance, max_samples, remote_factory=RangeFile):
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'checkpoint.json'
    if path.exists():
        checkpoint = read(path)
        if checkpoint['provenance'] != provenance:
            raise ValueError('Inputs/code changed; use new output')
        verify(output, checkpoint)
        if checkpoint['status'] == 'complete':
            print('Screen verified offline; no network.')
            return checkpoint
    else:
        if any(p.name != '.running.lock' for p in output.iterdir()):
            raise ValueError('Nonempty output without checkpoint')
        for name in provenance['code_hashes']:
            shutil.copyfile(Path(__file__).with_name(name), output / name)
        checkpoint = dict(provenance=provenance, completed={}, transfers=[], status='in_progress')
        atomic_json(path, checkpoint)
    plan = provenance['plan']
    pending = [i for i in range(len(plan)) if str(i) not in checkpoint['completed']]
    if pending:
        indexed = {r['name']: r for r in index}
        remote = remote_factory(receipt['url'], budget=BUDGET)
        transfer = dict(bytes=0, finished=False)
        checkpoint['transfers'].append(transfer)
        try:
            if remote.size != receipt['archive_bytes'] or remote.etag != receipt['archive_etag']:
                raise ValueError('Archive identity changed')
            with zipfile.ZipFile(remote) as archive:
                for i in pending[:max_samples]:
                    source = plan[i]
                    info = archive.getinfo(source['image'])
                    expected = indexed[source['image']]
                    if (info.CRC != expected['crc32'] or info.file_size != expected['size']
                            or info.compress_size != expected['compressed_size']
                            or info.header_offset != expected['header_offset']
                            or info.compress_type != expected['method']):
                        raise ValueError('Member differs from pinned index')
                    if max(info.file_size, info.compress_size) > 4*1024*1024:
                        raise ValueError('Oversized image')
                    name = f'image_{i:02d}.jpg'
                    target = output / name
                    if target.exists():
                        data = target.read_bytes()
                        if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                            raise ValueError('Partial source changed')
                    else:
                        data = archive.read(info)
                        temporary = target.with_suffix('.jpg.part')
                        temporary.write_bytes(data)
                        os.replace(temporary, target)
                    with Image.open(io.BytesIO(data)) as image:
                        if image.width*image.height > 20_000_000:
                            raise ValueError('Oversized image dimensions')
                        image.load()
                        width, height = image.size
                    row = dict(source=source, image_file=name, width=width, height=height,
                               files={name: digest(target)}, split='development_quarantine',
                               screening='pending', training_eligible=False,
                               conservative_subject_pool_group='Harmony4D:03_grappling2:unresolved_subject_pool',
                               all_camera_group='Harmony4D:03_grappling2:' + source['sequence'])
                    row_path = output / f'sample_{i:02d}.json'
                    atomic_json(row_path, row)
                    checkpoint['completed'][str(i)] = digest(row_path)
                    transfer['bytes'] = remote.transferred
                    atomic_json(path, checkpoint)
                    print(f"Screen {i+1}/{len(plan)}: {source['sequence']}:{source['frame']}", flush=True)
            transfer['finished'] = True
        finally:
            transfer['bytes'] = remote.transferred
            atomic_json(path, checkpoint)
            remote.close()
    if len(checkpoint['completed']) == len(plan):
        rows = [read(output / f'sample_{i:02d}.json') for i in range(len(plan))]
        artifacts = sheets(output, rows)
        summary = dict(images=len(rows), sequences=len({r['source']['sequence'] for r in rows}),
                       range_bytes=sum(t['bytes'] for t in checkpoint['transfers']),
                       full_archive_downloaded=False, training_eligible=0, optimizer_steps=0,
                       accuracy=None, held_out_test=False, screening='pending')
        atomic_json(output / 'summary.json', summary)
        artifacts['summary.json'] = digest(output / 'summary.json')
        checkpoint.update(status='complete', artifacts=artifacts)
        atomic_json(path, checkpoint)
    return checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('data/external/harmony4d_v1/screen_v1'))
    parser.add_argument('--max-samples', type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.max_samples <= 42:
        parser.error('max-samples must be 1..42')
    directory = args.root / 'data/external/harmony4d_v1/index'
    receipt = read(directory / 'index_receipt.json')
    if (digest(directory / 'index.json') != receipt['files']['index.json']
            or receipt['url'] != URL or receipt['archive_bytes'] != SIZE):
        raise ValueError('Pinned index changed')
    index = read(directory / 'index.json')
    plan = select(index)
    if len(plan) != 42:
        raise ValueError('Expected 14 uninspected sequences with three samples each')
    provenance = dict(plan=plan, index_sha256=digest(directory / 'index.json'),
                      index_receipt_sha256=digest(directory / 'index_receipt.json'),
                      code_hashes={n: digest(Path(__file__).with_name(n)) for n in CODE},
                      selection='all_remaining_sequences_cam01_at_10_50_90_percent', budget=BUDGET)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running.lock'
    with lock.open('x', encoding='ascii') as stream:
        stream.write(str(os.getpid()))
    try:
        checkpoint = prepare(args.output, index, receipt, provenance, args.max_samples)
        print(f"Saved {len(checkpoint['completed'])}/{len(plan)}; {checkpoint['status']}")
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
