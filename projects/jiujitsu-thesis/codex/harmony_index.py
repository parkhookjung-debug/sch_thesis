"""Bounded ZIP-directory inspection of the pinned public Harmony4D release."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import zipfile

from public_bjj_prepare import RangeFile, HARMONY_REVISION
from recovery_probe import atomic_json, digest, read

URL = f'https://huggingface.co/datasets/Jyun-Ting/Harmony4D/resolve/{HARMONY_REVISION}/train/03_grappling2.zip'
SIZE = 16950485012


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / 'index_receipt.json'
    if receipt.exists():
        meta = read(receipt)
        for name, sha in meta['files'].items():
            if digest(output / name) != sha:
                raise ValueError('Changed index artifact')
        print('Index verified offline; no network.')
        return
    remote = RangeFile(URL, budget=32 * 1024 * 1024)
    if remote.size != SIZE:
        raise ValueError('Archive size differs from pinned HF metadata')
    with zipfile.ZipFile(remote) as archive:
        rows = [{'name': i.filename, 'size': i.file_size, 'compressed_size': i.compress_size,
                 'crc32': i.CRC, 'header_offset': i.header_offset, 'method': i.compress_type}
                for i in archive.infolist()]
    atomic_json(output / 'index.json', rows)
    for name in ('harmony_index.py', 'public_bjj_prepare.py', 'recovery_probe.py'):
        shutil.copyfile(Path(__file__).with_name(name), output / name)
    atomic_json(receipt, {'revision': HARMONY_REVISION, 'url': URL, 'archive_bytes': SIZE,
                         'archive_etag': remote.etag, 'range_bytes': remote.transferred,
                         'archive_lfs_sha256_unverified_whole_file': '996e539b8a5037460a27ef141dccccfe37b4760f4b15dfcea45d59c2784ada6d',
                         'members': len(rows), 'files': {p.name: digest(p) for p in output.iterdir() if p.is_file()},
                         'full_archive_downloaded': False})
    print({'members': len(rows), 'range_bytes': remote.transferred,
           'suffix_counts': dict(Counter(Path(r['name']).suffix for r in rows))})
    print(rows[:5])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('data/external/harmony4d_v1/index'))
    run(parser.parse_args().output)
