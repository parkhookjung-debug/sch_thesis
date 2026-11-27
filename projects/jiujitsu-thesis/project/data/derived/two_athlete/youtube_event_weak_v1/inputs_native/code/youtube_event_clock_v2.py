"""Normalize actual native-sample age fields; retain original input receipt."""
import argparse
from pathlib import Path
import shutil
from heel_setup_geometry_probe_v1 import read, sha, write


def normalize(source, output):
    if output.exists():
        raise ValueError('New corrected input directory required')
    receipt = read(source / 'receipt.json')
    for relative, digest in receipt['files'].items():
        if sha(source / relative) != digest:
            raise ValueError('Original input changed')
    output.mkdir(parents=True)
    for relative in receipt['files']:
        if relative in ('windows.json', 'plan.json'):
            continue
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
    windows = read(source / 'windows.json')
    for window in windows:
        window['rgb_sample_ages_s'] = window['native_sample_ages_s']
        window['rgb_sample_clock'] = 'source PTS age relative to regular 12.5fps targets'
    plan = read(source / 'plan.json')
    plan['clock_normalization'] = 'inherited schedule-age field replaced with actual native source age'
    plan['original_input_receipt_sha256'] = sha(source / 'receipt.json')
    write(output / 'windows.json', windows)
    write(output / 'plan.json', plan)
    shutil.copyfile(Path(__file__), output / 'code/youtube_event_clock_v2.py')
    write(output / 'receipt.json', dict(files={str(p.relative_to(output)): sha(p)
          for p in sorted(output.rglob('*')) if p.is_file()}, original_input_receipt_sha256=sha(source / 'receipt.json'),
          maximum_actual_sample_age_s=max(a for w in windows for a in w['rgb_sample_ages_s']),
          new_encoder_examples=0, independent_ground_truth=False))
    print('Actual native RGB age fields normalized; original preparation preserved')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    normalize(args.source, args.output)
