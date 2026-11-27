"""Freeze existing weak targets and verify all reused/fine feature provenance."""
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read, sha, write
from youtube_event_weak_v1 import weak_targets
from youtube_event_diversity_v2 import folds
from youtube_event_spatial_v3 import SETTINGS, FINE_TILES

ROOT = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')


def check_files(folder, receipt_name='receipt.json', field='files'):
    receipt = read(folder / receipt_name)
    for name, digest in receipt[field].items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or sha(path) != digest:
            raise ValueError('Frozen artifact changed: ' + name)
    return receipt


def prepare(phase):
    old = ROOT / 'youtube_event_diversity_v2'
    check_files(old / 'inputs')
    check_files(old / 'features')
    windows = read(old / 'inputs/windows.json')
    labels = read(old / 'inputs/weak_labels_snapshot.json')
    protected = read(old / 'inputs/plan.json')['protected_before']
    for result in read(old / 'training/summary.json')['models']:
        if not result['alias_of']:
            path = old / 'training' / result['checkpoint']
            if sha(path) != result['checkpoint_sha256']:
                raise ValueError('Prior model changed')
            protected[str(path)] = sha(path)
    inputs = phase / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    write(inputs / 'windows.json', windows)
    write(inputs / 'weak_labels_snapshot.json', labels)
    write(inputs / 'plan.json', dict(settings=SETTINGS, fine_tiles=[list(t) for t in FINE_TILES],
          folds=folds(labels['clips']), labels_unchanged=True,
          original_input_receipt_sha256=sha(old / 'inputs/receipt.json'),
          original_feature_receipt_sha256=sha(old / 'features/receipt.json'),
          reused_global_and_coarse_features=True, protected_before=protected,
          independent_ground_truth=False, no_new_manual_coordinates=True,
          source_groups_already_used_for_development=True,
          code_hashes={n: sha(Path(__file__).with_name(n)) for n in
                       ('youtube_event_spatial_data_v3.py', 'youtube_event_spatial_v3.py',
                        'youtube_event_spatial_model_v3.py', 'youtube_event_diversity_v2.py')}))
    write(inputs / 'receipt.json', dict(files={n: sha(inputs / n) for n in
          ('windows.json', 'weak_labels_snapshot.json', 'plan.json')}, independent_ground_truth=False))
    return inputs


def tutorial(phase):
    inputs = phase / 'inputs'
    check_files(inputs)
    plan = read(inputs / 'plan.json')
    old = ROOT / 'youtube_event_diversity_v2'
    check_files(old / 'features')
    if sha(old / 'features/receipt.json') != plan['original_feature_receipt_sha256']:
        raise ValueError('Prior features no longer match')
    fine_folder = phase / 'features/tutorial'
    check_files(fine_folder)
    fine_plan = read(fine_folder / 'plan.json')
    if fine_plan['input_receipt_sha256'] != plan['original_input_receipt_sha256'] or fine_plan['tiles'] != plan['fine_tiles']:
        raise ValueError('Small crops belong to another source or geometry')
    labels, windows = read(inputs / 'weak_labels_snapshot.json'), read(inputs / 'windows.json')
    y = np.array([w['weak_targets'] for w in windows], np.float32)
    weights = np.array([w['weak_weights'] for w in windows], np.float32)
    for clip in labels['clips']:
        pos = [i for i, w in enumerate(windows) if w['clip'] == clip['key']]
        expected_y, expected_weight = weak_targets([windows[i]['source_center_s'] for i in pos], clip, labels)
        if not np.array_equal(y[pos], expected_y) or not np.array_equal(weights[pos], expected_weight):
            raise ValueError('Weak targets or mask changed')
    arrays = dict(global_features=np.load(old / 'features/global_rgb.npy', allow_pickle=False),
                  coarse=np.load(old / 'features/raw_seven_views.npy', allow_pickle=False)[:, 1:],
                  fine=np.load(fine_folder / 'fine_raw.npy', allow_pickle=False))
    expected = dict(global_features=(304, 512), coarse=(304, 6, 512), fine=(304, 20, 512))
    if any(v.shape != expected[k] or not np.isfinite(v).all() for k, v in arrays.items()):
        raise ValueError('Tutorial feature contract differs')
    return labels, windows, y, weights, arrays


def competition(phase):
    old = ROOT / 'heel_hook_rgb_tiles_v1'
    check_files(old / 'features', 'inference_receipt.json', 'arrays')
    check_files(old / 'inputs_ready', 'input_receipt.json')
    fine_folder = phase / 'features/competition'
    check_files(fine_folder)
    if read(fine_folder / 'plan.json')['input_receipt_sha256'] != sha(old / 'inputs_ready/input_receipt.json'):
        raise ValueError('Competition crops belong to another source')
    arrays = dict(global_features=np.load(old / 'features/global_features.npy', allow_pickle=False),
                  coarse=np.load(old / 'features/tile_features.npy', allow_pickle=False),
                  fine=np.load(fine_folder / 'fine_raw.npy', allow_pickle=False))
    expected = dict(global_features=(74, 512), coarse=(74, 6, 512), fine=(74, 20, 512))
    if any(v.shape != expected[k] or not np.isfinite(v).all() for k, v in arrays.items()):
        raise ValueError('Competition feature contract differs')
    return read(old / 'inputs_ready/input_plan.json'), read(old / 'inputs_ready/windows.json'), arrays
