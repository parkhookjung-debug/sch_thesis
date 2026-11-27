"""Freeze source roles, weak targets, excluded groups and the local study protocol."""
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read, sha, write
from youtube_event_weak_v1 import weak_targets
from youtube_event_diversity_v2 import folds
from heel_event_consistency_v6 import SETTINGS, ARMS, observed_windows

ROOT = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
OLD = ROOT/'youtube_event_diversity_v2'
STABILITY = ROOT/'heel_event_stability_v5'
CODE = ('heel_event_consistency_v6.py','heel_event_consistency_data_v6.py',
        'heel_event_consistency_features_v6.py','heel_event_consistency_model_v6.py',
        'heel_event_consistency_train_v6.py')


def checked(folder,receipt='receipt.json'):
    record = read(folder/receipt)
    for name,digest in record['files'].items():
        path = (folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or sha(path)!=digest:
            raise ValueError('Frozen artifact changed')
    return record


def prepare(phase):
    checked(OLD/'inputs')
    checked(OLD/'features')
    labels = read(OLD/'inputs/weak_labels_snapshot.json')
    windows = read(OLD/'inputs/windows.json')
    for clip in labels['clips']:
        positions = [i for i,w in enumerate(windows) if w['clip']==clip['key']]
        y,weights = weak_targets([windows[i]['source_center_s'] for i in positions],clip,labels)
        if not np.array_equal(y,np.asarray([windows[i]['weak_targets'] for i in positions],np.float32)) or not np.array_equal(weights,np.asarray([windows[i]['weak_weights'] for i in positions],np.float32)):
            raise ValueError('AI weak targets or unknown mask changed')
    selected = observed_windows(windows)
    if len(windows)!=304 or len(selected)!=90:
        raise ValueError('Expected304windows/90weak observed/214unknown')
    protected = dict(read(STABILITY/'plan.json')['protected'])
    for folder in (STABILITY,ROOT/'youtube_event_spatial_v3/coarse_uniform_control'):
        for path in sorted(folder.rglob('*')):
            if path.is_file() and path.suffix in ('.json','.pt','.md'):
                protected[str(path)] = sha(path)
    stage = Path(__file__).resolve().parent
    inputs = phase/'inputs'
    inputs.mkdir(parents=True,exist_ok=True)
    write(inputs/'windows.json',selected)
    write(inputs/'weak_labels_snapshot.json',labels)
    write(inputs/'plan.json',dict(settings=SETTINGS,arms=list(ARMS),folds=folds(labels['clips']),
          protected=protected,original_input_receipt_sha256=sha(OLD/'inputs/receipt.json'),
          original_feature_receipt_sha256=sha(OLD/'features/receipt.json'),
          encoder_sha256=read(OLD/'inputs/plan.json')['cnn_model_sha256'],
          source_groups_already_development_used=True,independent_test=False,
          training_unknown_windows=0,training_competition_windows=0,
          training_uses_only_selected_fold_groups=True,labels_unchanged=True,
          code_sha256={n:sha(stage/n) for n in CODE},
          protocol='local_frozen_before_v6_results_not_public_preregistration',
          hypothesis='augmentation/consistency reduce held-source flip gap without degrading original weak-label BCE',
          paper='https://arxiv.org/abs/1610.02242',
          adaptation='paired MSE principle only, frozen RGB, weak observed grip only; no temporal ensemble/teacher/full paper reproduction'))
    write(inputs/'receipt.json',dict(files={n:sha(inputs/n) for n in ('plan.json','windows.json','weak_labels_snapshot.json')},
          total_source_windows=304,observed_weak_windows=90,weak_positive=36,weak_negative=54,
          unknown_excluded=214,independent_accuracy=None))
    return inputs


def load(phase):
    checked(phase/'inputs')
    plan = read(phase/'inputs/plan.json')
    if sha(OLD/'features/receipt.json')!=plan['original_feature_receipt_sha256']:
        raise ValueError('Wrong original features')
    checked(OLD/'features')
    checked(phase/'features')
    windows = read(phase/'inputs/windows.json')
    original_windows = read(OLD/'inputs/windows.json')
    indices = {w['key']:i for i,w in enumerate(original_windows)}
    original = np.load(OLD/'features/raw_seven_views.npy',allow_pickle=False)[[indices[w['key']] for w in windows]]
    mirror = np.load(phase/'features/mirror_raw.npy',allow_pickle=False)
    if original.shape!=(90,7,512) or mirror.shape!=original.shape or not np.isfinite(original).all() or not np.isfinite(mirror).all():
        raise ValueError('Observed90seven-view contract')
    y = np.array([w['weak_targets'] for w in windows],np.float32)
    weights = np.array([w['weak_weights'] for w in windows],np.float32)
    return plan,read(phase/'inputs/weak_labels_snapshot.json'),windows,y,weights,original,mirror
