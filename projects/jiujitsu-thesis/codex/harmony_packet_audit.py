"""Connect the inspected publisher packet to existing readiness/group checks."""
import argparse
from pathlib import Path
from recovery_probe import atomic_json, digest, read
from harmony_subset import verify
from training_readiness import readiness_blockers, validate_group_splits


def readiness_row(sample, subject):
    return {'sample_sequence': sample['source']['sequence'], 'frame': sample['source']['frame'],
            'publisher_instance_id': subject['publisher_instance_id'],
            'task': 'body_pose', 'image_verified': sample['image_verified'],
            'usage_cleared': False, 'labels_reviewed': False, 'group_verified': False,
            'split': sample['split'],
            'group_ids': [sample['all_camera_group'], sample['conservative_subject_pool_group']]}


def run(root, output):
    packet = root / 'data/external/harmony4d_v1/subset_v1'
    checkpoint = read(packet / 'checkpoint.json')
    if checkpoint['status'] != 'complete':
        raise ValueError('Incomplete source packet')
    verify(packet, checkpoint)
    rows = []
    for i in range(6):
        sample = read(packet / f'sample_{i:02d}.json')
        for subject in sample['subjects']:
            row = readiness_row(sample, subject)
            row['blockers'] = readiness_blockers(row)
            rows.append(row)
    try:
        validate_group_splits(rows)
    except ValueError as error:
        training_gate = {'accepted': False, 'reason': str(error)}
    else:
        raise RuntimeError('Unreviewed packet unexpectedly passed training gate')
    report = {'source_checkpoint_sha256': digest(packet / 'checkpoint.json'),
              'code_hashes': {n: digest(Path(__file__).with_name(n)) for n in
                             ('harmony_packet_audit.py', 'harmony_subset.py', 'training_readiness.py', 'public_bjj_prepare.py', 'recovery_probe.py')},
              'images': 6, 'publisher_instances': 12, 'current_trainer_eligible': 0,
              'readiness_rows': rows, 'actual_training_gate': training_gate,
              'optimizer_steps': 0, 'expert_annotations_modified': False,
              'developer_visual_screening': {'reviewer': 'AI developer, not independent expert',
                                             'frames_viewed': 6, 'standing_frames': 6,
                                             'ground_leg_entanglement_frames': 0,
                                             'scope': 'only these selected frames, not the full archive'},
              'decision': 'schema_ready_but_target_coverage_and_supervision_contract_unresolved'}
    if output.exists():
        if read(output) != report:
            raise ValueError('Audit changed; choose a new output')
        print('Harmony readiness audit verified offline.')
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, report)
    print('6 images, 12 publisher instances; current reviewed-data trainer rejected as expected; no training.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('data/derived/two_athlete/harmony_audit_v1/audit.json'))
    args = parser.parse_args()
    run(args.root.resolve(), args.output)
