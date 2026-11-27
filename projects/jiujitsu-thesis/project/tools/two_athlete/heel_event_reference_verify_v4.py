"""Check offline QA isolation without approving scripted or human ground truth."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_event_reference_v4 import validate


def verify(phase, qa_name):
    packet = read(phase / 'packet/blind_packet.json')
    folder = phase / qa_name
    qa = read(folder / 'qa_receipt.json')
    fixture = read(folder / 'QA-reviewer-1.json')
    checked = validate(fixture, packet, '1', allow_qa=True)
    if not checked['submitted'] or not fixture['qa_fixture']:
        raise ValueError('Expected explicitly tagged QA fixture')
    try:
        validate(fixture, packet, '1')
    except ValueError as error:
        if 'Scripted QA answers' not in str(error):
            raise
    else:
        raise ValueError('Scripted answers accepted as human reference')
    if read(phase / 'evaluation_pending/evaluation.json')['metrics'] is not None:
        raise ValueError('Pending reference has metrics')
    protected = read(phase / 'inputs/plan.json')['protected_before']
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Prior annotation or model changed')
    write(folder / 'isolation_receipt.json', dict(qa_export_rejected_as_human_reference=True,
          qa_receipt_sha256=sha(folder / 'qa_receipt.json'),
          qa_export_sha256=sha(folder / 'QA-reviewer-1.json'),
          expert_reviews_received=0, independent_accuracy=None, model_training_steps=0,
          prior_protected_files_unchanged=len(protected)))
    print('Offline QA isolated; scripted labels rejected; pending metrics null; prior states unchanged')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    parser.add_argument('--qa-name', choices=('qa_C', 'qa_D'), required=True)
    args = parser.parse_args()
    verify(args.phase, args.qa_name)
