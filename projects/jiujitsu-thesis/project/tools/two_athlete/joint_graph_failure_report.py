"""Classify decoder bottlenecks, not human-labeled errors or physical occlusion."""
import argparse
from collections import Counter
from pathlib import Path

from recovery_probe import atomic_json, read
from joint_ownership_graph import LEGS, SLOTS
from joint_graph_audit import verified


def category(record, slot):
    if record['temporal'][slot]['xy'] is not None:
        return 'unverified_output_not_proven_correct'
    data = record['graph']
    side = SLOTS[slot][1]
    if any(data['diagnostics']['retained_peak_counts'][j] == 0 for j in LEGS[side][0]):
        return 'missing_at_least_one_joint_peak'
    if data['diagnostics']['whole_leg_pool'][side] == 0:
        return 'peaks_exist_but_no_supported_leg_chain'
    options = data['options'][slot]
    if not options:
        return 'candidates_claimed_by_other_body_link'
    if not any(o['direct_anchor'] for o in options):
        return 'no_unique_current_body_link_or_anchored_bridge'
    return 'assignment_margin_or_temporal_consistency'


def run(args):
    result = {}
    for label, folder in (('low', args.low), ('high', args.high)):
        verified(folder, 2)
        clips = []
        for clip in range(2):
            counts, representatives = Counter(), {}
            for i in range(clip*21, (clip+1)*21):
                record = read(folder/f'frame_{i:03d}.json')
                for slot in range(4):
                    reason = category(record, slot)
                    counts[reason] += 1
                    representatives.setdefault(reason, dict(index=i, source_frame=record['frame'],
                                                            slot=list(SLOTS[slot]), video=record['video']))
            clips.append(dict(counts=dict(counts), first_examples=representatives, opportunities=84))
        result[label] = clips
    packet = dict(results=result, independent_ground_truth=False, accuracy=None,
                  disclaimer='Decoder bottlenecks, not actual visibility, correctness or total video coverage.')
    if args.output.exists():
        raise ValueError('Do not overwrite a previous diagnostic')
    atomic_json(args.output, packet)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('low', 'high', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())
