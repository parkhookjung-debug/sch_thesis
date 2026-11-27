"""Separate human semantic clarification; never rewrite the v26 reference."""
import copy

from heel_interval_v26 import blank as old_blank, validate as old_validate, canonical, packet_id

LABELS = ('entanglement', 'heel_control_visible', 'other_foot_control',
          'other_or_none', 'unassessable', 'unreviewed')
SCHEMA = 'heel-semantic-review-v34'


def blank(packet, slot, qa=False):
    review = old_blank(packet, slot, qa)
    review['schema'] = SCHEMA
    return review


def validate(review, packet, slot, qa=False):
    if not isinstance(review, dict) or review.get('schema') != SCHEMA:
        raise ValueError('Separate v34 semantic review required')
    projected = copy.deepcopy(review)
    projected['schema'] = 'heel-interval-review-v26'
    counts = {key: 0 for key in LABELS}
    for clip in projected.get('clips', {}).values():
        for row in clip.get('segments', []):
            label = row.get('label')
            if label not in LABELS:
                raise ValueError('Invalid semantic label')
            counts[label] += 1
            if label == 'other_foot_control':
                row['label'] = 'other_or_none'
    status = old_validate(projected, packet, slot, qa)
    status['counts'] = counts
    status['taxonomy'] = 'heel_hook_shaped_grip_vs_other_foot_control'
    status['optimizer_approved'] = False
    return status


def export_reference(packet, review, qa=False):
    validate(review, packet, review['reviewer_slot'], qa)
    if qa or not review['submitted']:
        raise ValueError('Submitted real semantic review required')
    return dict(schema='heel-semantic-reference-v34', packet_id=packet['packet_id'],
        rows=[dict(id=c['id'], duration_s=c['duration_s'], **copy.deepcopy(review['clips'][c['id']]))
              for c in packet['clips']], taxonomy=packet['taxonomy'],
        annotation_source='human_model_assisted', prediction_exposure=True,
        independent_test=False, optimizer_approved=False, injury_labels=None,
        old_reference_replaced=False)
