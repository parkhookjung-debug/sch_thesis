"""Explicit, model-assisted training labels; never an independent evaluation answer."""
import copy
import hashlib
import json
import math

KINDS = ('unreviewed', 'knee', 'ankle', 'nonjoint', 'uncertain')
SCOPES = ('unreviewed', 'two_athletes', 'other', 'uncertain')


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def packet_id(packet):
    return hashlib.sha256(canonical(packet)).hexdigest()


def blank(packet, slot, qa=False):
    return dict(schema='lower-candidate-review-v21', packet_id=packet['packet_id'],
                reviewer_slot=slot, annotation_source='qa' if qa else 'human_model_assisted',
                model_assisted=True, purpose='training_development_not_evaluation',
                submitted=False, descriptors={f['case']:dict(A='', B='') for f in packet['frames']},
                frames={f['key']:dict(scope='unreviewed', labels={p['id']:dict(kind='unreviewed',
                    owner=None, xy=list(p['xy'])) for p in f['proposals']}, extra=[]) for f in packet['frames']})


def valid_xy(xy, frame):
    return (isinstance(xy, list) and len(xy) == 2 and all(type(x) in (int, float) and
            math.isfinite(x) for x in xy) and 0 <= xy[0] < frame['width'] and 0 <= xy[1] < frame['height'])


def validate(review, packet, slot, qa=False):
    template = blank(packet, slot, qa)
    for field in ('schema', 'packet_id', 'reviewer_slot', 'annotation_source', 'model_assisted', 'purpose'):
        if review.get(field) != template[field]:
            raise ValueError('Immutable provenance changed: ' + field)
    if set(review) != set(template) or type(review['submitted']) is not bool:
        raise ValueError('Review fields')
    if set(review['frames']) != set(template['frames']) or set(review['descriptors']) != set(template['descriptors']):
        raise ValueError('Unknown source/frame')
    for descriptors in review['descriptors'].values():
        if set(descriptors) != {'A', 'B'} or any(not isinstance(d, str) or len(d)>200 for d in descriptors.values()):
            raise ValueError('Descriptors')
    remaining = []; total = 0; checked = 0
    for f in packet['frames']:
        r = review['frames'][f['key']]
        if set(r) != {'scope', 'labels', 'extra'} or r['scope'] not in SCOPES:
            raise ValueError('Scope contract')
        if set(r['labels']) != {p['id'] for p in f['proposals']} or not isinstance(r['extra'], list) or len(r['extra'])>32:
            raise ValueError('Candidate set changed')
        if r['scope'] == 'unreviewed':
            remaining.append(dict(frame=f['key'], reason='scope'))
        seen = set(r['labels'])
        for e in r['extra']:
            if set(e) != {'id', 'kind', 'owner', 'xy'} or not isinstance(e['id'], str) or not e['id'].startswith('manual_') or len(e['id'])>80 or e['id'] in seen:
                raise ValueError('Manual point identity')
            seen.add(e['id'])
        points = list(r['labels'].values()) + [{k:v for k,v in e.items() if k!='id'} for e in r['extra']]
        for p in points:
            if set(p) != {'kind', 'owner', 'xy'} or p['kind'] not in KINDS or not valid_xy(p['xy'], f):
                raise ValueError('Point contract')
            if p['kind'] in ('knee', 'ankle'):
                if p['owner'] not in ('A', 'B', 'unknown'):
                    raise ValueError('Joint needs explicit owner or unknown')
            elif p['owner'] is not None:
                raise ValueError('Nonjoint/uncertain/unreviewed cannot have owner')
            if p['kind'] == 'unreviewed':
                remaining.append(dict(frame=f['key'], reason='point'))
            else:
                checked += 1
            total += 1
            if p['owner'] in ('A','B') and not review['descriptors'][f['case']][p['owner']].strip():
                remaining.append(dict(frame=f['key'], reason='descriptor_'+p['owner']))
    ready = not remaining
    if review['submitted'] and not ready:
        raise ValueError('Submission incomplete')
    return dict(ready=ready, checked=checked, total=total, remaining=remaining,
                metrics=None, independent_test=False)


def export_labels(packet, review, qa=False):
    validate(review, packet, review['reviewer_slot'], qa)
    if qa or review['annotation_source'] != 'human_model_assisted' or not review['submitted']:
        raise ValueError('Only submitted human training reviews may be exported')
    rows = []
    for f in packet['frames']:
        r = review['frames'][f['key']]
        if r['scope'] != 'two_athletes':
            continue
        for ident, label in [*r['labels'].items(), *((e['id'], {k:v for k,v in e.items() if k!='id'}) for e in r['extra'])]:
            if label['kind'] not in ('knee', 'ankle', 'nonjoint'):
                continue
            rows.append(dict(frame=f['key'], source_id=f['case'], image_sha256=f['image_sha256'],
                label_id=ident, **copy.deepcopy(label), anatomical_side='unknown', limb_pair_verified=False,
                owner_trainable=label['owner'] in ('A','B'), annotation_source='human_model_assisted',
                model_assisted=True, independent_evaluation_eligible=False))
    return dict(schema='lower-candidate-training-export-v21', packet_id=packet['packet_id'],
                rows=rows, optimizer_approved=False, rights_verified=False,
                note='Explicit nonjoint points only; moved-away locations are not inferred negatives.')
