"""v88 body-box repair: classify saved boxes against the athlete's own annotated joints, store corrected boxes in a
separate store (data/annotations/box_fix_v88/<group>/head.json + revisions), and merge them into a COPY of the point
annotations for evaluation (data/derived/two_athlete/eval_v88_merged_annotations). Original annotations are never modified.
Fix doc per group: {schema, frames: {"<frame>": {"A": [x1,y1,x2,y2]|None, "B": [...]|None, "status": "fixed"|"kept"}}}."""
import hashlib
import json
from pathlib import Path

ROOT = Path('D:/Assign/JIUJITSU')
POINTS = ROOT/'data/annotations/eval_v79'
FIXES = ROOT/'data/annotations/box_fix_v88'
MERGED = ROOT/'data/derived/two_athlete/eval_v88_merged_annotations'
SCHEMA = 'box-fix-v88'


def inside(b, p, m=3):
    return b is not None and b[0] - m <= p[0] <= b[2] + m and b[1] - m <= p[1] <= b[3] + m


def classify(athlete, other):
    pts = [k['xy'] for k in athlete['keypoints'].values() if k['xy']]
    b = athlete['body_box']
    if athlete['identity_visibility'] != 'identifiable': return 'not_identifiable'
    if not pts: return 'no_points'
    if b is None: return 'no_box'
    own = sum(inside(b, p) for p in pts) / len(pts)
    oth = sum(inside(other['body_box'], p) for p in pts) / len(pts) if other['body_box'] else 0
    if own >= 0.8: return 'ok'
    if oth >= 0.8 and own < 0.5: return 'box_swapped'
    if max(p[1] for p in pts) > b[3] + 3: return 'box_misses_legs'
    return 'box_point_mismatch'


def latest(dirpath):
    head = Path(dirpath)/'head.json'
    if not head.exists(): return None, None
    rev = json.loads(head.read_text(encoding='utf-8'))['revision']
    return rev, json.loads((Path(dirpath)/'revisions'/f'{rev}.json').read_text(encoding='utf-8'))


def load_points():
    out = {}
    for head in sorted(POINTS.glob('*/reviewer_1/head.json')):
        _, c = latest(head.parent); out[head.parent.parent.name] = c['review']
    return out


def queue(points):
    """Frame-level work items: problem frames first (by group order), then frames whose two boxes are both ok."""
    items = []
    for g, r in points.items():
        for f in r['frames']:
            if f['review_status'] != 'complete': continue
            A = {a['athlete_id']: a for a in f['athletes']}
            cls = {'A': classify(A['A'], A['B']), 'B': classify(A['B'], A['A'])}
            problem = any(c not in ('ok', 'not_identifiable', 'no_points') for c in cls.values())
            items.append(dict(group=g, frame=f['source_frame_index'], classes=cls, problem=problem))
    return sorted(items, key=lambda x: (not x['problem'], x['group'], x['frame']))


def blank_fix(group):
    return dict(schema=SCHEMA, source_group=group, frames={})


def validate_fix(doc, manifest):
    if doc.get('schema') != SCHEMA: raise ValueError('Schema mismatch')
    sizes = {str(i['source_frame_index']): (i['width'], i['height']) for i in manifest['images']}
    for k, v in doc['frames'].items():
        if k not in sizes: raise ValueError('Unknown frame')
        if v.get('status') not in ('fixed', 'kept'): raise ValueError('Bad status')
        W, H = sizes[k]
        for a in ('A', 'B'):
            b = v.get(a)
            if b is None: continue
            if not (isinstance(b, list) and len(b) == 4 and 0 <= b[0] < b[2] <= W and 0 <= b[1] < b[3] <= H): raise ValueError('Bad box')
    return True


def merge(points, fixes):
    """Return copies of point reviews with body_box replaced by fixed boxes (status 'fixed'); records what changed."""
    import copy
    out, log = {}, []
    for g, r in points.items():
        r = copy.deepcopy(r); fx = (fixes.get(g) or {}).get('frames', {})
        for f in r['frames']:
            v = fx.get(str(f['source_frame_index']))
            if not v or v['status'] != 'fixed': continue
            for a in f['athletes']:
                nb = v.get(a['athlete_id'])
                if nb is not None and a['identity_visibility'] == 'identifiable' and nb != a['body_box']:
                    log.append([g, f['source_frame_index'], a['athlete_id'], a['body_box'], nb]); a['body_box'] = nb
        out[g] = r
    return out, log


def write_merged(merged, log):
    """Store merged reviews in the review-store layout so existing eval/gtbox code can read them (derived copy)."""
    for g, r in merged.items():
        d = MERGED/g/'reviewer_1'; (d/'revisions').mkdir(parents=True, exist_ok=True)
        data = json.dumps(dict(parent_revision=None, saved_at='MERGED_V88', review=r), ensure_ascii=False, sort_keys=True).encode() + b'\n'
        h = hashlib.sha256(data).hexdigest(); (d/'revisions'/f'{h}.json').write_bytes(data)
        (d/'head.json').write_text(json.dumps(dict(revision=h)), encoding='utf-8')
    (MERGED/'merge_log.json').write_text(json.dumps(log, ensure_ascii=False), encoding='utf-8')
