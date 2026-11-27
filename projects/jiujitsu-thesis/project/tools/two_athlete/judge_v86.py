"""v86 judgement-based annotation (no point placement): the annotator judges RTMW's displayed hips/knees/ankles.
Schema 'judge-v86' per frame: athlete_instance {A: idx|None, B: idx|None} (indices into the stored RTMW instances),
per athlete per joint {occlusion: L0-L3, verdict: correct|opponent|wrong_position|missing|undecidable}.
Also: aggregation into the eval outcome vocabulary, and agreement with the point-based eval (eval_v79) on frames that
have both, aligned by RTMW INSTANCE (not by A/B label) so different A/B naming does not count as disagreement.
Limits: one model only (RTMW), no distance-based metrics, judges see the model answer (anchoring bias)."""
import json
import math
from collections import Counter
from pathlib import Path

JOINTS = ('left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle')
IDX = dict(left_hip=11, right_hip=12, left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)
OCC = ('unreviewed', 'L0', 'L1', 'L2', 'L3')
VERDICTS = ('unreviewed', 'correct', 'opponent', 'wrong_position', 'missing', 'undecidable')
TO_OUTCOME = dict(correct='correct', opponent='opponent_swap', wrong_position='position_drift', missing='missing', undecidable='undecidable')
POSITIONS = (None, 'ashi_garami', 'outside_ashi', 'saddle', 'fifty_fifty', 'other_entanglement', 'non_entanglement')
SCHEMA = 'judge-v86'
SCORE_MIN = 0.3
RTMW_ROOT = Path('D:/Assign/JIUJITSU/data/derived/two_athlete/eval_inference_v77/rtmo_rtmw')


def model_instances(pred_doc):
    """Per frame: list of RTMW instances with box + 6 lower joints (xy, score). Order = stored order (index is the id)."""
    out = {}
    for f in pred_doc['frames']:
        out[f['source_frame_index']] = [dict(box=p['box_xyxy'], score=p['detector_score'],
                                             joints={n: dict(xy=p['xy'][i], score=p['scores'][i]) for n, i in IDX.items()})
                                        for p in f['people']]
    return out


def default_instances(instances):
    """Two highest-scoring instances; A = the one whose box top is higher on screen (head-up rule), B = the other."""
    order = sorted(range(len(instances)), key=lambda i: -(instances[i]['score'] or 0))[:2]
    if len(order) == 2:
        a, b = sorted(order, key=lambda i: instances[i]['box'][1])
        return dict(A=a, B=b)
    return dict(A=order[0] if order else None, B=None)


def blank_review(manifest, instances_by_frame, defaults):
    frames = []
    for im in manifest['images']:
        i = im['source_frame_index']; d = defaults.get(str(i), {})
        frames.append(dict(source_frame_index=i, review_status='pending',
                           shot_or_replay_transition=d.get('shot_or_replay_transition', None), position_name=d.get('position_name'),
                           notes='', athlete_instance=default_instances(instances_by_frame.get(i, [])),
                           athletes={a: {j: dict(occlusion='unreviewed', verdict='unreviewed') for j in JOINTS} for a in ('A', 'B')}))
    return dict(schema=SCHEMA, source_group=manifest.get('source_group'), source_sha256=manifest['source_sha256'], reviewer_id=None,
                model='rtmo_rtmw', not_ground_truth=True, frames=frames)


def validate(review, manifest, instances_by_frame):
    if review.get('schema') != SCHEMA or review.get('source_sha256') != manifest['source_sha256']:
        raise ValueError('Schema or source mismatch')
    if review.get('not_ground_truth') is not True: raise ValueError('Cannot approve ground truth')
    if [f['source_frame_index'] for f in review['frames']] != [im['source_frame_index'] for im in manifest['images']]:
        raise ValueError('Frame list mismatch')
    stats = Counter()
    for f in review['frames']:
        n = len(instances_by_frame.get(f['source_frame_index'], []))
        if f['review_status'] not in ('pending', 'complete'): raise ValueError('Bad status')
        if f['shot_or_replay_transition'] not in (None, True, False) or f.get('position_name') not in POSITIONS: raise ValueError('Bad frame field')
        if not isinstance(f.get('notes'), str) or len(f['notes']) > 4000: raise ValueError('Bad notes')
        ai = f['athlete_instance']
        if set(ai) != {'A', 'B'} or any(v is not None and (type(v) is not int or not 0 <= v < n) for v in ai.values()):
            raise ValueError('Bad instance assignment')
        if ai['A'] is not None and ai['A'] == ai['B']: raise ValueError('A and B cannot share one instance')
        complete = f['review_status'] == 'complete'
        if complete and (not review.get('reviewer_id') or f['shot_or_replay_transition'] is None or not f['position_name']):
            raise ValueError('Complete frame needs reviewer, transition and position')
        if set(f['athletes']) != {'A', 'B'}: raise ValueError('Expected A and B')
        for a, joints in f['athletes'].items():
            if set(joints) != set(JOINTS): raise ValueError('Expected 6 joints')
            for j in joints.values():
                if j['occlusion'] not in OCC or j['verdict'] not in VERDICTS: raise ValueError('Bad joint value')
                if complete and (j['occlusion'] == 'unreviewed' or j['verdict'] == 'unreviewed'): raise ValueError('Incomplete joint')
                if j['occlusion'] == 'L3' and j['verdict'] not in ('unreviewed', 'undecidable'): raise ValueError('L3 joint must be undecidable')
                if ai[a] is None and j['verdict'] in ('correct', 'opponent', 'wrong_position'): raise ValueError('No instance: only missing/undecidable')
                stats[j['verdict']] += 1
        stats['complete_frames'] += complete
    return dict(stats, ground_truth_approved=False)


def records(review, meta_condition=None, group=None):
    """Complete frames -> one record per judged joint in the eval outcome vocabulary."""
    out = []
    for f in review['frames']:
        if f['review_status'] != 'complete': continue
        for a, joints in f['athletes'].items():
            for name, j in joints.items():
                outcome = 'undecidable' if (f['shot_or_replay_transition'] is True or j['occlusion'] == 'L3') else TO_OUTCOME[j['verdict']]
                out.append(dict(group=group, source_frame_index=f['source_frame_index'], athlete=a, instance=f['athlete_instance'][a],
                                joint=name, joint_type=name.split('_')[1], occlusion=j['occlusion'], outcome=outcome,
                                position_name=f['position_name'], condition=meta_condition))
    return out


def summarize(recs):
    scored = [r for r in recs if r['outcome'] != 'undecidable']
    def block(sub):
        s = [r for r in sub if r['outcome'] != 'undecidable']
        return dict(scored=len(s), correct_rate=(sum(r['outcome'] == 'correct' for r in s) / len(s)) if s else None,
                    outcomes=dict(Counter(r['outcome'] for r in sub)))
    res = dict(all=block(recs), by_occlusion={k: block([r for r in recs if r['occlusion'] == k]) for k in ('L0', 'L1', 'L2')},
               by_condition={c: block([r for r in recs if r['condition'] == c]) for c in sorted({r['condition'] for r in recs if r['condition']})},
               by_joint_type={t: block([r for r in recs if r['joint_type'] == t]) for t in ('hip', 'knee', 'ankle')},
               note='judged against displayed RTMW output (one model); no distance thresholds; anchoring bias possible')
    res['all']['scored'] = len(scored)
    return res


def cohen_kappa(pairs):
    cats = sorted({c for p in pairs for c in p}); n = len(pairs)
    if not n: return None
    po = sum(a == b for a, b in pairs) / n
    pa = Counter(a for a, _ in pairs); pb = Counter(b for _, b in pairs)
    pe = sum(pa[c] * pb[c] for c in cats) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else None


def agreement_with_points(judge_review, point_rows):
    """point_rows: eval_v79 records (auto mode, rtmo_rtmw) for the same group, each with athlete/joint/outcome and the
    instance index chosen by box-IoU matching (`instance`). Align by (frame, RTMW instance, joint name)."""
    jr = {}
    for r in records(judge_review):
        if r['instance'] is not None: jr[(r['source_frame_index'], r['instance'], r['joint'])] = r['outcome']
    pairs = [(p['outcome'], jr[(p['source_frame_index'], p['instance'], p['joint'])])
             for p in point_rows if p.get('instance') is not None and (p['source_frame_index'], p['instance'], p['joint']) in jr]
    both = [(a, b) for a, b in pairs if a != 'undecidable' and b != 'undecidable']
    return dict(pairs=len(pairs), both_decidable=len(both),
                exact_agreement=(sum(a == b for a, b in both) / len(both)) if both else None,
                kappa=cohen_kappa(both), confusion=dict(Counter(f'{a}->{b}' for a, b in pairs)),
                correct_rate_points=(sum(a == 'correct' for a, _ in both) / len(both)) if both else None,
                correct_rate_judge=(sum(b == 'correct' for _, b in both) / len(both)) if both else None)


def point_rows_with_instance(point_review, pred_doc, meta, group, thr=0.05):
    """Run the eval_v79 point scoring for RTMW and attach the instance index each GT athlete was matched to."""
    import eval_v77 as ev
    import eval_v79 as e9
    preds = e9.add_hips(pred_doc)
    pf = {f['source_frame_index']: f['people'] for f in preds['frames']}
    rows = []
    with e9.with_hips():
        for f in point_review['frames']:
            if f['review_status'] != 'complete': continue
            boxes = {a['athlete_id']: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for a in f['athletes']}
            assign = ev.match_athletes(boxes, pf[f['source_frame_index']])
            for r in ev.score_frame(f, pf[f['source_frame_index']], thr):
                r.update(group=group, instance=assign.get(r['athlete'])); rows.append(r)
    return rows
