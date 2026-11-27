"""v98: merge NEW human labels into the main evaluation as a NEW version (existing v88 results are never overwritten).
Sources (read only):
  - v88 merged labels (box-fixed copy, 28 groups / 174 frames)        data/derived/two_athlete/eval_v88_merged_annotations
  - annotator-1 store for frames completed AFTER v88 (the remaining 91 of the 250 keyframes, same tool)  data/annotations/eval_v79
  - hold-out G71-G80 (10 live groups, 60 frames)                       data/annotations/holdout_v96
Frames already in the v88 copy keep their box-fixed version; newly completed frames are used as saved (their boxes are only
CHECKED with box_fix_v88.classify and the counts are reported - nothing is edited).
Predictions: the same frozen 7 models. Hold-out outputs: holdout_v96/inference (RTMW) + holdout_v96/inference_v98 (others,
eval_v98_holdout_infer.py). GT-box diagnostics are included only when every scored frame has one.
Steps:  .venv  eval_v98_merged.py build <tag>     -> data/derived/two_athlete/eval_v98_merged/<tag>/{annotations, inference, group_meta.json, build.json}
        .venv  eval_v98_merged.py eval  <tag>     -> .../<tag>/results/{results.json, results.md, group_weighted.json, confidence.json, compare_v88.md}
Typical: tag = v98_38g (after G71-G80) or v98_all (after the 91 frames too). Refuses to build when no new complete frame exists."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import eval_v82_conf as c8
import eval_v87 as E
import box_fix_v88 as BF

ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
OUTROOT = D/'eval_v98_merged'
HOLD_LABELS = ROOT/'data/annotations/holdout_v96'
MAIN_STORE = ROOT/'data/annotations/eval_v79'
HD = D/'holdout_v96'
MODELS = {'rtmo_rtmw': 'eval_inference_v77', 'rtmo_l': 'eval_inference_v77', 'rtmo_dwpose': 'eval_inference_v77', 'yolo11x_pose': 'eval_inference_v77',
          'vitpose_b': 'eval_inference_v80', 'pmpose_s': 'eval_inference_v80', 'bmp_v2': 'eval_inference_v80'}
GTBOX = {'rtmw_gtbox': 'rtmw_gtbox_v88b', 'dwpose_gtbox': 'dwpose_gtbox_v88b'}
HOLD_META = {  # docs/holdout_set_v96.md (all live; scene type not pre-classified as leg entanglement vs comparison)
    'G71': 'no_gi', 'G72': 'mixed', 'G73': 'gi', 'G74': 'no_gi', 'G75': 'no_gi', 'G76': 'no_gi', 'G77': 'gi', 'G78': 'gi', 'G79': 'gi', 'G80': 'gi'}


def complete(review):
    return [f for f in review['frames'] if f['review_status'] == 'complete']


def build(tag):
    out = OUTROOT/tag
    if out.exists(): raise SystemExit(f'{out} exists - choose a new tag (nothing overwritten)')
    base = e8.load_slot(BF.MERGED, 1)
    store = e8.load_slot(MAIN_STORE, 1)
    hold = {g: r for g, r in e8.load_slot(HOLD_LABELS, 1).items() if complete(r)}
    ann, log = {}, dict(base_frames=0, new_main_frames=0, holdout_frames=0, new_by_group={}, box_check={})
    for g, r in store.items():
        have = {f['source_frame_index'] for f in complete(base[g])} if g in base else set()
        frames = []
        for f in r['frames']:
            if f['source_frame_index'] in have: frames.append(next(x for x in base[g]['frames'] if x['source_frame_index'] == f['source_frame_index'])); log['base_frames'] += 1
            elif f['review_status'] == 'complete': frames.append(f); log['new_main_frames'] += 1; log['new_by_group'][g] = log['new_by_group'].get(g, 0) + 1
            else: frames.append(f)
        if any(f['review_status'] == 'complete' for f in frames): ann[g] = dict(r, frames=frames)
    for g, r in hold.items():
        ann[g] = r; n = len(complete(r)); log['holdout_frames'] += n; log['new_by_group'][g] = n
    if log['new_main_frames'] + log['holdout_frames'] == 0: raise SystemExit('No new complete frame - nothing to merge (by design).')
    # box check of NEW frames only (report, never edit)
    for g, n in log['new_by_group'].items():
        r = ann[g]; old = {f['source_frame_index'] for f in complete(base[g])} if g in base else set()
        for f in complete(r):
            if f['source_frame_index'] in old: continue
            A = {a['athlete_id']: a for a in f['athletes']}
            for aid in 'AB':
                c = BF.classify(A[aid], A['B' if aid == 'A' else 'A']); log['box_check'][c] = log['box_check'].get(c, 0) + 1
    # annotations (slot layout)
    for g, r in ann.items():
        d = out/'annotations'/g/'reviewer_1'; (d/'revisions').mkdir(parents=True)
        data = json.dumps(dict(parent_revision=None, saved_at='MERGED_V98', review=r), ensure_ascii=False, sort_keys=True).encode() + b'\n'
        h = hashlib.sha256(data).hexdigest(); (d/'revisions'/f'{h}.json').write_bytes(data); (d/'head.json').write_text(json.dumps(dict(revision=h)))
    # meta
    meta = json.loads((D/'segment_selection_v76/group_meta_v82.json').read_text(encoding='utf-8'))
    for g, att in HOLD_META.items():
        if g in ann:
            meta['groups'][g] = dict(decision='include', condition='holdout_live', attire=att, activity='live', activity_detail='live', camera='see_holdout_set_v96',
                                     flag_background_people=False, flag_referee=False, flag_text_overlay=False, flag_handheld=g in ('G72', 'G76', 'G78'), flag_small_subjects=g in ('G73', 'G75', 'G77', 'G80'))
    (out/'group_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    # predictions
    missing = []
    for m, root in MODELS.items():
        (out/'inference'/m).mkdir(parents=True)
        for g in ann:
            src = (HD/'inference'/m/f'{g}.json' if m == 'rtmo_rtmw' else HD/'inference_v98'/m/f'{g}.json') if g in HOLD_META else D/root/m/f'{g}.json'
            if src.exists(): shutil.copyfile(src, out/'inference'/m/f'{g}.json')
            else: missing.append(f'{m}/{g}')
    gt_ok = {}
    for k, src_tag in GTBOX.items():
        ok = True
        for g, r in ann.items():
            src = (HD/'inference_v98'/f'{k}_v98'/f'{g}.json') if g in HOLD_META else D/'eval_inference_v77'/src_tag/f'{g}.json'
            if not src.exists(): ok = False; break
            have = {f['source_frame_index'] for f in json.loads(src.read_text(encoding='utf-8'))['frames']}
            if not {f['source_frame_index'] for f in complete(r)} <= have: ok = False; break
        gt_ok[k] = ok
        if ok:
            (out/'inference'/k).mkdir(parents=True)
            for g in ann:
                src = (HD/'inference_v98'/f'{k}_v98'/f'{g}.json') if g in HOLD_META else D/'eval_inference_v77'/src_tag/f'{g}.json'
                shutil.copyfile(src, out/'inference'/k/f'{g}.json')
    log.update(groups=len(ann), frames=sum(len(complete(r)) for r in ann.values()), missing_predictions=missing, gtbox_included=gt_ok,
               note='gtbox diagnostics need: .venv-topdown eval_v98_holdout_infer.py gtbox data/annotations/holdout_v96 _v98 (hold-out) and, '
                    'if main-set frames were added, eval_infer_v77 --action gtbox on this annotation copy with a new tag')
    (out/'build.json').write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(log, ensure_ascii=False, indent=1))
    if missing: print('WARNING: missing predictions - run eval_v98_holdout_infer.py first; eval will refuse.')


def evaluate(tag):
    out = OUTROOT/tag; res_dir = out/'results'; res_dir.mkdir(exist_ok=True)
    build_log = json.loads((out/'build.json').read_text(encoding='utf-8'))
    if build_log['missing_predictions']: raise SystemExit('missing predictions: ' + ', '.join(build_log['missing_predictions'][:5]))
    meta = {g: v for g, v in json.loads((out/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = e8.load_slot(out/'annotations', 1)
    models = list(MODELS) + [k for k, ok in build_log['gtbox_included'].items() if ok]
    res, gw = None, {}
    for m in models:
        r = e9.run(ann, out/'inference', meta, [m], synthetic=False)
        if res is None: res = r
        else: res['models'].update(r['models']); res['knee_angle_2d'].update(r['knee_angle_2d'])
        preds = {g: json.loads((out/'inference'/m/f'{g}.json').read_text(encoding='utf-8')) for g in ann}
        for thr in (0.05, 0.10):
            rows = e9.evaluate(ann, preds, meta, thr)
            gw[f'{m}@{thr}'] = {c: E.group_weighted([x for x in rows if c == 'all' or x['condition'] == c])
                                for c in ('all', 'leg_entanglement', 'comparison', 'vicos_live_sparring', 'holdout_live')}
    res['annotation'] = dict(frames_by_group={g: len(complete(r)) for g, r in ann.items()}, build=build_log)
    old_root = c8.ROOT
    c8.ROOT = {k: out/'inference' for k in c8.ROOT}
    try: conf = c8.run(ann, meta, synthetic=False)
    finally: c8.ROOT = old_root
    (res_dir/'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (res_dir/'results.md').write_text(e9.report(res), encoding='utf-8')
    (res_dir/'group_weighted.json').write_text(json.dumps(gw, ensure_ascii=False, indent=1), encoding='utf-8')
    (res_dir/'confidence.json').write_text(json.dumps(conf, ensure_ascii=False, indent=1), encoding='utf-8')
    # comparison with v88 (main model)
    v88 = json.loads((D/'eval_v88_results/results.json').read_text(encoding='utf-8'))
    L = [f'# v98 합본 평가 ({tag}) — v88(28그룹 174장)과 비교', '', f"그룹 {len(ann)} · 프레임 {sum(len(complete(r)) for r in ann.values())} (새로 더한 프레임: 본 평가 {build_log['new_main_frames']}, 홀드아웃 {build_log['holdout_frames']})",
         f"새 프레임 몸 박스 점검: {build_log['box_check']}", '', '| 모델 | v88 정확도 @0.05 | 합본 정확도 @0.05 | 합본 그룹 가중(전체) | 합본 홀드아웃만(그룹 가중) |', '| --- | ---: | ---: | --- | --- |']
    for m in MODELS:
        a = v88['models'].get(m, {}).get('auto@0.05', {}); b = res['models'][m]['auto@0.05']
        g_all = gw[f'{m}@0.05']['all']; g_h = gw[f'{m}@0.05']['holdout_live']
        fmt = lambda s: f"{s['ownership_position_rate']:.3f}" if s else '—'
        L.append(f"| {m} | {fmt(a)} | {fmt(b)} | {g_all['macro']:.3f} ({g_all['lo']:.3f}–{g_all['hi']:.3f}) | " + (f"{g_h['macro']:.3f} ({g_h['lo']:.3f}–{g_h['hi']:.3f})" if g_h else '—') + ' |')
    (res_dir/'compare_v88.md').write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    {'build': build, 'eval': evaluate}[sys.argv[1]](sys.argv[2])
