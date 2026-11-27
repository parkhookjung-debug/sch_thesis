"""v100 step 3 — failure diagnosis on G71-G80 (EXPLORATORY, uses the labels for diagnosis only; NOT an independent test).
Per group: camera type (docs/holdout_set_v96.md), scene cuts in the tracked span (HSV-histogram correlation < 0.5 between
consecutive dense frames), tracker identity events (box jumps IoU<0.3 between consecutive tracked boxes; coast frames;
test keyframes where the tracker link is the GT-oracle's OTHER athlete), mask swaps (test keyframes where the SAM 2 mask of A
overlaps GT body box of B more than A's, point and box prompts), per-group accuracy change of ①L / ②P / ②P→①L vs B0 and the
per-group AUROC of the v96 video warning vs score (where both classes exist).
Outputs: followup2_v100/diag.json + figures fig_d1_group_effects.png, fig_d2_mask_swap_example.png, fig_d3_switch_vs_gain.png"""
import collections
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import track_link_v90 as T
import eda_v98 as EDA

ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
F = D/'followup2_v100'
HD = D/'holdout_v96'
GROUPS = [f'G{i}' for i in range(71, 81)]
CAMERA = {'G71': '고정·근접', 'G72': '손 카메라', 'G73': '먼 카메라', 'G74': '고정·근접', 'G75': '먼 카메라', 'G76': '손 카메라', 'G77': '먼 카메라',
          'G78': '손 카메라', 'G79': '고정·근접', 'G80': '먼 카메라'}
CAM_COL = {'고정·근접': '#4C78A8', '먼 카메라': '#F28E2B', '손 카메라': '#E45756'}


def cuts(g, frames):
    video = json.loads((HD/'packets'/g/'packet_v79.json').read_text(encoding='utf-8'))['video_path']
    cap = cv2.VideoCapture(video); want = set(frames); cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frames[0] - 60)); idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    prev, n = None, 0
    while idx <= frames[-1]:
        ok, bgr = cap.read()
        if not ok: break
        if idx in want:
            h = cv2.calcHist([cv2.cvtColor(cv2.resize(bgr, (320, 180)), cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256]); cv2.normalize(h, h)
            if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_CORREL) < 0.5: n += 1
            prev = h
        idx += 1
    cap.release(); return n


def tracker_events(g, ann_g, pred):
    dd = json.loads((HD/'dense'/f'{g}.json').read_text(encoding='utf-8')); byi = {f['frame']: f for f in dd['frames']}; order = sorted(byi)
    fr = {f['source_frame_index']: f for f in ann_g['frames']}; keys = dd['annotated']; k0 = keys[0]
    tracks = T.init_tracks(fr[k0], pred[k0], byi[k0]['people']); jumps = coast = 0; link_swap = 0; link_none = 0; link_other = 0
    prev = {a: (tracks[a]['box'] if tracks.get(a) else None) for a in 'AB'}
    with e9.with_hips():
        for idx in order:
            if idx <= k0: continue
            tracks = T.step(tracks, byi[idx]['people'])
            for a in 'AB':
                t = tracks.get(a)
                if not t: continue
                if t.get('coast', 0): coast += 1
                elif prev[a] is not None and ev.iou(prev[a], t['box']) < 0.3: jumps += 1
                prev[a] = t['box']
            if idx in keys[1:]:
                link = T.link_from_tracks(tracks, pred[idx]); orc = T.oracle_pair(fr[idx], pred[idx])
                for a, o in (('A', 'B'), ('B', 'A')):
                    if link.get(a) is None: link_none += 1
                    elif link.get(a) == orc.get(o): link_swap += 1
                    elif link.get(a) != orc.get(a): link_other += 1   # a third instance (other person / duplicate)
    return dict(dense_frames=len(order), box_jumps=jumps, coast_track_frames=coast, keyframe_link_swaps=link_swap, keyframe_link_none=link_none, keyframe_link_other=link_other)


def mask_swaps(g, ann_g, tag):
    root = F/f'sam2_{tag}'/'holdout'/g
    if (root/'FAILED.txt').exists() or not root.exists(): return None
    fr = {f['source_frame_index']: f for f in ann_g['frames']}; keys = sorted(fr)[1:]; sw = empty = n = 0
    for k in keys:
        p = root/f'kf_{k:05d}.png'
        if not p.exists(): continue
        lab = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE); A = {a['athlete_id']: a for a in fr[k]['athletes']}
        for aid, val in (('A', 1), ('B', 2)):
            ys, xs = np.nonzero(lab == val); other = 'B' if aid == 'A' else 'A'
            if not A[aid]['body_box']: continue
            n += 1
            if not len(xs): empty += 1; continue
            mb = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
            if A[other]['body_box'] and ev.iou(mb, A[other]['body_box']) > ev.iou(mb, A[aid]['body_box']): sw += 1
    return dict(athlete_keyframes=n, swapped=sw, empty=empty, swap_rate=sw / n if n else None)


def warn_per_group():
    """Re-derive the v96 per-joint warning / score values (same code path as the frozen scorer) and group them - diagnosis only."""
    import eval_holdout_v96 as HO, eval_v92_warn as W, eval_v93_vidwarn as V, eval_v94_longtrack as LT, track_leg_v90 as L
    hold = {g: r for g, r in e8.load_slot(HO.LABELS, 1).items()}
    dev = HO.dev_side(); meta = {g: dict(condition='holdout_live', activity='live') for g in hold}; preds = {}
    for g in hold:
        for f in e9.add_hips(json.loads((HD/'inference/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))['frames']: preds[('rtmo_rtmw', g, f['source_frame_index'])] = f['people']
    WM = W.MODELS; W.MODELS = {'rtmo_rtmw': WM['rtmo_rtmw']}; o1, o2 = L.RTMW, T.DENSE; L.RTMW, T.DENSE = HD/'dense_rtmw', HD/'dense'
    try:
        with e9.with_hips():
            recs, featcache, pct = W.records(meta, hold, preds); ctx = LT.contexts_once(hold, preds)
    finally:
        W.MODELS, L.RTMW, T.DENSE = WM, o1, o2
    for r in recs:
        s = preds[('rtmo_rtmw', r['group'], r['frame'])][r['instance']]['lower'][r['pred_joint']]['score']; r['feats'] = dict(r['feats'], score_pct=float(HO.cdf(dev['dev_scores'], s)))
    rs = LT.evaluate([dict(r, y=int(r['outcome'] == 'opponent_swap')) for r in recs], ctx, preds, featcache, pct, hold)
    warn = W.pred_lr(dev['model'], W.matrix(rs, V.TFEATS)); score = np.array([-r['feats']['score_pct'] for r in rs]); y = np.array([r['y'] for r in rs])
    out = {}
    for g in GROUPS:
        m = np.array([r['group'] == g for r in rs])
        out[g] = dict(joints=int(m.sum()), swaps=int(y[m].sum()), auroc_warn=W.auroc(warn[m], y[m]) if 0 < y[m].sum() < m.sum() else None,
                      auroc_score=W.auroc(score[m], y[m]) if 0 < y[m].sum() < m.sum() else None)
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8'); EDA.setup_font()
    ann = e8.load_slot(ROOT/'data/annotations/holdout_v96', 1)
    sc = json.loads((F/'score.json').read_text(encoding='utf-8')); pg = sc['_per_group']
    wpg = warn_per_group()
    rows = {}
    for g in GROUPS:
        pred = {f['source_frame_index']: f['people'] for f in e9.add_hips(json.loads((HD/'inference/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))['frames']}
        dd = json.loads((HD/'dense'/f'{g}.json').read_text(encoding='utf-8'))
        acc = lambda name: pg[name][g]['correct'] / pg[name][g]['n'] if pg[name][g]['n'] else None
        rows[g] = dict(camera=CAMERA[g], cuts=cuts(g, sorted(f['frame'] for f in dd['frames'])), **tracker_events(g, ann[g], pred),
                       mask_point=mask_swaps(g, ann[g], 'gate'), mask_box=mask_swaps(g, ann[g], 'box'),
                       acc_B0=acc('B0'), d_1L=acc('①L') - acc('B0'), d_2P=acc('②P') - acc('B0'), d_21=acc('②P→①L') - acc('B0'),
                       opp_B0=pg['B0'][g]['opp'], opp_1L=pg['①L'][g]['opp'], opp_2P=pg['②P'][g]['opp'], warn=wpg[g])
        print(g, rows[g], flush=True)
    (F/'diag.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    # fig d1: per-group accuracy change, coloured by camera
    fig, ax = plt.subplots(figsize=(9, 3.6)); x = np.arange(len(GROUPS)); w = 0.27
    for i, (key, lab, col) in enumerate((('d_1L', '① 추적+다리 재배정', '#4C78A8'), ('d_2P', '② 마스크+가린 입력', '#F28E2B'), ('d_21', '②→① 결합', '#59A14F'))):
        ax.bar(x + (i - 1) * w, [rows[g][key] for g in GROUPS], w, color=col, label=lab)
    ax.axhline(0, color='black', lw=0.8); ax.set_xticks(x, [f"{g}\n{rows[g]['camera']}" for g in GROUPS], fontsize=7.5)
    for t, g in zip(ax.get_xticklabels(), GROUPS): t.set_color(CAM_COL[rows[g]['camera']])
    ax.set_ylabel('정확도 변화 (방법 - 기준선)'); ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.22))
    ax.set_title('그림 D1. 새 실전 10그룹에서 그룹별 정확도 변화 (탐색적 진단; 글자 색 = 카메라 종류)', fontsize=10)
    fig.tight_layout(); fig.savefig(F/'fig_d1_group_effects.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)
    # fig d3: identity problems vs gain of ①L
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (k, lab) in zip(axs, (('keyframe_link_swaps', '시험 키프레임에서 추적 연결이 상대 선수로 바뀐 횟수'), ('box_jumps', '추적 박스 점프 수(이웃 프레임 IoU<0.3)'))):
        for g in GROUPS:
            ax.scatter(rows[g][k], rows[g]['d_1L'], color=CAM_COL[rows[g]['camera']], s=40); ax.annotate(g, (rows[g][k], rows[g]['d_1L']), fontsize=7, xytext=(3, 3), textcoords='offset points')
        ax.axhline(0, color='gray', lw=0.8); ax.set_xlabel(lab, fontsize=8.5); ax.set_ylabel('① 정확도 변화')
    from matplotlib.lines import Line2D
    axs[1].legend([Line2D([], [], marker='o', ls='', color=c) for c in CAM_COL.values()], list(CAM_COL), frameon=False, fontsize=8)
    fig.suptitle('그림 D3. 추적 신원 문제와 ①의 성패 (탐색적 진단)', fontsize=10); fig.tight_layout()
    fig.savefig(F/'fig_d3_switch_vs_gain.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)
    # fig d2: a mask-swap example (worst point-prompt group), image + masks + GT boxes
    cand = [(g, rows[g]['mask_point']['swap_rate']) for g in GROUPS if rows[g]['mask_point'] and rows[g]['mask_point']['swap_rate'] is not None]
    if cand:
        g = max(cand, key=lambda t: t[1])[0]; fr = {f['source_frame_index']: f for f in ann[g]['frames']}; keys = sorted(fr)[1:]
        best = None
        for k in keys:
            p = F/'sam2_gate/holdout'/g/f'kf_{k:05d}.png'
            if not p.exists(): continue
            lab = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE); A = {a['athlete_id']: a for a in fr[k]['athletes']}
            ys, xs = np.nonzero(lab == 1)
            if len(xs) and A['A']['body_box'] and A['B']['body_box']:
                mb = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
                if ev.iou(mb, A['B']['body_box']) > ev.iou(mb, A['A']['body_box']): best = (k, lab, A); break
        if best:
            k, lab, A = best; im = cv2.imdecode(np.fromfile(HD/'packets'/g/'frames'/f'{k:05d}.png', np.uint8), cv2.IMREAD_COLOR)
            ov = im.copy(); ov[lab == 1] = (0.5 * ov[lab == 1] + [0, 0, 127]).astype(np.uint8); ov[lab == 2] = (0.5 * ov[lab == 2] + [127, 0, 0]).astype(np.uint8)
            for aid, c in (('A', (0, 0, 255)), ('B', (255, 0, 0))):
                b = [int(v) for v in A[aid]['body_box']]; cv2.rectangle(ov, b[:2], b[2:], c, 3); cv2.putText(ov, f'정답 {aid}' if False else f'GT {aid}', (b[0], max(15, b[1] - 6)), 0, 0.8, c, 2)
            fig, ax = plt.subplots(figsize=(8, 4.8)); ax.imshow(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB)); ax.axis('off')
            ax.set_title(f'그림 D2. 마스크 뒤바뀜 예: {g} 프레임 {k} (빨강 칠 = SAM 2가 A로 추적한 마스크, 파랑 칠 = B; 사각형 = 사람 정답 몸 박스)', fontsize=9)
            fig.text(0.01, 0.01, f"영상 출처: 부록 C {g} (YouTube, Creative Commons Attribution license)", fontsize=7)
            fig.savefig(F/'fig_d2_mask_swap_example.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)
    print('figures done')


if __name__ == '__main__':
    main()
