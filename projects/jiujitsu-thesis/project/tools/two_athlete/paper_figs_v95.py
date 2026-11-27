"""v95 (.venv): the three figures the drafts left as [작성 예정], on the 38-group merge (v99_38g; numbers identical to v93/v94):
  fig7  RTMW outcome types by occlusion level (stacked %, table 3)
  fig8  keep-top-x%-by-joint-score curve: accuracy and opponent-swap rate of the kept joints (RQ4)
  fig9  representative failure: the frame (YouTube CC group) with the most RTMW opponent swaps - human GT joints of both athletes
        and the RTMW joints linked to each athlete; opponent-swapped joints circled. Source credit printed on the figure.
Output: data/derived/two_athlete/paper_v95/fig7_*.png, fig8_*.png, fig9_*.png"""
import collections
import csv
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
import eda_v98 as EDA

ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
B = D/'eval_v98_merged/v99_38g'
OUT = D/'paper_v95'
OCC = ('L0', 'L1', 'L2'); OCC_KO = {'L0': 'L0 보임', 'L1': 'L1 자기 가림', 'L2': 'L2 상대 가림'}
OUTC = [('correct', '정답', '#4C78A8'), ('opponent_swap', '상대 혼입', '#E45756'), ('position_drift', '위치 이탈', '#F2A541'), ('missing', '누락', '#BAB0AC')]


def main():
    sys.stdout.reconfigure(encoding='utf-8'); EDA.setup_font(); OUT.mkdir(parents=True, exist_ok=True)
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = e8.load_slot(B/'annotations', 1)
    preds = {g: json.loads((B/'inference/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')) for g in ann}
    rows = [r for r in e9.evaluate(ann, preds, meta, 0.05) if r['outcome'] != 'undecidable']

    # ---- fig 7 ----
    fig, ax = plt.subplots(figsize=(7.2, 3.2)); left = np.zeros(3)
    n = [sum(r['occlusion'] == o for r in rows) for o in OCC]
    for key, lab, col in OUTC:
        v = np.array([sum(r['occlusion'] == o and r['outcome'] == key for r in rows) for o in OCC]) / np.array(n)
        ax.barh(range(3), v, left=left, color=col, label=lab)
        for i, (l, w) in enumerate(zip(left, v)):
            if w > 0.05: ax.text(l + w / 2, i, f'{w*100:.0f}%', ha='center', va='center', color='white' if key != 'missing' else 'black', fontsize=9)
        left += v
    ax.set_yticks(range(3), [f'{OCC_KO[o]}\n(n={k:,})' for o, k in zip(OCC, n)], fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel('판정 관절 비율')
    ax.legend(ncol=4, frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.25))
    ax.set_title('그림 6. 주 모델(RTMW)의 가림 수준별 결과 유형 (38그룹, 판정 관절 1,764개)', fontsize=10)
    fig.tight_layout(); fig.savefig(OUT/'fig7_occlusion_outcomes.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)

    # ---- fig 8: keep the top x% of joints by score ----
    sc = [r for r in rows if r.get('score') is not None]
    sc.sort(key=lambda r: -r['score']); xs, acc, opp = [], [], []
    for p in range(10, 101, 5):
        k = max(1, round(len(sc) * p / 100)); kept = sc[:k]
        xs.append(p); acc.append(np.mean([r['outcome'] == 'correct' for r in kept])); opp.append(np.mean([r['outcome'] == 'opponent_swap' for r in kept]))
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.plot(xs, acc, '-o', ms=3, color='#4C78A8', label='남긴 관절의 정확도'); ax.plot(xs, opp, '-o', ms=3, color='#E45756', label='남긴 관절 중 상대 혼입 비율')
    ax.set_xlabel('관절 점수 상위 몇 %를 남기는가 (출력 비율)'); ax.set_ylabel('비율'); ax.set_ylim(0, 1); ax.invert_xaxis(); ax.grid(alpha=.3)
    i20 = xs.index(20); ax.annotate(f'상위 20%만 남겨도 혼입 {opp[i20]*100:.0f}%', (20, opp[i20]), xytext=(45, 0.38), fontsize=8.5, arrowprops=dict(arrowstyle='->', color='gray'))
    ax.legend(frameon=False, fontsize=8.5, loc='center left')
    ax.set_title(f'그림 8. 관절 점수로 걸러낼 때의 정확도와 상대 혼입 (RTMW, 점수가 있는 관절 {len(sc):,}개)', fontsize=10)
    fig.tight_layout(); fig.savefig(OUT/'fig8_confidence_curve.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)
    curve = dict(zip(xs, zip(acc, opp)))

    # ---- fig 9: representative failure (YouTube CC groups only) ----
    cnt = collections.Counter((r['group'], r['source_frame_index']) for r in rows if r['outcome'] == 'opponent_swap' and r['group'].startswith('G'))
    (g, k), nsw = cnt.most_common(1)[0]
    f = next(x for x in ann[g]['frames'] if x['source_frame_index'] == k)
    P = e9.add_hips(preds[g])['frames']; P = next(x['people'] for x in P if x['source_frame_index'] == k)
    with e9.with_hips():
        link = ev.match_athletes({a['athlete_id']: a['body_box'] for a in f['athletes']}, P)
    pk = (D/'eval_keyframes_v79/packets'/g) if (D/'eval_keyframes_v79/packets'/g).exists() else (D/'holdout_v96/packets'/g)
    im = cv2.cvtColor(cv2.imdecode(np.fromfile(pk/'frames'/f'{k:05d}.png', np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(8, 8 * im.shape[0] / im.shape[1] + 0.6)); ax.imshow(im); ax.axis('off')
    col = {'A': '#FF3B3B', 'B': '#2F7BFF'}
    swapped = {(r['athlete'], r['joint']) for r in rows if r['group'] == g and r['source_frame_index'] == k and r['outcome'] == 'opponent_swap'}
    for a in f['athletes']:
        aid = a['athlete_id']
        for side in ('left', 'right'):
            pts = [a['keypoints'][f'{side}_{j}']['xy'] for j in ('hip', 'knee', 'ankle')]
            for p in pts:
                if p: ax.plot(*p, 'o', ms=9, mfc='none', mec=col[aid], mew=2)
        kk = link.get(aid)
        if kk is None: continue
        lw = P[kk]['lower']
        for side in ('left', 'right'):
            q = [lw[f'{side}_{j}'] for j in ('hip', 'knee', 'ankle')]
            ax.plot([x['xy'][0] for x in q], [x['xy'][1] for x in q], '-', color=col[aid], lw=2, alpha=.8)
            for j, x in zip(('hip', 'knee', 'ankle'), q): ax.plot(*x['xy'], 'x', ms=8, mew=2.5, color=col[aid])
    for aid, j in swapped:
        a = next(x for x in f['athletes'] if x['athlete_id'] == aid); p = a['keypoints'][j]['xy']
        if p: ax.add_patch(plt.Circle(p, 28, fill=False, color='yellow', lw=2.5))
    seg = {}
    with (D/'segment_selection_v76/segments_v76.csv').open(encoding='utf-8-sig') as fh:
        for r in csv.DictReader(fh): seg[r['source_group']] = r
    src = seg.get(g, {})
    ax.set_title(f'그림 7. 대표 실패 사례 ({g}, 프레임 {k}, 상대 혼입 관절 {nsw}개)\n○ 사람 정답(빨강 A, 파랑 B)  × 와 선: RTMW가 각 선수에 연결한 관절  노란 원: 상대 혼입', fontsize=9.5)
    fig.text(0.01, 0.005, f"영상 출처: {src.get('channel', '')}, {src.get('url', '')} ({src.get('license', 'Creative Commons')})", fontsize=7)
    fig.tight_layout(); fig.savefig(OUT/'fig9_failure_example.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)
    info = dict(fig9=dict(group=g, frame=k, swaps=nsw, channel=src.get('channel'), url=src.get('url'), license=src.get('license')),
                fig8={str(p): dict(accuracy=float(a), opponent=float(o)) for p, (a, o) in curve.items()}, fig7_n=n)
    # forest plot (38 groups, M3) renumbered as figure 9
    w = json.loads((B/'results/why_hard.json').read_text(encoding='utf-8'))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, (kk, lab) in zip(axs, (('y|M3 + 가림·실전·크기·겹침·관절 종류', '정답(선수+위치) 오즈비'), ('swap|M3 + 가림·실전·크기·겹침·관절 종류', '상대 혼입 오즈비'))):
        m = w[kk]['terms']; names = list(m); ys = np.arange(len(names))[::-1]
        for yv, nm in zip(ys, names):
            lo, hi = m[nm]['OR_ci_boot']; ax.plot([lo, hi], [yv, yv], color='#4C78A8', lw=2); ax.plot(m[nm]['OR'], yv, 'o', color='#E45756' if (hi < 1 or lo > 1) else '#4C78A8')
        ax.axvline(1, color='gray', ls='--', lw=1); ax.set_xscale('log'); t = [0.1, 0.2, 0.5, 1, 2, 5, 10]; ax.set_xticks(t, [str(x) for x in t]); ax.minorticks_off(); ax.set_xlim(0.08, 12)
        ax.set_xlabel(lab + ' (로그 축)'); ax.set_yticks(ys, [x.replace('홀드아웃 실전', '독립 실전') for x in names], fontsize=9)
    axs[0].set_title('정답 여부', fontsize=10); axs[1].set_title('상대 관절 혼입 여부', fontsize=10)
    fig.suptitle('그림 9. RTMW 관절 결과의 요인(탐색적 로지스틱 회귀 M3, 관절 1,764개, 38그룹, 95% 그룹 bootstrap 구간; 빨강 = 구간이 1을 포함하지 않음)', fontsize=9.5)
    fig.tight_layout(); fig.savefig(OUT/'fig9_forest.png', facecolor='white', bbox_inches='tight', dpi=200); plt.close(fig)
    (OUT/'figs.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8'); print(json.dumps(info['fig9'], ensure_ascii=False), {p: curve[p] for p in (100, 50, 25, 20)})


if __name__ == '__main__':
    main()
