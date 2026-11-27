"""v111d figure: start RGB + both start masks + L0 lower-body points. 4 failures (fixed) + 4 successes (good start, top P1 group accuracy).
Output data/derived/two_athlete/followup9_v111d/fig_start_masks.png (diagnosis only; labels are used for the overlay, not for any method)"""
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent))
import diag as Dg
import eval_v101_method as M
import eda_v98 as EDA

FAIL = [('G01', 'T3'), ('G04', 'T2'), ('G20', 'T1'), ('G27', 'T1')]


def main():
    sys.stdout.reconfigure(encoding='utf-8'); EDA.setup_font()
    d = json.loads((Dg.OUT/'diag.json').read_text(encoding='utf-8'))
    good = sorted([x for x in d['group_quality'] if x['quality'] == '양호' and x['setting'].startswith('P1') and x['n'] >= 15],
                  key=lambda x: -x['acc'])
    succ = []
    for x in good:
        if x['group'] not in [g for g, _ in succ + FAIL]: succ.append((x['group'], x['setting'].split('_')[1]))
        if len(succ) == 4: break
    ds_of = {x['group']: x['ds'] for x in d['group_quality']}; anns = {ds: M.load(ds)[0] for ds in ('dev', 'holdout')}
    cls = {(x['group'], x['T'], x['athlete']): x for x in d['starts']}
    fig, axs = plt.subplots(2, 4, figsize=(18, 8.6))
    for ax, (g, T), tag in zip(axs.ravel(), FAIL + succ, ['실패'] * 4 + ['성공'] * 4):
        ds = ds_of[g]; p = json.loads((Dg.F9/'prompts'/ds/f'{g}.json').read_text(encoding='utf-8')); s = p['k0'] if T == 'T3' else p['kstar']
        img = cv2.cvtColor(cv2.imdecode(np.fromfile(Dg.PACK[ds]/g/'frames'/f'{s:05d}.png', np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        lab = Dg.load_mask(ds, T, g, s, img.shape[:2]); ov = img.astype(float)
        for bit, col in ((1, (60, 120, 255)), (2, (255, 140, 0))):
            if lab is not None:
                m = (lab & bit) > 0; ov[m] = ov[m] * 0.5 + np.array(col) * 0.5
        ax.imshow(ov.astype(np.uint8))
        f = next(x for x in anns[ds][g]['frames'] if x['source_frame_index'] == s)
        for a, col in (('A', '#1f4fd1'), ('B', '#d96d00')):
            q = Dg.pts(f, a)
            if q: ax.scatter([u[0] for u in q], [u[1] for u in q], s=36, c=col, edgecolors='white', linewidths=1.2, marker='o' if a == 'A' else 's')
        ca, cb = cls[(g, T, 'A')]['cls'], cls[(g, T, 'B')]['cls']
        acc = next((x['acc'] for x in d['group_quality'] if x['group'] == g and x['setting'] == f'P1_{T}'), None)
        ax.set_title(f'[{tag}] {g} {T} 시작 {s}\nA: {ca} / B: {cb} / 그룹 정확도(P1) {acc:.2f}', fontsize=9.5); ax.axis('off')
    fig.suptitle('v111 시작 마스크 진단: 파랑 = A 마스크·○ A의 보이는 하지 점, 주황 = B 마스크·□ B의 보이는 하지 점 (정답은 진단에만 사용)', fontsize=11)
    fig.tight_layout(); fig.savefig(Dg.OUT/'fig_start_masks.png', dpi=130, facecolor='white'); print('ok', succ)


if __name__ == '__main__':
    main()
