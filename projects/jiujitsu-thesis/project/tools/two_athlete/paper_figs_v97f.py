"""v97f (.venv): redraw the paper figures whose image text names the hip joint, with "고관절" instead of "엉덩이" (user decision 2026-10-19).
Same data and code paths as the originals; outputs go to a NEW folder (originals untouched):
  data/derived/two_athlete/paper_v97f/{fig_p1_preprocessing_flow.png, fig_e2_occlusion_distribution.png (+ other EDA outputs), fig9_forest.png}"""
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eda_v98 as EDA
import preproc_flow_v98 as P

D = HERE.parent.parent/'data/derived/two_athlete'
OUT = D/'paper_v97f'
B = D/'eval_v98_merged/v99_38g'


def main():
    sys.stdout.reconfigure(encoding='utf-8'); OUT.mkdir(parents=True, exist_ok=True); EDA.setup_font()
    EDA.JT = {k: ('고관절' if v == '엉덩이' else v) for k, v in EDA.JT.items()}
    # 1) EDA figures (as eval_v99_extra.eda, output redirected)
    EDA.OUT = OUT; EDA.ANN_ROOT = B/'annotations'; EDA.META_PATH = B/'group_meta.json'
    EDA.PK_EXTRA = [D/'holdout_v96/packets']; EDA.TIME_STORES = [EDA.POINTS, EDA.ROOT/'data/annotations/holdout_v96']
    EDA.CONDS = ['leg_entanglement', 'comparison', 'vicos_live_sparring', 'holdout_live']
    EDA.main()
    # 2) flow chart (as preproc_flow_v99, output redirected)
    main_ = [(t, b.replace('엉덩이', '고관절')) for t, b in P.MAIN]
    i = [t for t, _ in main_].index('정답 표시 (v79–v81)')
    main_.insert(i + 1, ('독립 실전 세트 추가 (v96)', '방법을 정하는 데 쓰지 않은 실전 10그룹(G71–G80, 새 채널), 그룹당 선수 지정 1장 + 균등 5장 = 60장\n'
                                                   '같은 도구·규칙으로 1차 정답 표시 → 합본 38그룹 234장 (관절 2,808, 판정 1,764)'))
    j = [t for t, _ in main_].index('채점 (v88 규약)')
    main_[j] = (main_[j][0], main_[j][1].replace('L3 724개 제외 → 판정 1,364', '판단 불가 1,044개 제외 → 판정 1,764'))
    P.MAIN = main_; P.EDA.OUT = OUT; P.main()
    # 3) forest plot (as paper_figs_v95 figure 9)
    w = json.loads((B/'results/why_hard.json').read_text(encoding='utf-8'))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, (kk, lab) in zip(axs, (('y|M3 + 가림·실전·크기·겹침·관절 종류', '정답(선수+위치) 오즈비'), ('swap|M3 + 가림·실전·크기·겹침·관절 종류', '상대 혼입 오즈비'))):
        m = w[kk]['terms']; names = list(m); ys = np.arange(len(names))[::-1]
        for yv, nm in zip(ys, names):
            lo, hi = m[nm]['OR_ci_boot']; ax.plot([lo, hi], [yv, yv], color='#4C78A8', lw=2); ax.plot(m[nm]['OR'], yv, 'o', color='#E45756' if (hi < 1 or lo > 1) else '#4C78A8')
        ax.axvline(1, color='gray', ls='--', lw=1); ax.set_xscale('log'); t = [0.1, 0.2, 0.5, 1, 2, 5, 10]; ax.set_xticks(t, [str(x) for x in t]); ax.minorticks_off(); ax.set_xlim(0.08, 12)
        ax.set_xlabel(lab + ' (로그 축)'); ax.set_yticks(ys, [x.replace('홀드아웃 실전', '독립 실전').replace('엉덩이', '고관절') for x in names], fontsize=9)
    axs[0].set_title('정답 여부', fontsize=10); axs[1].set_title('상대 관절 혼입 여부', fontsize=10)
    fig.suptitle('그림 9. RTMW 관절 결과의 요인(탐색적 로지스틱 회귀 M3, 관절 1,764개, 38그룹, 95% 그룹 bootstrap 구간; 빨강 = 구간이 1을 포함하지 않음)', fontsize=9.5)
    fig.tight_layout(); fig.savefig(OUT/'fig9_forest.png', facecolor='white', bbox_inches='tight', dpi=200); plt.close(fig)
    print('ok', sorted(p.name for p in OUT.glob('*.png')))


if __name__ == '__main__':
    main()
