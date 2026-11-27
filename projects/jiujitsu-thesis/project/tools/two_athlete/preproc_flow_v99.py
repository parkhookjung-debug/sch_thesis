"""v99 (.venv): flow chart for the 38-group merge (v98 chart + hold-out step) and the 38-group cause forest plot.
Outputs: data/derived/two_athlete/eda_v99/{fig_p1_preprocessing_flow.png, fig_w1_forest.png}"""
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


def main():
    EDA.setup_font(); EDA.OUT = D/'eda_v99'
    main_ = list(P.MAIN)
    i = [t for t, _ in main_].index('정답 표시 (v79–v81)')
    main_.insert(i + 1, ('독립 실전 세트 추가 (v96)', '방법을 정하는 데 쓰지 않은 실전 10그룹(G71–G80, 새 채널), 그룹당 선수 지정 1장 + 균등 5장 = 60장\n'
                                                   '같은 도구·규칙으로 1차 정답 표시 → 합본 38그룹 234장 (관절 2,808, 판정 1,764)'))
    j = [t for t, _ in main_].index('채점 (v88 규약)')
    main_[j] = (main_[j][0], main_[j][1].replace('L3 724개 제외 → 판정 1,364', '판단 불가 1,044개 제외 → 판정 1,764'))
    P.MAIN = main_
    import matplotlib.patches  # noqa
    P.EDA.OUT = EDA.OUT
    P.main()
    w = json.loads((D/'eval_v98_merged/v99_38g/results/why_hard.json').read_text(encoding='utf-8'))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, (k, lab) in zip(axs, (('y|M3 + 가림·실전·크기·겹침·관절 종류', '정답(선수+위치) 오즈비'), ('swap|M3 + 가림·실전·크기·겹침·관절 종류', '상대 혼입 오즈비'))):
        m = w[k]['terms']; names = list(m); ys = np.arange(len(names))[::-1]
        for yv, n in zip(ys, names):
            lo, hi = m[n]['OR_ci_boot']; ax.plot([lo, hi], [yv, yv], color='#4C78A8', lw=2); ax.plot(m[n]['OR'], yv, 'o', color='#E45756' if (hi < 1 or lo > 1) else '#4C78A8')
        ax.axvline(1, color='gray', ls='--', lw=1); ax.set_xscale('log'); t = [0.1, 0.2, 0.5, 1, 2, 5, 10]; ax.set_xticks(t, [str(x) for x in t]); ax.minorticks_off(); ax.set_xlim(0.08, 12)
        ax.set_xlabel(lab + ' (로그 축)'); ax.set_yticks(ys, names, fontsize=9)
    axs[0].set_title('정답 여부', fontsize=10); axs[1].set_title('상대 관절 혼입 여부', fontsize=10)
    fig.suptitle('그림 6. RTMW 관절 결과의 요인(탐색적 로지스틱 회귀 M3, 관절 1,764개, 38그룹, 95% 그룹 bootstrap 구간; 빨강 = 구간이 1을 포함하지 않음)', fontsize=9.5)
    fig.tight_layout(); fig.savefig(EDA.OUT/'fig_w1_forest.png', facecolor='white', bbox_inches='tight'); plt.close(fig)
    print('ok')


if __name__ == '__main__':
    main()
