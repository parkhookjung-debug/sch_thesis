"""v108 (.venv): one figure from scores.json -> data/derived/two_athlete/models_v108/fig_swap.png"""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eda_v98 as EDA
OUT = HERE.parent.parent.parent/'data/derived/two_athlete/models_v108'
MS = ['rtmo_rtmw', 'pmpose_s', 'pmpose_l', 'pmpose_h', 'vitpose_b', 'vitpose_plus_h']
NM = ['RTMW', 'PMPose-S', 'PMPose-L', 'PMPose-H', 'ViTPose-B', 'ViTPose++-H']
s = json.loads((OUT/'scores.json').read_text(encoding='utf-8'))['summary']
gt = lambda m: 'rtmw_gtbox' if m == 'rtmo_rtmw' else m + '_gtbox'
EDA.setup_font(); fig, axs = plt.subplots(1, 3, figsize=(12, 3.8)); x = np.arange(len(MS)); w = 0.38
for ax, key, title in zip(axs, ('accuracy', 'swap', 'drift'), ('정확도(소유권+위치)', '상대 혼입 비율', '위치 이탈 비율')):
    ax.bar(x - w/2, [s[m][key] for m in MS], w, color='#4C78A8', label='검출 박스')
    ax.bar(x + w/2, [s[gt(m)][key] for m in MS], w, color='#F58518', label='정답 박스(진단)')
    if key == 'accuracy':
        for i, m in enumerate(MS):
            lo, hi = s[m]['ci']; ax.plot([i - w/2] * 2, [lo, hi], color='k', lw=1)
    ax.set_xticks(x, NM, rotation=35, ha='right', fontsize=8.5); ax.set_title(title, fontsize=10)
axs[0].legend(fontsize=8); axs[0].set_ylim(0, 0.85)
fig.suptitle('그림 M1. 추가 모델 비교(38그룹, 판정 관절 1,764개; 막대 선 = 검출 박스 정확도의 95% 그룹 bootstrap 구간)', fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT/'fig_swap.png', dpi=200, facecolor='white', bbox_inches='tight'); print('ok')
