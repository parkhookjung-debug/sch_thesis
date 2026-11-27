"""v98d figure 10 (oracle wording per eval_v112_oracle: one-to-one re-selection 369 -> 100; was v97 (7장): three-stage failure diagram. Numbers from table 5 of the draft (38 groups, unchanged)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams['font.family'] = 'Malgun Gothic'
OUT = 'D:/Assign/JIUJITSU/data/derived/two_athlete/paper_v98d/fig10_failure_stages.png'
fig, ax = plt.subplots(figsize=(13, 4.4)); ax.set_xlim(0, 13); ax.set_ylim(0, 4.4); ax.axis('off')
boxes = [
    (0.3, '① 사람 검출', '두 선수가 한 사람으로 묶이거나\n한 선수를 못 찾음', '정답 몸 박스를 주면\n누락 51 → 0, 정확도 0.622 → 0.695', '#4C78A8'),
    (4.6, '② 선수 연결', '예측된 사람을 엉뚱한 선수에\n연결', '정답 기반 일대일 재선택 시\n상대 혼입 369 → 100', '#E45756'),
    (8.9, '③ 한 사람 안 다리 섞임', '올바른 사람의 예측 안에\n상대 선수 다리가 섞임', '재선택 뒤에도 남는 혼입 100', '#F58518'),
]
for x, t, d, n, c in boxes:
    ax.add_patch(FancyBboxPatch((x, 0.35), 3.8, 3.7, boxstyle='round,pad=0.05,rounding_size=0.15', fc='white', ec=c, lw=3))
    ax.add_patch(FancyBboxPatch((x, 3.2), 3.8, 0.85, boxstyle='round,pad=0.05,rounding_size=0.15', fc=c, ec=c, lw=3))
    ax.text(x + 1.9, 3.62, t, ha='center', va='center', color='white', fontsize=15, fontweight='bold')
    ax.text(x + 1.9, 2.4, d, ha='center', va='center', fontsize=12.5)
    ax.text(x + 1.9, 1.05, n, ha='center', va='center', fontsize=11.5, color='#333')
for x in (4.15, 8.45):
    ax.annotate('', xy=(x + 0.4, 2.2), xytext=(x, 2.2), arrowprops=dict(arrowstyle='-|>', lw=2.5, color='#555'))
fig.savefig(OUT, dpi=160, bbox_inches='tight'); print(OUT)
