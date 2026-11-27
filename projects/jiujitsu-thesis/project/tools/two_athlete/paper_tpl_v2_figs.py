"""English-label figures for the template-format paper (.venv). Same data and plotting code as the Korean figures; only text is translated
(matplotlib Text.set_text is patched; in-image titles are dropped because captions are printed under each figure).
Output: data/derived/two_athlete/paper_tpl_v2/{fig_flow.png, fig7_occlusion_outcomes.png, fig8_confidence_curve.png, fig9_failure_example.png,
fig9_forest.png, fig_stages.png}"""
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_figs_v95 as F

OUT = F.D/'paper_tpl_v2'
SUB = [('남긴 관절 중 상대 혼입 비율', 'Opponent-swap rate of kept joints'), ('ViCoS 실전 스파링(대 비교군)', 'ViCoS live sparring (vs comparison)'), ('홀드아웃 실전(대 비교군)', 'Independent live (vs comparison)'), ('독립 실전(대 비교군)', 'Independent live (vs comparison)'),
       ('다리 얽힘(대 비교군)', 'Leg entanglement (vs comparison)'), ('자기 가림 L1(대 L0)', 'Self-occlusion L1 (vs L0)'),
       ('상대 가림 L2(대 L0)', 'Opponent occlusion L2 (vs L0)'), ('실전(대 시연·드릴)', 'Live (vs demonstration)'), ('선수 크기(+1 SD)', 'Athlete size (+1 SD)'),
       ('두 선수 겹침 IoU(+1 SD)', 'Box overlap IoU (+1 SD)'), ('무릎(대 엉덩이)', 'Knee (vs hip)'), ('발목(대 엉덩이)', 'Ankle (vs hip)'),
       ('정답(선수+위치) 오즈비 (로그 축)', 'Odds ratio, correct (log scale)'), ('상대 혼입 오즈비 (로그 축)', 'Odds ratio, opponent swap (log scale)'),
       ('정답 여부', 'Correct'), ('상대 관절 혼입 여부', 'Opponent swap'),
       ('L0 보임', 'L0 visible'), ('L1 자기 가림', 'L1 self-occluded'), ('L2 상대 가림', 'L2 opponent-occluded'), ('판정 관절 비율', 'Share of scorable joints'),
       ('상대 혼입', 'Opponent swap'), ('위치 이탈', 'Position drift'), ('누락', 'Missing'), ('정답', 'Correct'),
       ('남긴 관절의 정확도', 'Accuracy of kept joints'), ('남긴 관절 중 상대 혼입 비율', 'Opponent-swap rate of kept joints'),
       ('관절 점수 상위 몇 %를 남기는가 (출력 비율)', 'Share of joints kept by score (%)'), ('비율', 'Rate'), ('영상 출처: ', 'Video: ')]


def tr(s):
    if not isinstance(s, str) or not re.search('[가-힣]', s): return s
    if s.startswith('그림'): return ''
    m = re.match(r'상위 20%만 남겨도 혼입 (\d+)%', s)
    if m: return f'Top 20% kept: swap {m.group(1)}%'
    for a, b in SUB: s = s.replace(a, b)
    if re.search('[가-힣]', s): print('UNTRANSLATED:', repr(s))
    return s


_orig = mtext.Text.set_text


def flow():
    rows = [('Collection', 'YouTube searches 116 → unique videos 4,326 → new IDs 3,569\nRelevant candidates by title/description 2,751'),
            ('License check', 'Metadata checked 525 → Creative Commons 409\nCC files 85 from 55 channels'),
            ('Segment selection', 'Person detection every 1 s + shot-change detection → 371 segments with two main people ≥8 s\nKeyframe sheets checked → 25 groups (17 leg entanglement, 8 comparison)'),
            ('Keyframe extraction', '10 evenly spaced frames per segment at full resolution (no manual picking)\n25 groups × 10 = 250 frames'),
            ('Annotation', 'Tool without model output: athletes A/B, body box, hips, knees and ankles, occlusion L0–L3, posture\n159 frames + ViCoS 15 + independent live 60 = 234 frames (38 groups)'),
            ('Body-box correction', 'Boxes not following the protocol were redrawn by the same annotator\n336 boxes replaced in 171 frames (points, occlusion and posture unchanged)'),
            ('Second review', 'Second annotator, 35 frames from 16 groups, independent\nCoordinates within 0.05·s 95.5%, ownership 98.5%, occlusion κ 0.69'),
            ('Model inference (frozen)', 'RTMO-L boxes → RTMW-x and six comparison models (no training or tuning)\nDiagnosis: ground-truth body boxes, ground-truth athlete assignment'),
            ('Scoring', 'Within 5% of body-box diagonal s, IoU athlete linking, order-free joint matching\nCorrect / opponent swap / position drift / missing / undecidable')]
    fig, ax = plt.subplots(figsize=(8.6, 10.2)); ax.set_xlim(0, 10); ax.set_ylim(0, len(rows) * 1.2); ax.axis('off')
    cols = ['#DCE6F2'] * 4 + ['#FBE5D6'] * 3 + ['#E2F0D9'] * 2
    for i, ((t, b), c) in enumerate(zip(rows, cols)):
        y = (len(rows) - 1 - i) * 1.2 + 0.1
        ax.add_patch(FancyBboxPatch((0.2, y), 9.6, 0.95, boxstyle='round,pad=0.02,rounding_size=0.12', fc=c, ec='#555555', lw=0.8))
        ax.text(0.45, y + 0.72, t, fontsize=11, weight='bold', va='center'); ax.text(0.45, y + 0.33, b, fontsize=8.6, va='center', linespacing=1.4)
        if i < len(rows) - 1: ax.annotate('', xy=(5, y - 0.22), xytext=(5, y), arrowprops=dict(arrowstyle='-|>', color='#555555', lw=1))
    fig.savefig(OUT/'fig_flow.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)


def stages():
    fig, ax = plt.subplots(figsize=(13, 4.4)); ax.set_xlim(0, 13); ax.set_ylim(0, 4.4); ax.axis('off')
    boxes = [(0.3, '1  Person detection', 'Two athletes merged into one person\nor one athlete missed', 'Ground-truth body boxes:\nmissing 51 → 0, accuracy 0.622 → 0.695', '#4C78A8'),
             (4.6, '2  Athlete linking', 'A predicted person linked\nto the wrong athlete', 'Ground-truth one-to-one re-selection:\nopponent swaps 369 → 100', '#E45756'),
             (8.9, '3  Legs mixed in one person', "The opponent's leg is mixed into\nthe right person's prediction", 'Swaps left after re-selection: 100', '#F58518')]
    for x, t, d, n, c in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.35), 3.8, 3.7, boxstyle='round,pad=0.05,rounding_size=0.15', fc='white', ec=c, lw=3))
        ax.add_patch(FancyBboxPatch((x, 3.2), 3.8, 0.85, boxstyle='round,pad=0.05,rounding_size=0.15', fc=c, ec=c, lw=3))
        ax.text(x + 1.9, 3.62, t, ha='center', va='center', color='white', fontsize=14, fontweight='bold')
        ax.text(x + 1.9, 2.4, d, ha='center', va='center', fontsize=12); ax.text(x + 1.9, 1.05, n, ha='center', va='center', fontsize=11, color='#333')
    for x in (4.15, 8.45): ax.annotate('', xy=(x + 0.4, 2.2), xytext=(x, 2.2), arrowprops=dict(arrowstyle='-|>', lw=2.5, color='#555'))
    fig.savefig(OUT/'fig_stages.png', dpi=160, bbox_inches='tight', facecolor='white'); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mtext.Text.set_text = lambda self, s: _orig(self, tr(s))
    F.OCC_KO = {'L0': 'L0 visible', 'L1': 'L1 self-occluded', 'L2': 'L2 opponent-occluded'}
    F.OUT = OUT; F.main()
    plt.rcParams['font.family'] = 'Malgun Gothic'; flow(); stages(); print('figures ok')


if __name__ == '__main__':
    main()
