"""v98 (.venv): data collection & preprocessing flow chart (numbers taken from docs v75/v76/v81/v82/v88/v89; see docs/preprocessing_v98.md).
Output: data/derived/two_athlete/eda_v98/fig_p1_preprocessing_flow.png"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eda_v98 as EDA

MAIN = [
    ('수집 (v75)', 'YouTube 검색 116회 → 고유 영상 4,326 → 새 ID 3,569\n제목·설명 기준 관련 후보 2,751 (다리 얽힘 1,771 · 비교군 980)'),
    ('라이선스 확인', '메타데이터 확인 525 → CC 표시 409\n채널당 상한 다운로드 → CC 파일 85개 (v73 15 + v75 61 + 재시도 9), 55채널'),
    ('구간 선별 (v76)', '1초 간격 사람 검출 + 장면 전환 검출 → 두 주 인물 ≥8초 연속 구간 371개 (45그룹)\n키프레임 시트 56장 확인 → 포함 25그룹 (다리 얽힘 17 · 비교군 8), 예비 3, 제외 17'),
    ('키프레임 추출', '구간 안 (i+0.5)/10 균등 위치 10장, 원본 해상도 PNG (사람이 장면을 고르지 않음)\n25그룹 × 10 = 250장, 구간 합계 993.2초'),
    ('정답 표시 (v79–v81)', '모델 출력 없는 도구: 선수 A/B, 몸 박스, 엉덩이·무릎·발목 × 2, 관절별 가림 L0–L3, 자세, 장면 전환\n완료 159장 + ViCoS 실전 스파링 3세션 15장 = 174장 (28그룹, 관절 2,088)'),
    ('몸 박스 수정 (v88)', '상체만 감싼 박스 등 규약 불일치 → 같은 주석자가 박스만 다시 그림\n171장에서 박스 336개 교체 (점·가림·자세는 그대로)'),
    ('2차 검토 (v89)', '2차 주석자 1명, 35장 · 16그룹 독립 표시\n좌표 0.05·s 이내 95.5%, 소유권 일치 98.5%, 가림 κ 0.69'),
    ('모델 추론 (동결)', 'RTMO-L 검출 박스 → RTMW-x 등 7개 모델 (학습·조정 없음)\n진단: 정답 몸 박스 입력 (RTMW·DWPose), 정답 선수 대응'),
    ('채점 (v88 규약)', '선수 몸 박스 대각선 s의 5% (보조 10%) 이내, 박스 IoU로 선수 대응, 선수 안 순서 무관 매칭\n결과: 정답 / 상대 혼입 / 위치 이탈 / 누락 / 판단 불가 (L3 724개 제외 → 판정 1,364)'),
]


def main():
    EDA.setup_font(); EDA.OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.6, 11)); ax.set_xlim(0, 10); ax.set_ylim(0, len(MAIN) * 1.2 + 0.2); ax.axis('off')
    cols = ['#DCE6F2'] * 4 + ['#FBE5D6'] * 3 + ['#E2F0D9'] * 2
    for i, ((title, body), c) in enumerate(zip(MAIN, cols)):
        y = (len(MAIN) - 1 - i) * 1.2 + 0.25
        ax.add_patch(FancyBboxPatch((0.2, y), 9.6, 0.95, boxstyle='round,pad=0.02,rounding_size=0.12', fc=c, ec='#555555', lw=0.8))
        ax.text(0.45, y + 0.72, title, fontsize=10.5, weight='bold', va='center')
        ax.text(0.45, y + 0.33, body, fontsize=8.3, va='center', linespacing=1.4)
        if i < len(MAIN) - 1: ax.annotate('', xy=(5, y - 0.22), xytext=(5, y + 0.0), arrowprops=dict(arrowstyle='-|>', color='#555555', lw=1))
    ax.text(5, len(MAIN) * 1.2 + 0.05, '그림 P1. 자료 수집·전처리·평가 흐름 (파랑: 자료 확보, 주황: 정답 만들기, 초록: 모델 평가)', ha='center', fontsize=11)
    fig.savefig(EDA.OUT/'fig_p1_preprocessing_flow.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)
    print('ok')


if __name__ == '__main__':
    main()
