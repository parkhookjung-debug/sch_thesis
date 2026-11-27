"""Academic-fair poster v3 (v2 + uncropped failure example) (A1 portrait, 594 x 841 mm) from paper draft v96 main results only (38 groups, 234 frames).
Follow-up (v97-v106) results are NOT on the poster except one line in "향후 연구". Images are embedded (base64) so the HTML is self-contained.
Output: docs/poster_v3.html -> docs/poster_v3.pdf (Edge headless, run separately)"""
import base64
from pathlib import Path

ROOT = Path('D:/Assign/JIUJITSU')
D = ROOT/'data/derived/two_athlete'
IMG = {k: D/v for k, v in dict(flow='eda_v99/fig_p1_preprocessing_flow.png', occ='paper_v95/fig7_occlusion_outcomes.png',
                                 fail='paper_v95/fig9_failure_example.png', conf='paper_v95/fig8_confidence_curve.png',
                                 forest='paper_v95/fig9_forest.png').items()}


def b64(p, trim=False):
    data = p.read_bytes()
    if trim:   # drop blank margin rows/cols of the figure (white background)
        import cv2, numpy as np
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR); nz = np.argwhere((im < 245).any(axis=2))
        (y0, x0), (y1, x1) = nz.min(0), nz.max(0); im = im[max(0, y0 - 10):y1 + 10, max(0, x0 - 10):x1 + 10]
        data = cv2.imencode('.png', im)[1].tobytes()
    return 'data:image/png;base64,' + base64.b64encode(data).decode()


CSS = """
@page { size: 594mm 841mm; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body { width: 594mm; height: 841mm; font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif; color: #1d2733; background: #fff;
       font-size: 18.5pt; line-height: 1.36; }
.head { background: #1f3b57; color: #fff; padding: 13mm 20mm 10mm; }
.head h1 { margin: 0 0 5mm; font-size: 44pt; line-height: 1.18; letter-spacing: -0.5pt; }
.head .sub { font-size: 21pt; opacity: .93; }
.head .tag { display: inline-block; margin-top: 5mm; background: #e9a23b; color: #1f3b57; padding: 1.5mm 5mm; border-radius: 3mm; font-weight: 700; font-size: 18pt; }
.wrap { padding: 7mm 14mm 0; display: grid; grid-template-columns: 1fr 1fr; column-gap: 10mm; }
.full { grid-column: 1 / span 2; }
.box { margin-bottom: 6mm; }
h2 { font-size: 26pt; color: #1f3b57; margin: 0 0 3mm; padding-bottom: 1.5mm; border-bottom: 1.2mm solid #e9a23b; }
p { margin: 0 0 3mm; }
ul { margin: 0 0 3mm; padding-left: 8mm; } li { margin-bottom: 1.5mm; }
img { width: 100%; display: block; border-radius: 2mm; }
.cap { font-size: 14pt; color: #556; margin: 1.5mm 0 0; }
.kpis { display: grid; grid-template-columns: repeat(2, 1fr); gap: 5mm; margin: 2mm 0 6mm; }
.kpi { background: #f2f5f8; border-left: 2mm solid #1f3b57; padding: 4mm 4mm 3mm; border-radius: 2mm; }
.kpi .v { font-size: 38pt; font-weight: 800; color: #c0392b; line-height: 1.05; }
.kpi .l { font-size: 15pt; color: #334; margin-top: 1.5mm; }
table { border-collapse: collapse; width: 100%; font-size: 16pt; }
th, td { border-bottom: .4mm solid #cfd6de; padding: 1.6mm 2.2mm; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { background: #1f3b57; color: #fff; font-weight: 700; }
tr.main td { font-weight: 800; background: #fff4df; }
.note { background: #f7f7f7; border-radius: 2mm; padding: 3mm 4mm; font-size: 16pt; }
.concl { background: #1f3b57; color: #fff; border-radius: 3mm; padding: 6mm 8mm; }
.concl h2 { color: #fff; border-bottom-color: #e9a23b; }
.foot { padding: 0 14mm; font-size: 12.5pt; color: #556; line-height: 1.3; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 6mm; align-items: start; }
b.red { color: #c0392b; }
"""


def html():
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>주짓수 포즈 추정 포스터</title><style>{CSS}</style></head><body>
<div class="head">
 <h1>단일 카메라 주짓수 다리 얽힘 영상에서 기성 2D 포즈 추정의<br>무릎·발목 위치 오류와 선수 소유권 오류: 가림 수준별 평가</h1>
 <div class="sub">박상현 · 순천향대학교 AI빅데이터학과 · 지도교수 김재윤 교수</div>
 <div class="tag">핵심: "위치는 맞는데 상대 선수의 관절" — 표준 지표가 놓치는 오류를 따로 쟀다</div>
</div>
<div class="wrap">
<div>
 <div class="box">
  <h2>1. 배경과 연구 질문</h2>
  <p>주짓수 하체 관절기(힐훅 등)는 무릎·발목 부상과 관련되어, 영상으로 하체 동작을 재려는 수요가 있다. 이런 기술은 두 선수의 다리가 교차·밀착하는 <b>다리 얽힘 자세</b>에서 일어난다.</p>
  <p>각도·속도를 계산하려면 먼저 <b>"누구의 어느 관절이 어디에 있는가"</b>가 맞아야 한다. 일반 벤치마크는 위치만 재고, 관절이 상대에게 붙는 오류는 잘 드러나지 않는다.</p>
  <ul>
   <li><b>RQ1</b> 기성 모델(학습·조정 없음)의 하체 관절은 얼마나 맞는가? 가림이 심할수록 얼마나 떨어지는가?</li>
   <li><b>RQ2</b> 상대에게 가려질 때 "상대 관절 혼입"이 늘어나는가?</li>
   <li><b>RQ3–5</b> 다리 얽힘이 더 어려운가 / 점수로 거를 수 있는가 / 무릎각은 얼마나 틀리는가?</li>
  </ul>
 </div>
 <div class="box">
  <img src="{b64(IMG['flow'], True)}" style="width:54%;margin:0 auto">
  <div class="cap" style="text-align:center">그림 1. 자료 수집·전처리·평가 흐름</div>
 </div>
</div>
<div>
 <div class="box">
  <h2>2. 자료와 방법</h2>
  <ul>
   <li><b>자료</b>: Creative Commons 공개 영상 38그룹(원본 25, 실전 스파링 3세션, 방법 결정에 쓰지 않은 독립 실전 10), 키프레임 <b>234장</b>, 하체 관절 2,808개(판정 가능 <b>1,764개</b>)</li>
   <li><b>정답</b>: 관절 좌표 + <b>어느 선수의 관절인가</b> + 관절별 가림 수준(L0 보임 / L1 자기 가림 / L2 상대 가림)</li>
   <li><b>모델</b>: 주 모델 RTMO→RTMW, 비교 6종 — 모두 동결(학습·조정 없음)</li>
   <li><b>채점</b>: 올바른 선수의 관절이 몸 박스 대각선 5% 이내면 정답. 틀리면 <b>상대 혼입</b> / 위치 이탈 / 누락. 규약은 결과를 보기 전에 고정</li>
  </ul>
 </div>
 <div class="box">
  <h2>3. 핵심 결과</h2>
  <div class="kpis">
   <div class="kpi"><div class="v">0.62</div><div class="l">주 모델 정확도<br>(95% 구간 0.55–0.69)</div></div>
   <div class="kpi"><div class="v">21%</div><div class="l">상대 선수 관절 혼입<br>(위치 이탈 14%보다 많음)</div></div>
   <div class="kpi"><div class="v">369→134</div><div class="l">정답 선수 연결 시 혼입<br>→ 약 2/3가 "연결" 단계</div></div>
   <div class="kpi"><div class="v">16–34%</div><div class="l">표준 지표 OKS≥0.5 통과<br>선수 중 상대 관절 포함</div></div>
  </div>
  <table>
   <tr><th>모델</th><th>정확도</th><th>위치만</th><th>상대 혼입</th><th>AP 순위</th></tr>
   <tr class="main"><td>RTMO→RTMW (주)</td><td>0.622</td><td>0.750</td><td>369</td><td>1</td></tr>
   <tr><td>RTMO→ViTPose-B</td><td>0.562</td><td>0.687</td><td>405</td><td>5</td></tr>
   <tr><td>RTMO→PMPose-S</td><td>0.560</td><td>0.687</td><td>423</td><td>4</td></tr>
   <tr><td>BBoxMaskPose v2</td><td>0.519</td><td>0.694</td><td>407</td><td>2</td></tr>
   <tr><td>RTMO-L</td><td>0.517</td><td>0.658</td><td>355</td><td>3</td></tr>
   <tr><td>RTMO→DWPose-L</td><td>0.419</td><td>0.518</td><td>337</td><td>7</td></tr>
   <tr><td>YOLO11x-pose</td><td>0.349</td><td>0.477</td><td>300</td><td>6</td></tr>
  </table>
  <div class="cap">표 1. 판정 관절 1,764개(38그룹). "위치만" 정확도가 0.10–0.18 더 높다 → 위치는 맞지만 다른 선수에게 붙은 관절이 많다. 표준 지표(AP) 순위는 본 지표 순위와 달랐다.</div>
 </div>
</div>

<div class="full box two">
 <div>
  <img src="{b64(IMG['occ'])}">
  <div class="cap">그림 2. 가림 수준별 결과 유형(주 모델): 보임 0.66 → 자기 가림 0.55 → 상대 가림 0.43. 상대 가림에서 혼입 30%</div>
 </div>
 <div>
  <img src="{b64(IMG['fail'])}" style="width:88%;margin:0 auto">
  <div class="cap">그림 3. 대표 실패: 한 선수의 다리 관절이 상대 다리 위에 놓임(G36; 영상: LockerRoom India, YouTube CC BY, youtube.com/watch?v=Gyg2TGQNY0g)</div>
 </div>
</div>

<div>
<div class="box">
 <h2>4. 무릎각과 신뢰도 점수</h2>
 <ul>
  <li>2D 무릎각의 <b>26.3%</b>가 상대 관절을 사용. 이때 오차 중앙값 <b class="red">41.9°</b>(자기 관절만 6.9°)</li>
  <li>관절 점수 ≥0.8에서도 20%가 상대 관절 → <b>신뢰도 점수로 걸러지지 않는다</b></li>
  <li>공개 자료 Harmony4D(의사 정답)에서도 그래플링이 MMA보다 낮아 같은 방향</li>
 </ul>
 <div class="note">주석 신뢰도: 2차 주석자 35장 독립 주석 — 좌표 일치 95.5%, 선수 소유권 일치 98.5%, 가림 수준 κ 0.69</div>
</div>
<div class="box" style="margin-top:6mm">
 <h2>한계</h2>
 <ul style="font-size:16pt">
  <li>정답은 1차 주석자 1명(2차 주석 35장으로 일치도 확인), 표본은 시연 위주 38그룹</li>
  <li>2D 투영각만 평가 — 3D 굴곡각·부하·부상 위험은 추정하지 않음. 힐훅 장면은 표본에 없음</li>
 </ul>
</div>
<div class="box" style="margin-top:6mm">
 <h2>향후 연구</h2>
 <ul style="font-size:16pt">
  <li>영상 추적·마스크로 선수 정체성을 유지해 혼입 줄이기(개발 자료에서 탐색 중, 독립 시험 전)</li>
  <li>"A인가 B인가"만 고르는 소유권 판정 도구로 실전 자료를 빠르게 늘리기</li>
 </ul>
</div>
</div>
<div>
<div class="box">
 <h2>5. 왜 어려운가 (탐색적 회귀)</h2>
 <img src="{b64(IMG['forest'])}" style="width:86%;margin:0 auto">
 <div class="cap">그림 4. 관절 결과의 요인(오즈비, 38그룹; 빨강 = 구간이 1을 포함하지 않음)</div>
 <ul style="font-size:17pt">
  <li>"다리 얽힘 장면(그룹)이 더 어렵다"는 <b>지지되지 않음</b></li>
  <li><b>상대 가림</b>(정답 오즈 0.32배), <b>두 선수 박스 겹침</b>(1 SD당 0.55배)이 관련. 다리가 실제로 얽힌 프레임에서 상대 혼입 오즈 <b>2.75배</b></li>
 </ul>
</div>

</div>

<div class="full box concl">
 <h2>6. 결론</h2>
 <ul>
  <li>기성 2D 포즈 모델의 하체 관절은 <b>약 62%만</b> 올바른 선수의 올바른 위치에 놓였다. 가장 큰 오류는 <b>상대 선수 관절 혼입</b>이며, 상대에게 가려질수록 늘었다.</li>
  <li>혼입의 약 2/3는 관절 검출이 아니라 <b>예측된 사람과 선수를 연결하는 단계</b>에서 생겼고, 신뢰도 점수나 표준 지표(OKS/AP)로는 드러나지 않았다 → 두 선수 장면의 하체 분석에는 <b>선수 소유권 검증</b>이 필요하다.</li>
  <li><b>기여</b>: ① 위치+소유권 채점과 가림 수준별 평가 ② 오류를 검출·연결 단계로 분해 ③ 표준 지표의 맹점 제시</li>
 </ul>
</div>
</div>
<div class="foot">주요 참고: Ronchi & Perona, ICCV 2017 · Hudovernik & Skočaj, MMSports'22 · Jiang et al., RTMW 2024 · Lu et al., RTMO, CVPR 2024 · Khirodkar et al., Harmony4D, NeurIPS 2024 · Purkrabek et al., BBoxMaskPose v2, 2026.
모든 영상은 Creative Commons 라이선스 공개 영상(출처 목록은 논문 부록 C). 미성년자가 보이는 영상은 제외. 본 결과는 탐색적 2D 평가이다.</div>
</body></html>"""


if __name__ == '__main__':
    out = ROOT/'docs/poster_v3.html'; out.write_text(html(), encoding='utf-8'); print(out)
