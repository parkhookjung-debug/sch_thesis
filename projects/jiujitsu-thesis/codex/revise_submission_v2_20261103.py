"""Create a separate, reviewable revision of submission v1. No D-drive writes."""
from pathlib import Path
import difflib
import hashlib
import json
import re
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.stdout.reconfigure(encoding='utf-8')
WORK=Path(__file__).resolve().parent
SOURCE=Path(r'D:\Assign\JIUJITSU\docs\paper_submission_v1.md')
OUT=WORK/'output/paper_submission_v2'
ASSETS=OUT/'paper_submission_v2_assets'
OUT.mkdir(parents=True,exist_ok=True); ASSETS.mkdir(exist_ok=True)
original=SOURCE.read_text(encoding='utf-8')
text=original
changes=[]

def replace(old,new,label,count=1):
    global text
    assert text.count(old)==count,(label,text.count(old),old[:90])
    text=text.replace(old,new)
    changes.append(label)

# Evaluation definitions and direct RQ2 contrast.
replace('**RQ1.** 가림 수준이 높아질수록 위치 오류와 소유권 오류는 각각 얼마나 늘어나는가?',
        '**RQ1.** 보임·자기 가림·상대 가림에 따라 위치 오류와 소유권 오류는 어떻게 달라지는가?', 'RQ1 가림 유형과 심도 구분')
replace('**상대 혼입**은 예측 관절이 상대 선수의 관절 위치에 놓인 오류(Ronchi·Perona의 Swap에 해당), **위치 이탈**은 소유권은 맞지만 위치가 틀린 오류,',
        '**상대 혼입**은 상대 선수의 관절 위치에 놓인 예측 또는 반대 선수 슬롯에서 자기 관절이 검출된 경우를 포함하는 본 연구의 지표(Ronchi·Perona의 Swap을 확장한 정의), **위치 이탈**은 대응 예측이 위치 문턱 밖에 있고 상대 혼입 규칙에 해당하지 않는 오류,', '용어를 실제 오류 분류 규칙과 정렬')
replace('예측 인스턴스와 정답 선수는 박스 IoU가 가장 큰 쌍끼리 일대일로 잇는다(IoU < 0.1이면 연결하지 않음). 관절은 선수 안에서 좌우 순서 없이 거리가 가장 짧은 쌍끼리 짝짓는다.',
        '예측 인스턴스와 정답 선수는 박스 IoU 합을 최대화하는 일대일 대응으로 잇는다(IoU < 0.1인 쌍은 허용하지 않음). 관절은 선수 안에서 좌우 순서 없이 거리 합을 최소화하도록 짝짓는다.', '선수·관절 대응 최적화 정의 명시')
replace('그래서 단순한 사람 ID 오연결 수와 완전히 같지는 않다.',
        '정답 판정을 먼저 적용하고, 그다음 상대 혼입, 누락, 위치 이탈 순으로 분류한다. 따라서 자기 예측이 없더라도 반대 슬롯에서 자기 관절이 검출되면 상대 혼입으로 분류될 수 있으며, 단순한 사람 ID 오연결 수나 잘못 놓인 예측점 수와 같지는 않다.', '오류 분류 우선순위와 역방향 혼입 명시')
replace('기본은 **일대일**(두 선수에게 서로 다른 인스턴스 또는 없음)이다.',
        '기본은 **일대일**(두 선수에게 서로 다른 인스턴스 또는 없음)이다. 정답 수가 같으면 상대 혼입 수가 더 적은 대응을, 그마저 같으면 연결된 선수 수가 더 많은 대응을 택한다.', '오라클 동률 처리 명시')
replace('두 값 모두 표 5에 적는다.',
        '두 값 모두 표 5에 적는다. 두 진단은 반대 슬롯을 갱신하는 방식과 동률 처리도 달라, 혼입 134→100의 차이를 중복 연결 금지 하나의 효과로 해석하지 않는다.', '두 오라클 진단의 차이 한정')
replace('**가림이 심할수록 정확도가 낮아졌고**,', '**보임·자기 가림·상대 가림 순으로 정확도가 낮아졌고**,', '가림의 순서 서술 완화')
replace('즉 자기 가림은 주로 위치를 흐트러뜨리고, 상대 가림은 위치 이탈에 더해 상대 혼입을 늘린다.\n다만 L1·L2는 판정 관절이 적어(201·217) 구간이 넓고, 두 수준의 정확도 구간은 겹친다.',
        'L1·L2는 판정 관절이 적어(201·217) 구간이 넓다. 결과 검토 과정에서 추가한 탐색 분석으로, 38개 원본 그룹을 같은 재표본에서 동시에 재표집해 혼입률 차이를 계산하였다(percentile bootstrap 2,000회, 시드 1103). L2−L1 차이는 +9.5%p(95% 구간 −3.5~+23.5%p)여서 자기 가림과의 차이를 확정하지 못했다. 보조 비교인 L2−L0 차이는 +11.0%p(+3.5~+20.5%p)였다. 이 추가 분석은 사전 고정된 분석과 구분한다.', 'RQ2 직접 차이와 탐색적 그룹 bootstrap 구간 추가')
replace('즉 자동 파이프라인의 상대 혼입 상당수는 한 인스턴스가 두 선수에 걸치거나 다른 선수 쪽 인스턴스가 연결된 경우로, 연결을 바로잡으면 줄어든다. 재선택 뒤에도 남는 100개는 올바른 인스턴스 안에 상대 다리가 섞인 경우다.',
        '이 결과는 정답을 이용한 인스턴스 재선택으로 본 지표를 개선할 여지가 있음을 보인다. 다만 정답을 가장 많이 맞히는 선택이 실제 신원이 올바른 인스턴스임을 보증하지는 않는다. 잔여 혼입 100건 중 자기 예측이 상대 정답에 가까운 근거만 있는 경우는 55건, 반대 슬롯의 예측이 자기 정답에 가까운 근거만 있는 경우는 35건, 두 근거 모두 있는 경우는 10건이었다. 이 중 11건은 해당 선수에 연결된 인스턴스 자체가 없었다. 따라서 잔여 100건 전체를 올바른 인스턴스 안의 다리 섞임으로 해석할 수 없다.', '잔여 오라클 100건의 실제 구성 반영')
replace('그림 10. 실패의 세 단계(표 5의 진단 수치): ① 사람 검출, ② 선수 연결, ③ 한 사람 예측 안에서 다리 섞임. 정답 기반 일대일 재선택(②)에서 상대 혼입이 가장 크게 줄었다(369 → 100).',
        '그림 10. 정답 정보를 이용한 별도 진단 조건과 잔여 혼입(표 5). 정답 몸 박스 입력과 정답 기반 일대일 재선택은 각각 다른 진단이며, 서로 배타적인 오류 원인의 완전 분해가 아니다. 재선택 후 혼입 100건에는 인스턴스 미연결 11건도 포함된다.', '그림10을 별도 진단 조건으로 정정')
replace('**상대 가림은 상대 혼입을, 자기 가림은 위치 이탈을 늘린다.** L1과 L2의 위치 이탈 비율은 비슷했고(21%·24%), 상대 혼입은 L2에서 가장 높았다(30%).',
        '**상대 가림에서 혼입률이 가장 높았으나 자기 가림과의 차이는 불확실하다.** L1과 L2의 위치 이탈 비율은 비슷했고(21%·24%), 상대 혼입은 L2에서 가장 높았다(30%). 다만 L2−L1 혼입률 차이의 추가 탐색 구간은 0을 포함했다(6.2절). L1·L2는 가림의 주체를 구분한 유형이며 가림 면적이나 심도의 순서를 뜻하지 않는다.', '논의의 RQ2 결론 한정')
replace('**선수 연결 단계를 먼저 개선해야 한다.**', '**선수 연결에 개선 여지가 있으나 실제 개선 방법은 아직 확인되지 않았다.**', '오라클에서 개발 우선순위로의 과도한 추론 완화')
replace('그러므로 박스를 잘 찾는 것보다 "이 다리가 어느 선수의 것인가"를 판단하는 단계(선수 단위 추적, 다리 사슬 연결, 상대 다리 배제)를 먼저 개선해야 한다.',
        '향후에는 "이 다리가 어느 선수의 것인가"를 판단하는 선수 연결과 관절 단위 소유권 추정을 구분해 검증할 필요가 있다. 이 진단만으로 오류 원인을 완전히 분리하거나 어느 개선법이 실제로 효과적인지 확정할 수는 없다.', '연구 우선순위를 검증 과제로 표현')

# Precisely name the existing modified metric; no evaluator results are replaced.
for old,new in [('표준 지표(OKS 기반 AP)','하체 6점으로 수정한 COCO형 OKS/AP'),('표준 지표(OKS/AP)','수정 OKS/AP'),('표준 지표','수정 OKS/AP'),('표준 합격선','수정 OKS 기준')]:
    text=text.replace(old,new)
changes.append('초록·본문·표·부록·결론의 수정 OKS/AP 명칭 통일')
replace('다섯째, 하체 6점으로 수정한 COCO형 OKS/AP로 채점하면 모델 순위가 달라졌고, 수정 OKS 기준을 통과한 선수의 16–34%에 상대 관절이 섞여 있었다.',
        '다섯째, 하체 6점으로 수정한 COCO형 OKS/AP와 소유권+위치 지표의 모델 순위가 달랐고, 수정 OKS 0.5 이상인 인스턴스에 대응된 선수의 16–34%에서 본 연구의 상대 혼입 규칙이 검출되었다.', '국문 초록의 수정 AP 결과 범위 한정')
replace('Fifth, OKS-based AP reordered models, and 16–34% of athletes passing OKS ≥0.5 contained an opponent joint.',
        'Fifth, a modified COCO-style OKS/AP evaluation using six lower-body keypoints produced a different model ranking. Our opponent-swap criterion was detected for 16–34% of athletes whose assigned instance achieved modified OKS ≥0.5.', '영문 초록의 수정 AP 명칭·혼입 정의 정렬')
replace('However, real user clicks on eight new-match groups did not reduce opponent swaps in blinded judgment',
        'However, a reduction in opponent swaps was not confirmed with real user clicks on eight new-match groups in blinded judgment', '영문 초록의 실사용 음성 결과 표현 정렬')
replace('- **수정 OKS/AP 비교(사후 분석, 6.9절)**: 같은 예측을 COCO 방식 OKS로도 채점한다(하체 6점, k=2σ, COCO σ, 이름끼리 짝짓기, 면적 = 정답 몸 박스 면적 및 ×0.5).\n  AP는 프레임별 검출 점수 순 탐욕 짝짓기, OKS 0.50–0.95, 101점 보간으로 구한다. 두 선수 박스와 겹치지 않는(IoU < 0.1) 예측은 표시되지 않은 배경 인물로 보고 뺀다. 공식 도구가 아니라 같은 규칙의 자체 구현이다.',
        '- **수정 OKS/AP 비교(사후 분석, 6.9절)**: 같은 예측을 하체 6점으로 수정한 COCO형 OKS/AP로도 채점한다(k=2σ, COCO σ, 관절 이름끼리 짝짓기, 면적 = 정답 몸 박스 면적 및 ×0.5). 예측 관절 점수가 0.3 미만이면 해당 관절의 OKS 기여를 0으로 둔다. 공식 COCO의 computeOks는 같은 관절별 예측 점수 문턱을 적용하지 않으므로[72], 본 수치는 공식 COCO keypoint AP와 동일하지 않다.\n  인스턴스는 검출 점수로 정렬하며, 검출 점수가 없으면 하체 관절 점수의 평균을 쓴다. AP는 프레임별 점수 순 탐욕 대응, OKS 0.50–0.95, 101점 보간으로 구한다. 두 선수 박스와 겹치지 않는(IoU < 0.1) 예측은 미주석 배경 인물로 보고 뺀다. 하체 관절 수·면적 근사·관절 점수 문턱·배경 제외를 적용한 자체 구현이며, 공식 evaluator와의 수치 동등성 검증은 하지 않았다.', '수정 AP의 점수 문턱·정렬·공식 구현과의 차이 명시')
replace('### 6.9 수정 OKS/AP로 재면 무엇이 보이지 않는가 (표 8, 사후 분석)',
        '### 6.9 수정 OKS/AP와 소유권 지표의 차이 (표 8, 사후 분석)', '6.9절 제목을 검증 범위에 맞춤')
replace('| OKS ≥0.5 통과 선수 중 상대 관절 포함 |','| 수정 OKS ≥0.5 통과 선수의 혼입 판정 |','표8 열 제목 정정')
replace('**수정 OKS 기준을 통과한 선수에도 상대 관절이 섞여 있었다.** OKS 0.5 이상을 통과한 선수 인스턴스의 16–34%에 상대 관절이 하나 이상 있었고(통과 선수 관절의 5.8–11.4%), OKS 0.75 이상에서도 10–24%였다(38그룹). 면적을 절반으로 줄인 엄격한 OKS에서도 같은 경향이었다(11.8–28.5%).',
        '**수정 OKS 기준을 통과한 경우에도 본 연구의 상대 혼입 판정이 남았다.** 수정 OKS 0.5 이상인 인스턴스에 대응된 선수의 16–34%에서 상대 혼입 규칙이 한 관절 이상 검출됐고(통과 선수 관절의 5.8–11.4%), 수정 OKS 0.75 이상에서도 10–24%였다(38그룹). 이 판정에는 반대 슬롯에서 자기 관절이 검출된 경우도 포함된다. 면적을 절반으로 줄인 조건에서도 같은 경향이었다(11.8–28.5%).', 'OKS 통과 사례의 혼입 판정을 운영 정의로 한정')
replace('OKS는 관절별 부분 점수를 사람 단위로 평균하므로, 관절 몇 개가 상대 것으로 바뀌어도 "맞은 사람"으로 남는다.',
        'OKS는 관절별 유사도를 인스턴스 단위로 평균하므로 일부 관절에 오류가 있어도 정한 문턱을 넘을 수 있다. 본 수정 OKS/AP에서 관찰한 결과를 공식 COCO 평가 전체의 성질로 일반화하지 않는다.', '수정 AP에서 공식 COCO 전체로의 일반화 제한')
replace('수정 OKS/AP로 채점하면 상대 관절이 섞인 선수의 상당수가 "맞은 사람"으로 남고 모델 순위도 달라졌다(6.9절).',
        '수정 OKS/AP에서는 문턱을 넘은 인스턴스에 대응된 선수에서도 본 혼입 규칙이 검출됐고, 소유권+위치 지표와 모델 순위가 달랐다(6.9절).', '논의의 AP 결과 표현 정렬')
replace('(3) 수정 OKS/AP로는 이 문제가 드러나지 않음을 보였다.',
        '(3) 본 수정 OKS/AP만으로는 소유권 관련 오류가 충분히 드러나지 않음을 보였다.', '결론의 평가 지표 주장 범위 제한')
replace('- **수정 OKS/AP 비교(6.9)**: 하체 6점만 쓰고 OKS 면적을 박스로 근사한 사후 분석이며, COCO 공식 도구가 아닌 자체 구현이다.',
        '- **수정 OKS/AP 비교(6.9)**: 하체 6점·박스 면적 근사·예측 관절 점수 0.3 문턱·미주석 배경 제외를 적용한 사후 분석이다. 공식 COCO 도구와 동일한 평가가 아니며 공식 evaluator와의 수치 동등성도 검증하지 않았다. 순위·통과 사례에 관한 결론은 본 수정 구현에 한정한다.', '수정 AP 한계 확장')

# Reliability, reporting, tool limitations and cohort roles.
replace('이는 포즈 모델의 관절 신뢰도가 실제 정확도와 잘 맞지 않는다(보정되지 않는다)는 선행 분석[39]과 같은 방향이다.',
        '관절 신뢰도의 확률 보정은 별도 검증 대상이다[39]. 본 분석의 AUROC는 판별력을 평가하며 확률 보정 자체를 검증하지 않는다. 여기서는 관절 점수가 소유권 관련 오류를 구분하는 능력이 제한적이었다.', '판별력과 확률 보정 구분')
replace('| 좌표 0.05·s 이내: L0 / L1 / L2 | 96.5% (n=207) / 87.0% (31) / 95.5% (26) |',
        '| 좌표 0.05·s 이내: L0 / L1 / L2 | 96.5% (192/199쌍) / 87.0% (20/23쌍) / 95.5% (21/22쌍) |', '표7 실제 짝지어진 좌표 분모 수정')
replace('1차 주석 점 264개 중 20개는 2차 주석자가 L3(좌표 없음)로 두어 짝이 없었다.',
        '1차 주석 점 264개 중 20개는 2차 주석자가 L3(좌표 없음)로 두어 짝이 없었다. 좌표 일치율은 두 주석자가 모두 좌표를 남긴 244쌍 중 233쌍(95.5%)이다. 가림별 1차 좌표 수는 L0 207·L1 31·L2 26개이고, 실제 짝 수는 각각 199·23·22개다.', '일치율의 조건부 분모 설명')
replace('같은 기준으로 잰 모델 성능(정확도 63.2%, 상대 혼입 21%)과 비교하면 차이가 훨씬 작다.',
        '전체 38그룹의 모델 성능(정확도 62.2%, 상대 혼입 21%)과 비교하면 불일치가 훨씬 적었다. 다만 일치도와 모델 성능은 평가 표본과 분모가 다르다.', '63.2 오기와 표본 차이 수정')
replace('이 장의 수치는 실사용 확인 실험을 빼면 개발 자료의 탐색 결과이므로, 본문 결론의 근거로 쓰지 않는다.',
        '이 장에는 개발 자료의 탐색과 방법을 고정한 뒤 처음 평가한 외부·독립 시험을 구분해 제시한다. 개발 탐색 수치는 개선 방법의 확증 근거로 쓰지 않는다.', '8장 개발 탐색·독립 시험 구분')
replace('이 부록은 8장의 세부 수치를 모은다. **D.7을 빼면 평가 자료와 같은 프레임으로 방법을 정하고 고친 개발용·탐색 결과이며, 본문 결론의 근거로 쓰지 않는다.**',
        '이 부록은 8장의 세부 수치를 모은다. 개발 탐색과 방법을 고정한 뒤 처음 평가한 외부·독립 시험을 구분한다. **G71–G80은 최초 시험 당시 독립 자료였으나 후속 방법 개발에 재사용한 뒤에는 개발 자료다. G81–G88은 실험 11의 독립 확인에 사용했다.** 개발 탐색을 독립 확증으로 해석하지 않는다.', '부록D 자료 역할의 시점 구분')
replace('이 시험만 개발 자료가 아니라 새 경기 8그룹(G81–G88)이다.',
        '이 시험은 개발에 쓰지 않은 새 경기 8그룹(G81–G88)을 사용했다.', 'D.7 독립 시험 범위 표현 수정')
tool_limit='입력 도구에서 화면 배율에 따른 좌표 변환 및 계산 중 입력 문제가 발견돼 수정됐으나, 기존 사용자 입력에 미친 영향은 완전히 확인하지 못했다. 저장 박스와 검출 박스의 겹침만으로 클릭 좌표의 정확성을 검증할 수는 없다. 따라서 이 결과는 해당 입력 도구와 절차를 포함한 실사용 시험의 결과로 해석한다.'
replace('G87은 저장된 박스와 자동 검출 박스의 겹침이 약 0.4로 낮았다.',
        'G87은 저장된 박스와 자동 검출 박스의 겹침이 약 0.4로 낮았다.\n'+tool_limit, 'D.7 입력 도구 문제와 영향 미확인 보고')
replace('- **실사용 확인 실험**: 새 경기 8그룹뿐이고 클릭과 판정을 모두 저자 1인이 했다. 좌표 정답이 없어 위치 정확도는 평가하지 않았다. 이 8그룹은 결과를 보았으므로 최종 시험 자료로 다시 쓸 수 없다.',
        '- **실사용 확인 실험**: 새 경기 8그룹뿐이고 클릭과 판정을 모두 저자 1인이 했다. 좌표 정답이 없어 위치 정확도는 평가하지 않았다. 입력 도구의 화면 배율 좌표 변환·계산 중 입력 문제는 수정됐지만 기존 입력에 미친 영향은 완전히 확인하지 못했다. 방법 자체의 효과와 도구·입력 절차의 영향을 분리할 수 없다. 이 8그룹은 결과를 보았으므로 최종 시험 자료로 다시 쓸 수 없다.', '9장 입력 도구 한계 추가')
text=text.replace('실전 제3자 넘어감 34 → 13','실전 제3자 넘어감 34% → 13%').replace('(실전 34 → 13)','(실전 34% → 13%)').replace('(기억을 꺼도 14)','(기억을 꺼도 14%)').replace('넘어감 34 → 13, 정확도 개선 없음','넘어감 34% → 13%, 정확도 개선 없음')
changes.append('제3자 넘어감의 비율 단위 보완')
replace('2021년 Pan IBJJF 노기 대회 분석에서 힐훅을 허용한 경기의 무릎 부상은 1,000경기당 26.5건으로, 금지한 경기(2.2건)의 약 12배였다[2](2차 출처 요약 기준, 원문 초록 미확인).',
        '2021년 IBJJF 대회 자료의 횡단면 비교에서 힐훅 노출군의 무릎 부상은 1,000경기당 26.5건, 비노출군은 2.2건이었다(RR 12.0, 95% 신뢰구간 1.5–96.1)[2]. 비교 집단은 성인·마스터 구성이 달라, 이 차이를 규칙 허용만의 인과 효과로 단정하지 않는다.', '참고문헌2 저자 초록 확인 및 비교 범위 반영')
replace(' [부상률 수치는 2차 출처 요약으로 확인, 원문 초록 미확인]','', '참고문헌2 확인 상태 메모 제거')
ref72='[72] COCO API. Python keypoint evaluation: cocoeval.py, computeOks [software]. https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py (확인: 2026-11-03).'
replace('## 부록 A. 이전 보정 시도와 채택하지 않은 이유',ref72+'\n\n## 부록 A. 이전 보정 시도와 채택하지 않은 이유','공식 평가 구현의 출처 추가')

# Copy all referenced figures and replace figure 10 with a newly drawn diagnostic diagram.
images=re.findall(r'!\[([^\]]*)\]\(([^)]+)\)',text)
for alt,rel in images:
    src=(SOURCE.parent/rel).resolve()
    dst=ASSETS/src.name
    assert src.exists(),src
    shutil.copy2(src,dst)
    text=text.replace(f']({rel})',f'](paper_submission_v2_assets/{dst.name})')
old_figure='paper_submission_v2_assets/fig10_failure_stages.png'
new_figure='paper_submission_v2_assets/fig10_oracle_diagnostics.png'
assert old_figure in text
text=text.replace(old_figure,new_figure)
changes.append('그림10 새 진단 도식으로 교체')

def figure():
    im=Image.new('RGB',(1800,610),'white'); d=ImageDraw.Draw(im)
    regular='C:/Windows/Fonts/malgun.ttf'; bold='C:/Windows/Fonts/malgunbd.ttf'
    font=lambda n,b=False:ImageFont.truetype(bold if b else regular,n)
    d.text((900,35),'별도 진단 조건과 잔여 혼입',font=font(34,True),fill='#111111',anchor='mm')
    d.text((900,83),'서로 배타적인 오류 원인의 완전 분해가 아님',font=font(25),fill='#555555',anchor='mm')
    cards=[('정답 몸 박스 입력','머리부터 발끝까지의\n사람 정답 박스로 추론','누락 51 → 0\n정확도 0.622 → 0.695','#4C78A8'),
           ('정답 기반 일대일 재선택','정답 관절 수를 최대화하는\n예측 인스턴스 조합 선택','혼입 369 → 100\n정확도 0.622 → 0.750','#D85858'),
           ('재선택 후 잔여 혼입','혼입 100건\n인스턴스 미연결 11건 포함','관절 혼합·반대 슬롯 검출 등\n잔여 오류의 원인은 미분리','#DB831F')]
    for j,(title,body,foot,color) in enumerate(cards):
        x=35+j*590; box=(x,130,x+550,570)
        d.rounded_rectangle(box,radius=20,fill='white',outline=color,width=4)
        d.rounded_rectangle((x+2,132,x+548,226),radius=17,fill=color)
        d.rectangle((x+2,195,x+548,225),fill=color)
        d.text((x+275,177),title,font=font(29,True),fill='white',anchor='mm')
        d.multiline_text((x+275,315),body,font=font(28),fill='#111111',anchor='mm',align='center',spacing=12)
        d.multiline_text((x+275,468),foot,font=font(26),fill='#333333',anchor='mm',align='center',spacing=12)
    im.save(ASSETS/'fig10_oracle_diagnostics.png')
figure()
# Avoid a misleading orphan copy in the v2 asset set.
(ASSETS/'fig10_failure_stages.png').unlink()

target=OUT/'paper_submission_v2.md'
target.write_text(text,encoding='utf-8')

# Build the editable document using the source's typography and page dimensions.
doc=Document(); sec=doc.sections[0]
sec.page_width,sec.page_height=Cm(21),Cm(29.7)
sec.left_margin=sec.right_margin=Cm(1.8); sec.top_margin=sec.bottom_margin=Cm(1.8)
FONT='Malgun Gothic'
for name in ('Normal','Title','Heading 1','Heading 2','List Bullet'):
    st=doc.styles[name]; st.font.name=FONT; st.font.color.rgb=RGBColor(0,0,0)
    st.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),FONT)
doc.styles['Normal'].font.size=Pt(10)
doc.styles['Normal'].paragraph_format.line_spacing=1.4
doc.styles['Normal'].paragraph_format.space_after=Pt(5)
doc.styles['Heading 1'].font.size=Pt(13)
doc.styles['Heading 2'].font.size=Pt(11)
doc.styles['Title'].font.size=Pt(18)
for name in ('Heading 1','Heading 2'):
    doc.styles[name].paragraph_format.keep_with_next=True

def run_text(p,s,size=None):
    s=s.replace('\\*','*')
    for i,part in enumerate(re.split(r'\*\*',s)):
        for j,sub in enumerate(re.split('`',part)):
            if not sub: continue
            r=p.add_run(sub);r.bold=bool(i%2)
            if size:r.font.size=Pt(size)

def center(s,size,bold=False,after=0,style=None):
    p=doc.add_paragraph(style=style);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=p.add_run(s);r.bold=bold;r.font.size=Pt(size);p.paragraph_format.space_after=Pt(after)

title=re.search(r'c-title">(.*?)<',text).group(1)
center('졸업논문',15,after=80);center(title,18,True,185,'Title')
center('순천향대학교 AI빅데이터학과',13);center('박상현',13,after=12)
center('지도교수 김재윤 교수',12,after=30);center('2026년 12월',12)
doc.add_page_break()
headings=[(len(m.group(1)),m.group(2)) for m in re.finditer(r'^(##|###) (.+)$',text,re.M)]
toc_paragraphs=[]
toc_file=OUT/'docx_page_inventory.json'
docx_pages=json.loads(toc_file.read_text(encoding='utf-8'))['pages'] if toc_file.exists() else {}
def toc():
    doc.add_page_break()
    doc.add_heading('목차',1)
    for lv,t in headings:
        if t in ('초록','Abstract'):continue
        p=doc.add_paragraph();p.paragraph_format.space_after=Pt(0)
        p.paragraph_format.line_spacing=1.0
        p.paragraph_format.left_indent=Cm(.35 if lv==3 else 0)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(17.2),WD_TAB_ALIGNMENT.RIGHT)
        run_text(p,t+'\t'+str(docx_pages.get(t,'')),9);toc_paragraphs.append((t,p))

lines=text.splitlines();i=next(k for k,s in enumerate(lines) if s.startswith('## 초록'));para=[]
def flush():
    if para:
        p=doc.add_paragraph();run_text(p,' '.join(para))
        if re.match(r'^표 [0-9A-Z]',para[0]):p.paragraph_format.keep_with_next=True
        para.clear()

while i<len(lines):
    x=lines[i]
    if x.startswith('<!--TOC'):flush();toc()
    elif x.startswith('## '):
        flush()
        if x[3:].startswith(('Abstract','1. 서론','참고문헌','부록 A.')):doc.add_page_break()
        doc.add_heading(x[3:],1)
    elif x.startswith('### '):flush();doc.add_heading(x[4:],2)
    elif x.startswith('!['):
        flush();rel=re.match(r'!\[[^\]]*\]\(([^)]+)\)',x).group(1)
        doc.add_picture(str(OUT/rel),width=Cm(17.3));doc.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
        doc.paragraphs[-1].paragraph_format.keep_with_next=True
    elif x.startswith('|'):
        flush();rows=[]
        while i<len(lines) and lines[i].startswith('|'):
            if not re.match(r'^\|[\s:|-]+\|$',lines[i]):rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')])
            i+=1
        i-=1;n=max(map(len,rows));t=doc.add_table(rows=len(rows),cols=n);t.style='Table Grid';t.alignment=WD_TABLE_ALIGNMENT.CENTER
        for a,row in enumerate(rows):
            for b,s in enumerate(row):
                cell=t.cell(a,b);cell.text='';cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(2);p.paragraph_format.line_spacing=1.15
                run_text(p,s,7.4 if n>=9 else 8)
                if a==0:
                    p.paragraph_format.keep_with_next=True
                    for r in p.runs:r.bold=True
                    shd=OxmlElement('w:shd');shd.set(qn('w:fill'),'EEF2F7');cell._tc.get_or_add_tcPr().append(shd)
            trpr=t.rows[a]._tr.get_or_add_trPr();no_split=OxmlElement('w:cantSplit');trpr.append(no_split)
            if a==0:
                repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
        doc.add_paragraph()
    elif x.startswith('- '):flush();run_text(doc.add_paragraph(style='List Bullet'),x[2:])
    elif x.startswith('  ') and x.strip():flush();run_text(doc.paragraphs[-1],' '+x.strip())
    elif not x.strip():flush()
    else:para.append(x)
    i+=1
flush()
sec.different_first_page_header_footer=True
p=sec.footer.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.CENTER
f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');p._p.append(f)
doc.core_properties.title=title;doc.core_properties.author='박상현'
doc.save(OUT/'paper_submission_v2.docx')

diff=''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile='paper_submission_v1.md',tofile='paper_submission_v2.md'))
(OUT/'submission_v2_changes.diff').write_text(diff,encoding='utf-8')
(OUT/'수정내역_20261103.md').write_text('**제출본 v2 수정 내역 — 2026-11-03**\n\n'+'\n'.join(f'- {s}' for s in changes)+'\n\n주 평가·기존 AP 결과 수치는 변경하지 않았다. RQ2 직접 차이와 잔여 오라클 구성은 검토 중 추가한 탐색 검산으로 표시했다. 공식 evaluator 대조나 새 모델 학습은 수행하지 않았다.\n',encoding='utf-8')
source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
manifest=dict(source=str(SOURCE),source_sha256=source_hash,changes=changes,tables=len(doc.tables),figures=len(doc.inline_shapes),
              references=sorted(set(map(int,re.findall(r'^\[(\d+)\]',text,re.M)))),
              audit_source=str(WORK/'paper_review_audit_20261103.json'))
(OUT/'revision_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
assert '올바른 인스턴스 안에 상대 다리가 섞인 경우다' not in text
assert '정확도 63.2%' not in text
assert '−3.5~+23.5%p' in text and '192/199쌍' in text
assert len(doc.inline_shapes)==len(images)==10
assert len(manifest['references'])==72
print(json.dumps(dict(output=str(OUT),changes=len(changes),tables=len(doc.tables),figures=len(doc.inline_shapes)),ensure_ascii=False))
