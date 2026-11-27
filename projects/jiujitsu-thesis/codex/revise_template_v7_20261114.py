"""Review corrections to the compact v7 manuscript. Original files stay intact."""
from pathlib import Path
import difflib,hashlib,json,re,shutil,sys
from PIL import Image,ImageDraw,ImageFont
sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).parent;SOURCE=Path('D:/Assign/JIUJITSU/docs/paper_template_v7.md')
OUT=ROOT/'output/paper_template_v7_revised_20261114';OUT.mkdir(parents=True,exist_ok=True)
NAME='paper_template_v7_revised';ASSETS=OUT/(NAME+'_assets');ASSETS.mkdir(exist_ok=True)
original=SOURCE.read_text(encoding='utf-8');text=original;changes=[]
def rep(old,new,why):
    global text
    assert text.count(old)==1,(why,text.count(old),old[:90])
    text=text.replace(old,new);changes.append(why)
def para(prefix,new,why):
    matches=[x for x in text.splitlines() if x.startswith(prefix)]
    assert len(matches)==1,(prefix,len(matches))
    rep(matches[0],new,why)
rep('기성 2D 포즈 추정의 무릎·발목 위치 오류','기성 2D 포즈 추정의 고관절·무릎·발목 위치 오류','국·영문 제목과 실제 평가 관절 일치')
rep('2021년 Pan IBJJF 노기 대회 분석에서 힐훅을 허용한 경기의 무릎 부상은 1,000경기당 26.5건으로, 금지한 경기(2.2건)의 약 12배였다는 보고가 있다(Piekarski et al., 2026)(2차 출처 요약 기준).',
    '2021년 IBJJF 대회 자료의 횡단면 비교에서 힐훅 노출군의 무릎 부상은 1,000경기당 26.5건, 비노출군은 2.2건이었다(RR 12.0, 95% 신뢰구간 1.5–96.1). 성인·마스터 집단의 차이가 있어 규칙 허용만의 인과 효과로 해석하지 않는다(Piekarski et al., 2026).','부상 논문의 1차 초록 확인과 비교 집단 한계 반영')
rep('2025년 스포츠 포즈 추정 체계적 고찰에서 그래플링 연구는 없었다','2025년 스포츠 포즈 추정 체계적 고찰도 운동 복잡도와 자료·검증 조건에 따른 적용 한계를 강조하였다','체계적 고찰에서 전체 연구 부재로의 과도한 일반화 제거')
rep('(RQ1) 가림이 심해질수록 두 오류는 얼마나 늘어나는가?', '(RQ1) 보임·자기 가림·상대 가림에 따라 두 오류는 어떻게 달라지는가?','가림의 유형과 심도 구분')
para('본 논문에서 **선수 연결**',
     '본 논문에서 **선수 연결**은 예측 인스턴스를 선수 A·B에 잇는 단계다. **상대 혼입**은 자기 슬롯의 예측이 상대 정답에 가까운 경우와 반대 슬롯의 예측이 자기 정답에 가까운 경우를 포함하는 운영 정의다. **위치 이탈**은 대응 예측이 위치 문턱 밖이며 혼입 규칙에도 해당하지 않는 오류로, 소유권이 맞음을 보장하지 않는다. **누락**은 연결·유효 관절이 없고 혼입 규칙에도 해당하지 않는 경우다. 2장은 이론적 배경을, 3장은 재료 및 방법을, 4장은 결과를, 5장은 고찰과 후속 실험·한계를 다룬다.','용어 정의를 실제 채점 규칙과 일치')
rep('밀착한 두 사람의 3D 자료로는 CHI3D(Fieraru et al., 2020), Hi4D(Yin et al., 2023), Harmony4D(Khirodkar et al., 2024)가 있지만, 바닥 그래플링이나 다리 얽힘 장면은 다루지 않는다.',
    '밀착한 두 사람의 3D 자료로는 CHI3D(Fieraru et al., 2020), Hi4D(Yin et al., 2023), Harmony4D(Khirodkar et al., 2024)가 있다. Harmony4D에는 그래플링·MMA가 포함되지만, 본 연구의 BJJ 바닥 다리 얽힘 기술별·관절별 소유권 평가와는 수집 조건과 평가 목적이 다르다.','Harmony4D에 그래플링이 없다는 사실 오류 수정')
para('이처럼 밀착 장면의 소유권 문제는',
     '이처럼 밀착 장면의 소유권 문제는 여러 분야에서 언급되었다. 본 연구는 단일 카메라 BJJ 영상에서 관절 단위 소유권 관련 오류를 가림 유형별로 직접 정량화하는 데 초점을 둔다. 다음 장에서 이를 위한 자료와 평가 방법을 설명한다.','선행 평가가 전혀 없다는 단정 완화')
para('통계적 독립 단위는 채널 단위로',
     '신뢰구간 재표집의 단위는 원본 그룹이다. 수집 영상은 채널별로 묶고 다른 채널의 재업로드가 의심되면 같은 그룹으로 합치도록 하였다. 자동 스캔으로 두 주 인물이 8초 이상 연속으로 보이는 단일 카메라 구간 371개를 찾고, 그룹마다 자동 점수 1위 구간을 먼저 제안하였다. 키프레임 시트에서 컷·편집을 확인해 구간을 잘라내거나 다음 자동 후보로 바꾸었으며, 동작의 성공 여부로 프레임을 고르지는 않았다. 최종 25개 그룹(다리 얽힘 17, 비교군 8)에서 그룹당 균등 간격 키프레임 10장, 모두 250장을 고정하였다.','구간 선별의 실제 재선택 과정과 재표집 단위 명시')
rep('방법을 정하는 데 쓰지 않은 독립 실전 10그룹에서', '최초 시험 당시 방법 개발에 쓰지 않았던 실전 10그룹에서','독립 자료의 역할을 최초 시험 시점으로 한정')
rep('가림 수준별 관절 수는 L0 1,346, L1 201, L2 217, L3 1,044였다.', '이 중 판정 가능한 L0–L2는 1,764개이고, L0 1,346·L1 201·L2 217·L3 1,044개였다.','전체 관절과 판정 관절 분모 구분')
rep('| Scene | Groups | Frames | Demo / live | Joints |','| Scene | Groups | Frames | Demo / live groups | Scorable joints |','Table 1의 활동 유형·관절 수 분모 명시')
assert text.count('| Swap | Drift | Missing |')==2
text=text.replace('| Swap | Drift | Missing |','| Swap | Drift | Miss. |')
changes.append('표 글자 9pt에서 숫자와 열 제목이 불필요하게 쪼개지지 않도록 열폭·여백 조정')
rep('가림 수준은 L0(보임), L1(자기 가림), L2(상대 가림), L3(화면 밖·판단 불가)의 네 단계이고,','가림 유형은 L0(보임), L1(자기 가림), L2(상대 가림), L3(화면 밖·판단 불가)로 구분하며,','가림 주석을 심도의 서열로 오해하지 않도록 수정')
rep('모든 모델은 공개 가중치를 그대로 쓰고 학습·문턱 조정을 하지 않았다.', '주 비교의 7개 모델은 공개 가중치를 그대로 쓰고 본 자료로 학습·문턱 조정을 하지 않았다.','주 평가와 후속 학습 실험의 범위 구분')
para('거리 기준 s는 그 선수의',
     '거리 기준 s는 그 선수의 정답 몸 박스 대각선이고 주 문턱은 0.05·s다. 예측 인스턴스는 박스 IoU 합을 최대화하는 일대일 대응으로 선수에게 잇고, IoU가 0.1 미만인 쌍은 허용하지 않는다. 각 관절 종류 안에서 좌우는 거리 합을 최소화해 짝짓는다. L3·판단 불가를 제외한 뒤 정답, 상대 혼입, 누락, 위치 이탈 순으로 판정한다. 혼입은 자기 슬롯의 예측이 상대의 같은 종류 정답 관절 0.05·s 이내이거나, 반대 슬롯의 점수 0.3 이상 예측이 자기 정답 관절 0.05·s 이내인 경우다. 따라서 자기 예측이 없어도 혼입으로 분류될 수 있다. 주 지표는 판정 관절 1,764개에 대한 소유권+위치 정확도다. 신뢰구간은 원본 그룹 단위 bootstrap 2,000회로 구했다(Maier-Hein et al., 2018; Miller, 2024). 무릎 각도는 고관절–무릎–발목의 2D 투영각 오차로 재고 해부학적 굴곡각이나 부하로 해석하지 않는다.','IoU 최적 대응·관절 대응·판정 우선순위 수정')
rep('## 4. 결과',
    '정답 기반 일대일 재선택은 두 선수에게 서로 다른 예측 인스턴스 또는 연결 없음을 허용하고, 정답 수 최대·혼입 수 최소·연결 수 최대 순으로 고른다. 정답 좌표를 쓰는 진단이며 실사용 신원 연결을 보증하지 않는다.\n\n'
    '사후 보조 분석인 수정 COCO형 OKS/AP는 하체 6점과 정답 몸 박스 면적을 쓰며, 점수 0.3 미만 관절의 기여는 0으로 둔다. 검출 점수(없으면 하체 관절 점수 평균) 순으로 대응하고, OKS 0.50–0.95의 101점 보간 AP를 계산한다. 두 선수 박스 모두와 IoU가 0.1 미만인 배경 예측은 제외한다. 공식 COCO API는 같은 관절별 점수 문턱을 적용하지 않으므로 본 수치는 공식 keypoint AP와 동등하지 않으며, 공식 도구와의 수치 대조도 수행하지 않았다(COCO API, 2015).\n\n## 4. 결과','오라클 선택 규칙과 수정 AP의 재현 가능한 정의 추가')
para('가림이 심할수록 정확도가 낮아졌다',
     '보임·자기 가림·상대 가림 순으로 정확도가 낮아졌고(Table 3, Fig. 2), 이 순서는 7개 모델에서 같았다. 혼입률은 L2 30%, L1 21%, L0 19%였고 위치 이탈은 L1 21%·L2 24%였다. 다만 L1·L2는 가림 주체가 다른 유형으로 심도의 서열이 아니다. 기존 저장 예측을 검토하며 추가한 탐색 분석에서 38그룹을 짝지어 재표집한 L2−L1 혼입률 차이는 +9.5%p(95% 구간 −3.5~+23.5%p)로 0을 포함하였다(percentile bootstrap 2,000회, 시드 1103). L2−L0는 +11.0%p(+3.5~+20.5%p)였다. 따라서 RQ2의 자기 가림 대비 차이는 확정하지 못했으며, 이 추가 검산은 사전 고정 분석과 구분한다.','RQ2 직접 차이·탐색 통계 추가 및 결론 한정')
rep('### 4.4 오류의 발생 단계','### 4.4 정답 정보를 이용한 진단','오라클을 완전한 원인 분해로 오해하지 않도록 제목 수정')
rep('| L1 self-occluded |','| L1 self |','Table 3 가림 유형 열의 불필요한 단어 쪼개짐 방지')
rep('| L2 opponent-occluded |','| L2 opponent |','Table 3 상대 가림 라벨의 가독성 개선')
para('선수 연결 단계를 개선할 여지가 컸다',
     '정답 정보를 이용한 별도 진단에서 개선 여지가 보였다(Table 4, Fig. 3). 정답 몸 박스 입력은 누락을 51→0개로 줄이고 정확도를 0.073 높였으나 혼입은 312개였다. 정답 기반 일대일 재선택은 혼입을 369→100개로 줄였고 A/B 교환만 허용하면 163개였다. 검토 중 잔여 100건의 판정 근거를 확인하니 자기 예측의 상대 정답 근접만 55건, 반대 슬롯 예측의 자기 정답 근접만 35건, 두 근거 모두 10건이었다. 이 중 11건은 자기 인스턴스 자체가 연결되지 않았다. 따라서 잔여 100건을 모두 올바른 사람 예측 안의 다리 섞임으로 해석할 수 없다. 정답 몸 박스와 재선택은 서로 다른 진단이며 오류 원인의 완전한 분해가 아니다.','잔여 혼입 100건 원인 단정 제거·기존 검산 구성 반영')
rep('Fig. 3. Three stages of failure and the diagnostic numbers of Table 4.', 'Fig. 3. Separate ground-truth diagnostics and residual swap labels; these are not a complete causal decomposition.','Fig. 3의 인과 단계 도식을 진단 도식으로 교체')
rep('무릎 각도 오차의 큰 부분은 위치 오차보다 소유권 오류에서 왔다', '무릎 각도 오차는 상대 관절을 사용한 경우 더 컸다','무릎각 결과의 인과 해석 완화')
rep('이는 포즈 모델의 신뢰도가 실제 정확도와 잘 맞지 않는다는 선행 분석(Gu et al., 2024)과 같은 방향이다.', 'AUROC는 판별력을 평가하며 확률 보정 자체를 검증하지 않는다. 확률 보정의 문제를 다룬 선행 연구(Gu et al., 2024)와는 평가 대상을 구분한다.','AUROC와 확률 보정의 혼동 수정')
para('2차 주석자와의 비교에서',
     '2차 주석자 비교에서 좌표는 두 주석자가 모두 점을 남긴 244쌍 중 233쌍(0.05·s 이내 95.5%)이 일치했고, 1차 점 264개 중 20개는 2차 좌표가 없었다. 소유권 일치는 98.5%였다. 모델 평가와 표본·분모가 달라 직접 우열 비교는 제한되지만 불일치는 모델 오류보다 적었다. 가림 유형 판단의 κ는 0.69, 고관절은 0.56이었다. Harmony4D(Khirodkar et al., 2024)의 그래플링 16·MMA 9 시퀀스에서는 모든 모델이 그래플링(0.74–0.80)에서 MMA(0.87–0.92)보다 낮았다. 다만 3D 인체 맞춤 결과를 투영한 의사 정답이며, 본 자료와 정답 정의·촬영 조건이 다르다.','일치도의 조건부 분모와 외부 의사 정답 범위 명시')
rep('### 4.7 표준 지표와의 차이','### 4.7 수정 OKS/AP와의 차이','4.7절의 자체 지표 명칭 수정')
para('표준 지표로 채점하면',
     '같은 저장 예측을 수정 OKS/AP로 채점하면 모델 순위가 달랐다(Table 6). 1위만 같았고 ViTPose-B는 AP 5위·본 지표 2위였다. 수정 OKS 0.5 이상인 인스턴스에 대응된 선수의 16–34%에서 본 혼입 규칙이 한 관절 이상 검출되었다. 반대 슬롯에서 자기 관절이 검출된 경우도 포함하므로, 모두 해당 인스턴스 안의 상대 관절로 해석하지 않는다. OKS는 관절 유사도를 인스턴스별로 평균해 일부 오류가 있어도 문턱을 넘을 수 있다(Liu et al., 2024). 본 순위·혼입 결과는 수정 구현에 한정하며 공식 COCO 평가 전체로 일반화하지 않는다.','AP 통과 사례 혼입의 운영 정의·일반화 범위 한정')
rep('Table 6. OKS-based AP versus ownership-aware accuracy (rank in parentheses)', 'Table 6. Modified lower-body OKS/AP versus ownership-aware accuracy (rank in parentheses)','Table 6 수정 지표 명칭')
rep('| Model | AP | Accuracy | Opponent joint in OKS ≥0.5 passes |','| Model | Modified AP | Accuracy | Swap-labelled athletes among modified OKS ≥0.5 passes |','Table 6 열 제목의 판정 단위 수정')
text=text.replace('| Scorable joints |','| Scored joints |').replace('| Modified AP |','| Mod. AP |')
rep('정답을 낮춘 것은 관절 단위의', '낮은 정확도와 관련된 요인은 관절 단위의','회귀에서 원인·인과 표현 완화')
rep('가림 순서, 표준 지표와의 순위 차이','가림별 정확도 순서, 수정 OKS/AP와의 순위 차이','민감도 분석의 주장 범위 일치')
para('주 모델이 틀린 관절의 55%',
     '주 모델이 틀린 관절의 55%(369/667)는 상대 혼입으로 분류되었다. 위치만 따지면 0.750이지만 소유권까지 요구하면 0.622다. 수정 OKS/AP와 본 지표의 순위·오류 검출도 달랐다. 정답 기반 재선택은 개선 가능성을 보이지만 실제 신원 연결의 정확성을 보장하지 않는다. 따라서 선수 연결과 관절 단위 소유권 추정을 구분해 검증해야 한다. 큰 모델에서도 혼입률이 비슷한 경향이었으나, 크기 변경에 따른 혼입률 차이의 95% 구간은 모두 0을 포함해 동등성을 입증한 것은 아니다.','개선 우선순위·큰 모델 동등성의 과도한 추론 완화')
rep('### 5.2 다리 얽힘의 효과는 프레임에서 나타난다','### 5.2 다리 얽힘과 프레임 단위 오류의 관련성','탐색 분석 제목의 인과 표현 완화')
rep('따라서 다리 얽힘의 어려움은 장면 범주보다 상대 가림을 자주 만들고 그때 소유권 오류가 늘어나는 경로로 이해하는 것이 자료와 더 잘 맞는다.', '이 결과는 상대 가림·겹침과 오류의 관련성을 시사하지만 표본이 작은 사후 분석으로 매개 경로나 인과를 확정하지 않는다.','가림을 통한 인과 경로 단정 제거')
para('상대 혼입을 줄이려는 후속 실험 가운데',
     '후속 실험에서 모의 클릭의 시작 마스크 보정은 개발 자료의 기준을 충족했으나 새 경기의 실제 사용자 시험에서는 감소가 확인되지 않았다(Table 7). 각 실험의 규칙과 합격 기준은 채점 전에 고정하였다. 개발 자료 탐색과 방법을 고정한 뒤 처음 실시한 외부·독립 시험을 구분한다. G71–G80은 최초 시험 때 독립 자료였지만 재사용한 뒤에는 개발 자료이며, G81–G88은 실제 사용자 확인에 처음 사용한 8그룹이다.','후속 실험의 개발·독립 역할을 시점별로 구분')
rep('Live tracking jumps to a third person 34 → 13','Live third-person jump rate 34% → 13%','Table 7의 비율 단위 누락 수정')
rep('셋째, 실제 사용자 클릭과 새 경기 8그룹의 눈가림 판정에서는 상대 혼입이 줄지 않았다', '셋째, 실제 사용자 클릭과 새 경기 8그룹의 눈가림 판정에서는 상대 혼입 감소가 확인되지 않았다','음성 결과를 효과 없음 확정으로 오해하지 않도록 수정')
rep('사용자는 선수당 평균 3.6회 클릭했고,', '입력 도구의 화면 배율 좌표 변환·계산 중 입력 문제는 수정됐으나 기존 입력에 미친 영향은 완전히 확인하지 못했다. 따라서 방법과 도구·입력 절차의 효과를 분리할 수 없다. 사용자는 선수당 평균 3.6회 클릭했고,','실사용 도구 문제와 영향 미확인 보고')
rep('선별 단계의 키프레임 확인에는 AI 보조자를 썼다.', '선별 단계의 키프레임 확인에는 AI 보조자를 썼다. 채널·세션을 재표집 단위로 삼았으나 선수 중복 등에 따른 그룹 간 잔여 상관을 배제하지 못한다. 수정 OKS/AP는 공식 평가와 동등성 검증을 하지 않았고, 실사용 시험은 입력 도구 문제의 영향을 분리하지 못했다.','누락된 재표집·수정 평가·입력 도구 한계 보완')
para('단일 카메라 BJJ 영상에서 기성 2D',
     '단일 카메라 BJJ 영상에서 주 파이프라인이 낸 하체 관절은 판정 관절의 62.2%가 올바른 선수의 올바른 위치에 놓였다. 가장 빈번한 오류 분류는 상대 혼입이었고 상대 가림에서 그 비율이 가장 높았으나, 자기 가림 대비 차이는 불확실했다. 정답 기반 일대일 재선택은 혼입을 369→100개로 줄였지만 잔여 오류의 원인을 완전히 분리하지는 못했다. 관절 점수만으로 혼입을 충분히 걸러내지 못했고 상대 관절을 사용한 2D 무릎각 오차가 컸다. 수정 OKS/AP와 소유권 지표는 다른 순위를 보였으며, 주 비교 7개 모델의 순위 차이 등은 30개 설정에서 유지되었다.','결론을 주 모델·수정 지표·통계적 불확실성 범위에 맞춤')
rep('그 효과는 실제 사용자 시험에서 재현되지 않았다','그 감소는 실제 사용자 시험에서 확인되지 않았다','확증적 재현 실패 표현 한정') if '그 효과는 실제 사용자 시험에서 재현되지 않았다' in text else None
rep('<p class="ref">Cuevas Velasquez,', '<p class="ref">COCO API(2015) "Python keypoint evaluation: cocoeval.py", https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py, (2026.11.14.).</p>\n<p class="ref">Cuevas Velasquez,','공식 평가 코드 참고문헌 추가')
rep('Proc. ICML, PMLR 235.</p>', 'Proc. ICML, PMLR 235, 16530-16547.</p>','Gu et al. 참고문헌 쪽수 보완')
for _,rel in re.findall(r'!\[([^\]]*)\]\(([^)]+)\)',text):
    src=(SOURCE.parent/rel).resolve();assert src.exists();shutil.copy2(src,ASSETS/src.name)
    text=text.replace(f']({rel})',f']({ASSETS.name}/{src.name})')
# Draw new scientific schematics at legible one-column scale.
fontpath='C:/Windows/Fonts/arial.ttf';boldpath='C:/Windows/Fonts/arialbd.ttf'
def font(n,b=False):return ImageFont.truetype(boldpath if b else fontpath,n)
def flow():
    im=Image.new('RGB',(900,1200),'white');d=ImageDraw.Draw(im)
    rows=[('Collection','116 searches; 4,326 unique videos'),('License check','409 CC / 525 checked; 85 files, 55 channels'),('Segment selection','371 candidates; 25 groups x 10 frames'),('Annotation','159 + 15 + 60 = 234 frames; 38 groups'),('Quality checks','336 boxes redrawn; 35 frames double-rated'),('Frozen-model evaluation','7 models; 1,764 scorable joints')]
    for j,(title,body) in enumerate(rows):
        y=15+j*198;d.rounded_rectangle((10,y,890,y+170),radius=15,fill='#edf2f8',outline='#42566f',width=3)
        d.text((450,y+45),title,font=font(43,True),anchor='mm',fill='#111')
        f=font(35)
        while d.textlength(body,font=f)>850:f=font(f.size-1)
        d.text((450,y+116),body,font=f,anchor='mm',fill='#111')
        if j<5:d.line((450,y+174,450,y+195),fill='#555',width=4);d.polygon([(440,y+185),(460,y+185),(450,y+197)],fill='#555')
    im.save(ASSETS/'fig_flow_reviewed.png')
def diagnostics():
    im=Image.new('RGB',(900,930),'white');d=ImageDraw.Draw(im)
    cards=[('GT body boxes','Missing joints: 51 -> 0','Accuracy: 0.622 -> 0.695','#4c78a8'),('GT one-to-one re-selection','Swap labels: 369 -> 100','Accuracy: 0.622 -> 0.750','#d85858'),('Residual swap labels','100 labels; 11 unlinked instances','Causes not fully separated','#d88018')]
    for j,(title,line1,line2,color) in enumerate(cards):
        y=12+j*305;d.rounded_rectangle((12,y,888,y+286),radius=15,outline=color,width=4,fill='white')
        d.rectangle((15,y+3,885,y+90),fill=color)
        d.text((450,y+45),title,font=font(39,True),anchor='mm',fill='white')
        d.text((450,y+155),line1,font=font(36),anchor='mm',fill='#111')
        d.text((450,y+229),line2,font=font(36),anchor='mm',fill='#111')
    im.save(ASSETS/'fig_diagnostics_reviewed.png')
flow();diagnostics()
text=text.replace('fig_flow.png','fig_flow_reviewed.png').replace('fig_stages_v.png','fig_diagnostics_reviewed.png')
for old in ['fig_flow.png','fig_stages_v.png']:(ASSETS/old).unlink(missing_ok=True)
changes+=['Fig. 1을 1단 폭에서 읽을 수 있는 수집·평가 요약 도식으로 재작성','신명조·중고딕 HFT, 본문 9pt·자간 2%·비율 145%로 재편집(별도 한글 파일)']
(OUT/(NAME+'.md')).write_text(text,encoding='utf-8')
(OUT/'changes.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile=SOURCE.name,tofile=NAME+'.md')),encoding='utf-8')
(OUT/'검토_수정내역.md').write_text('v7 검토 및 수정 내역 — 2026-11-14\n\n'+'\n'.join(f'{i}. {c}' for i,c in enumerate(changes,1))+'\n\n기존 주 평가 및 AP 결과 수치는 변경하지 않았다. RQ2 직접 차이와 오라클 잔여 구성은 2026-11-03 검토 때 추가한 탐색 검산을 재사용했다. 새 모델 추론·학습·공식 evaluator 대조는 수행하지 않았다.\n\n검증 출처\n- https://pubmed.ncbi.nlm.nih.gov/41549501/\n- https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py\n- https://proceedings.mlr.press/v235/gu24a.html\n- https://arxiv.org/abs/2410.20294\n',encoding='utf-8')
(OUT/'revision_manifest.json').write_text(json.dumps(dict(source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),changes=changes,figures=len(re.findall(r'^!\[',text,re.M)),references=len(re.findall(r'^<p class="ref">',text,re.M))),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(output=str(OUT),changes=len(changes)),ensure_ascii=False))
