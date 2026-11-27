% 단일 카메라 주짓수 다리 얽힘 영상에서 기성 2D 포즈 추정의 고관절·무릎·발목 위치 오류와 선수 소유권 오류: 가림 수준별 평가
% Position and athlete-ownership errors of off-the-shelf 2D pose estimation for hips, knees and ankles in single-camera Brazilian jiu-jitsu leg entanglement: an occlusion-level evaluation
% 박상현
% PARK, Sang-Hyun

## 1. 서론

브라질리언 주짓수(BJJ)의 하체 관절기는 무릎과 발목에 회전 부하를 줄 수 있어 부상 연구의 관심 대상이다(Hinz et al., 2021; Piekarski et al., 2026). 2021년 IBJJF 대회 자료의 횡단면 비교에서 힐훅 노출군의 무릎 부상은 1,000경기당 26.5건, 비노출군은 2.2건이었다(RR 12.0, 95% 신뢰구간 1.5–96.1). 성인·마스터 집단의 차이가 있어 규칙 허용만의 인과 효과로 해석하지 않는다(Piekarski et al., 2026). 노기 세계선수권의 부상 역학 연구와 수련자 설문에서도 무릎은 가장 흔한 부상 부위 가운데 하나였다(Kreiswirth et al., 2014; Moriarty et al., 2019). 이런 배경은 하체 동작을 영상으로 정량화하려는 동기가 된다.

그러나 하체 관절기의 대부분은 애시 가라미, 새들, 50/50 같은 다리 얽힘 자세에서 일어나고, 이 자세에서는 두 선수의 다리가 교차해 서로를 가린다. 영상에서 관절 각도나 속도를 계산하려면 먼저 "누구의 어느 관절이 어디에 있는가"가 맞아야 한다. 일반 포즈 추정 벤치마크는 주로 위치 정확도를 보고하고, 관절이 다른 사람에게 붙는 오류는 별도 유형으로 다룬다(Ronchi and Perona, 2017; Zhou et al., 2023). 스포츠 영상에서도 레슬링의 하지 관절 미식별(Latyshev et al., 2023), 럭비 태클에서 한 선수의 키포인트가 두 사람에 걸치는 문제(Martin et al., 2021)가 보고되었다. 2025년 스포츠 포즈 추정 체계적 고찰도 운동 복잡도와 자료·검증 조건에 따른 적용 한계를 강조하였다(Aulton et al., 2025).

본 연구는 새 모델을 제안하지 않는다. 대신 학습이나 조정 없이 쓰는 기성 2D 포즈 추정 파이프라인과 비교 모델 6종을 단일 카메라 공개 영상에 적용해, 고관절·무릎·발목 추정이 어떻게 실패하는지 평가한다. 오류는 관절 위치가 틀린 **위치 오류**와 관절이 상대 선수의 것으로 잡힌 **소유권 오류**로 나누고, 관절마다 가림 수준에 따라 비교한다. 연구 질문은 다섯 가지다. (RQ1) 보임·자기 가림·상대 가림에 따라 두 오류는 어떻게 달라지는가? (RQ2) 상대 선수에 의한 가림에서 상대 혼입이 자기 가림보다 많은가? (RQ3) 다리 얽힘 장면은 비교군보다 어려운가? (RQ4) 관절 신뢰도 점수로 틀린 관절을 걸러낼 수 있는가? (RQ5) 관절 오류는 2D 무릎 각도에 어떻게 전파되는가?

본 논문에서 **선수 연결**은 예측 인스턴스를 선수 A·B에 잇는 단계다. **상대 혼입**은 자기 슬롯의 예측이 상대 정답에 가까운 경우와 반대 슬롯의 예측이 자기 정답에 가까운 경우를 포함하는 운영 정의다. **위치 이탈**은 대응 예측이 위치 문턱 밖이며 혼입 규칙에도 해당하지 않는 오류로, 소유권이 맞음을 보장하지 않는다. **누락**은 연결·유효 관절이 없고 혼입 규칙에도 해당하지 않는 경우다. 2장은 이론적 배경을, 3장은 재료 및 방법을, 4장은 결과를, 5장은 고찰과 후속 실험·한계를 다룬다.

## 2. 이론적 배경

### 2.1 다인 포즈 추정과 겹침

다인 2D 포즈 추정은 사람을 먼저 찾고 사람마다 관절을 추정하는 하향식과, 관절을 먼저 찾고 사람으로 묶는 상향식·일단계 방식으로 나뉜다. RTMO는 일단계 실시간 다인 추정(Lu et al., 2024), RTMW는 전신 133점 추정(Jiang et al., 2024), DWPose는 증류 기반 전신 추정(Yang et al., 2023)이다. 겹친 사람 장면은 CrowdPose(Li et al., 2019)와 OCHuman(Zhang et al., 2019)에서 다뤄졌고, BUCTD는 상향식 포즈를 조건으로 하향식 추정을 해 검출 박스의 정보 병목을 줄였다(Zhou et al., 2023). OCHuman 인스턴스의 68%(COCO는 1%)가 다른 사람과 IoU 0.5를 넘게 겹친다는 보고도 있다(Khirodkar et al., 2021). 그러나 이런 벤치마크의 수치가 BJJ 성능을 대신하지는 않는다.

### 2.2 오류 진단과 소유권

Ronchi와 Perona(2017)은 다인 포즈 추정의 오류를 위치·점수·배경으로 나누었고, 다른 사람의 같은 관절 위치에 놓인 예측을 Swap으로 정의하였다. 본 연구는 이 관점을 두 선수 상황에 맞게 상대 혼입과 위치 이탈로 나누고 가림 수준별로 층화한다. 표준 지표인 OKS 기반 AP는 관절이 다른 사람에게 붙은 경우를 거리로만 간접 반영한다. 포즈 품질 예측 연구는 Swap이 섞인 포즈도 예측 OKS가 높게 나온다고 지적했다(Zhao et al., 2021). 밀착 상호작용의 다시점 3D 복원 연구는 혼자 있는 사람으로 학습한 검출기가 관절의 주인을 구분하기 어렵다고 명시했지만, 관절이 상대에게 붙은 경우를 따로 세지 않았다(Cuevas Velasquez et al., 2026). PoseTrack21(Döring et al., 2022)과 합성 자료 JTA(Fabbri et al., 2018)는 자기 가림과 다른 사람에 의한 가림을 나누어 표시했다.

### 2.3 격투기·주짓수 영상

Hudovernik와 Skočaj(2022)는 ViTPose-H를 주짓수 영상에 맞게 조정하고 두 선수의 포즈를 추적해 포지션 인식과 자동 채점을 수행하였다. 스파링 1,248프레임에서 AP는 미세조정 뒤 0.610에서 0.678로 올랐고, 포즈가 다른 사람에게 배정되는 오연결은 0.41%였다. 이 값은 좋은 포즈가 나온 프레임의 사람 단위 오연결로, 본 연구의 관절 단위 상대 혼입과는 재는 단위가 다르다. 밀착한 두 사람의 3D 자료로는 CHI3D(Fieraru et al., 2020), Hi4D(Yin et al., 2023), Harmony4D(Khirodkar et al., 2024)가 있다. Harmony4D에는 그래플링·MMA가 포함되지만, 본 연구의 BJJ 바닥 다리 얽힘 기술별·관절별 소유권 평가와는 수집 조건과 평가 목적이 다르다. 격투기 영상의 선수 검출·추적·채점(Das et al., 2026), 레슬링의 신원 유지(Tassybayev et al., 2026), 스모의 밀착 가림(Utsuro et al., 2024) 연구도 관절이 어느 선수의 것인지를 사람 정답으로 재지는 않았다. 2D 마커리스 보행 검증에서는 가려진 쪽 무릎·고관절 각도의 오차 한계가 보이는 쪽의 약 2배였다(Wade et al., 2023). 국내에서는 주짓수 수련자의 띠별 부상 조사(박재용 등, 2025), 국제유도대회 영상 분석(김태완 등, 2020), 낙상 검출에서 OpenPose가 신체 부위를 다른 작업자에게 할당하는 문제(김정수, 2024)가 보고되었지만, 그래플링 영상의 관절 소유권을 잰 논문은 찾지 못했다.

이처럼 밀착 장면의 소유권 문제는 여러 분야에서 언급되었다. 본 연구는 단일 카메라 BJJ 영상에서 관절 단위 소유권 관련 오류를 가림 유형별로 직접 정량화하는 데 초점을 둔다. 다음 장에서 이를 위한 자료와 평가 방법을 설명한다.

## 3. 재료 및 방법

### 3.1 자료 수집과 선별

YouTube에서 다리 얽힘, 하체 관절기, 스파링, 관절기가 없는 그래플링에 관한 검색을 116회 수행하였다. 고유 영상 4,326개 가운데 메타데이터를 확인한 525개 중 Creative Commons(CC) 표시 영상은 409개였고, 다운로드 시점에 CC 표시가 있는 영상만 받았다. 최종 후보는 55개 채널의 85개 파일이었다(Fig. 1).

![](paper_template_v7_revised_assets/fig_flow_reviewed.png)

Fig. 1. Data collection, annotation and evaluation flow.

신뢰구간 재표집의 단위는 원본 그룹이다. 수집 영상은 채널별로 묶고 다른 채널의 재업로드가 의심되면 같은 그룹으로 합치도록 하였다. 자동 스캔으로 두 주 인물이 8초 이상 연속으로 보이는 단일 카메라 구간 371개를 찾고, 그룹마다 자동 점수 1위 구간을 먼저 제안하였다. 키프레임 시트에서 컷·편집을 확인해 구간을 잘라내거나 다음 자동 후보로 바꾸었으며, 동작의 성공 여부로 프레임을 고르지는 않았다. 최종 25개 그룹(다리 얽힘 17, 비교군 8)에서 그룹당 균등 간격 키프레임 10장, 모두 250장을 고정하였다.

사람 주석은 250장 중 159장이 완료되었다. 여기에 공개 실전 스파링 자료 ViCoS(Hudovernik and Skočaj, 2022)(CC BY-NC-SA 4.0)의 3세션에서 5장씩 더하고, 최초 시험 당시 방법 개발에 쓰지 않았던 실전 10그룹에서 그룹당 6장을 같은 도구로 표시하였다. 최종 평가 표본은 38그룹 234장, 관절 2,808개다(Table 1). 이 중 판정 가능한 L0–L2는 1,764개이고, L0 1,346·L1 201·L2 217·L3 1,044개였다. 두 조건은 활동 유형과 복장 구성이 달라, 조건 간 차이에는 이 요인이 섞여 있다.

Table 1. Annotated sample by scene (completed frames)

| Scene | Groups | Frames | Demo / live groups | Scored joints |
| --- | ---: | ---: | --- | ---: |
| Leg entanglement | 17 | 103 | 14 / 3 | 830 |
| Comparison | 8 | 56 | 4 / 4 | 437 |
| ViCoS live sparring | 3 | 15 | 0 / 3 | 97 |
| Independent live | 10 | 60 | 0 / 10 | 400 |
| Total | 38 | 234 | 18 / 20 | 1,764 |

### 3.2 주석

주석 규약은 결과를 보기 전에 고정하였다. 모델 출력을 보여 주지 않는 전용 도구로, 프레임마다 선수 A·B, 선수별 몸 박스(보이는 몸 전체), 고관절·무릎·발목 좌우 6관절, 관절별 가림 수준, 자세를 표시하였다. 가림 유형은 L0(보임), L1(자기 가림), L2(상대 가림), L3(화면 밖·판단 불가)로 구분하며, 자기 가림과 상대 가림이 겹치면 L2로 두었다. 1차 주석자는 저자 본인(주짓수 수련 4년)이다. 1차 평가 뒤 점검에서 몸 박스의 상당수가 상체만 감싸 규약과 달랐으므로, 같은 주석자가 점·가림·자세는 그대로 두고 박스만 다시 그렸다(박스 336개 교체). 결과를 보기 전에 고른 35장(16그룹)은 주짓수 경력 6년의 2차 주석자가 1차 정답 없이 독립 표시하였다.

### 3.3 평가 모델

주 비교의 7개 모델은 공개 가중치를 그대로 쓰고 본 자료로 학습·문턱 조정을 하지 않았다. 주 모델은 RTMO-L 검출 박스에 RTMW-x를 적용한 파이프라인이다(Jiang et al., 2024; Lu et al., 2024). 같은 RTMO 박스에 DWPose-L(Yang et al., 2023), ViTPose-B(Xu et al., 2022), PMPose-S(Purkrabek and Matas, 2025)를 적용한 결과와, 자체 검출기를 쓰는 RTMO-L 자체 키포인트(Lu et al., 2024), YOLO11x-pose(Jocher and Qiu, 2024), BBoxMaskPose v2(Purkrabek et al., 2026)를 비교하였다. 모델 목록과 설정은 사람 주석 전에 고정하였다. 진단으로는 (a) 사람이 그린 몸 박스를 입력하는 경우와 (b) 정답을 기준으로 예측 인스턴스를 선수에게 일대일로 다시 고르는 경우를 보았다. 둘 다 실사용 성능이 아니라 상한을 보는 진단이다.

### 3.4 채점과 통계

거리 기준 s는 그 선수의 정답 몸 박스 대각선이고 주 문턱은 0.05·s다. 예측 인스턴스는 박스 IoU 합을 최대화하는 일대일 대응으로 선수에게 잇고, IoU가 0.1 미만인 쌍은 허용하지 않는다. 각 관절 종류 안에서 좌우는 거리 합을 최소화해 짝짓는다. L3·판단 불가를 제외한 뒤 정답, 상대 혼입, 누락, 위치 이탈 순으로 판정한다. 혼입은 자기 슬롯의 예측이 상대의 같은 종류 정답 관절 0.05·s 이내이거나, 반대 슬롯의 점수 0.3 이상 예측이 자기 정답 관절 0.05·s 이내인 경우다. 따라서 자기 예측이 없어도 혼입으로 분류될 수 있다. 주 지표는 판정 관절 1,764개에 대한 소유권+위치 정확도다. 신뢰구간은 원본 그룹 단위 bootstrap 2,000회로 구했다(Maier-Hein et al., 2018; Miller, 2024). 무릎 각도는 고관절–무릎–발목의 2D 투영각 오차로 재고 해부학적 굴곡각이나 부하로 해석하지 않는다.

정답 기반 일대일 재선택은 두 선수에게 서로 다른 예측 인스턴스 또는 연결 없음을 허용하고, 정답 수 최대·혼입 수 최소·연결 수 최대 순으로 고른다. 정답 좌표를 쓰는 진단이며 실사용 신원 연결을 보증하지 않는다.

사후 보조 분석인 수정 COCO형 OKS/AP는 하체 6점과 정답 몸 박스 면적을 쓰며, 점수 0.3 미만 관절의 기여는 0으로 둔다. 검출 점수(없으면 하체 관절 점수 평균) 순으로 대응하고, OKS 0.50–0.95의 101점 보간 AP를 계산한다. 두 선수 박스 모두와 IoU가 0.1 미만인 배경 예측은 제외한다. 공식 COCO API는 같은 관절별 점수 문턱을 적용하지 않으므로 본 수치는 공식 keypoint AP와 동등하지 않으며, 공식 도구와의 수치 대조도 수행하지 않았다(COCO API, 2015).

## 4. 결과

### 4.1 모델별 정확도

모든 모델에서 위치는 맞지만 다른 선수에게 붙은 관절이 상당수였다(Table 2). 위치만 본 정확도가 소유권까지 본 정확도보다 0.10–0.18 높았다. 주 모델의 정확도는 0.622로 7개 모델 중 가장 높았고, 같은 그룹끼리 짝지은 비교에서 6개 모델과의 차이는 모두 95% 구간이 0을 포함하지 않았다. 겹침에 특화된 PMPose-S와 BMPv2는 주 모델보다 상대 혼입이 많았다(423·407 대 369). 그룹마다 같은 가중치를 준 주 모델의 평균은 0.590이었다.

Table 2. Ownership-aware accuracy and error counts by model (@0.05·s, 1,764 scorable joints, 38 groups)

| Model | Accuracy (95% CI) | Swap | Drift | Miss. |
| --- | --- | ---: | ---: | ---: |
| RTMO→RTMW (main) | **0.622** (0.547–0.694) | 369 | 247 | 51 |
| RTMO→ViTPose-B | 0.562 (0.496–0.629) | 405 | 248 | 120 |
| RTMO→PMPose-S | 0.560 (0.487–0.631) | 423 | 248 | 106 |
| BBoxMaskPose v2 | 0.519 (0.449–0.587) | 407 | 153 | 289 |
| RTMO-L own keypoints | 0.517 (0.438–0.589) | 355 | 424 | 73 |
| RTMO→DWPose-L | 0.419 (0.341–0.497) | 337 | 390 | 298 |
| YOLO11x-pose | 0.349 (0.280–0.423) | 300 | 687 | 161 |

사후 비교로 같은 계열의 더 큰 공개 모델을 추가했을 때, 위치 이탈은 줄었지만(ViTPose-B 0.141 → ViTPose++-H 0.091) 상대 혼입 비율은 6개 모델 모두 0.21–0.24에 머물렀다. ViTPose++-H(Xu et al., 2024)는 RTMW보다 정확도가 높았지만(0.651 대 0.622), 이는 이미 본 자료에서 고른 사후 비교다.

### 4.2 가림 수준별 오류

보임·자기 가림·상대 가림 순으로 정확도가 낮아졌고(Table 3, Fig. 2), 이 순서는 7개 모델에서 같았다. 혼입률은 L2 30%, L1 21%, L0 19%였고 위치 이탈은 L1 21%·L2 24%였다. 다만 L1·L2는 가림 주체가 다른 유형으로 심도의 서열이 아니다. 기존 저장 예측을 검토하며 추가한 탐색 분석에서 38그룹을 짝지어 재표집한 L2−L1 혼입률 차이는 +9.5%p(95% 구간 −3.5~+23.5%p)로 0을 포함하였다(percentile bootstrap 2,000회, 시드 1103). L2−L0는 +11.0%p(+3.5~+20.5%p)였다. 따라서 RQ2의 자기 가림 대비 차이는 확정하지 못했으며, 이 추가 검산은 사전 고정 분석과 구분한다.

Table 3. Results of the main model by occlusion level (@0.05·s; share of scorable joints in parentheses)

| Occlusion | Joints | Accuracy (95% CI) | Swap | Drift |
| --- | ---: | --- | ---: | ---: |
| L0 visible | 1,346 | 0.664 (0.584–0.741) | 261 (19%) | 153 (11%) |
| L1 self | 201 | 0.547 (0.432–0.656) | 42 (21%) | 42 (21%) |
| L2 opponent | 217 | 0.429 (0.322–0.528) | 66 (30%) | 52 (24%) |

![](paper_template_v7_revised_assets/fig7_occlusion_outcomes.png)

Fig. 2. Outcome types of the main model by occlusion level.

### 4.3 장면과 활동 유형

다리 얽힘 장면(그룹)이 비교군보다 어렵다는 가설(RQ3)은 지지되지 않았다(0.663 대 0.643, 구간 겹침). 조건보다 활동 유형의 차이가 더 컸다. 비교군 안에서 시연은 0.748, 실전은 0.497이었고, ViCoS 실전 스파링은 0.320으로 가장 낮았다. 독립 실전 10그룹은 0.588이었다. 다리 얽힘 그룹은 대부분 시연이므로(14/17) 조건 비교에는 활동 유형의 효과가 섞여 있다.

그러나 다리 얽힘은 상대 가림을 더 자주 만든다. 판정 관절 중 L2 비율은 다리 얽힘 18.3%, 비교군 6.9%로 약 2.6배였다. 장면을 그룹이 아니라 프레임 자세 라벨로 나누면, 실전·다리 얽힘 프레임이 가장 낮았다(정확도 0.450, 상대 혼입 33.6%, 관절 140개). 시연과 실전 모두에서 다리 얽힘 프레임이 얽힘 아닌 프레임보다 낮았다(시연 0.667 대 0.750, 실전 0.450 대 0.549).

### 4.4 정답 정보를 이용한 진단

정답 정보를 이용한 별도 진단에서 개선 여지가 보였다(Table 4, Fig. 3). 정답 몸 박스 입력은 누락을 51→0개로 줄이고 정확도를 0.073 높였으나 혼입은 312개였다. 정답 기반 일대일 재선택은 혼입을 369→100개로 줄였고 A/B 교환만 허용하면 163개였다. 검토 중 잔여 100건의 판정 근거를 확인하니 자기 예측의 상대 정답 근접만 55건, 반대 슬롯 예측의 자기 정답 근접만 35건, 두 근거 모두 10건이었다. 이 중 11건은 자기 인스턴스 자체가 연결되지 않았다. 따라서 잔여 100건을 모두 올바른 사람 예측 안의 다리 섞임으로 해석할 수 없다. 정답 몸 박스와 재선택은 서로 다른 진단이며 오류 원인의 완전한 분해가 아니다.

Table 4. Automatic linking versus diagnostic ground-truth (GT) inputs (main model, @0.05·s)

| Setting | Accuracy (95% CI) | Swap | Drift | Miss. |
| --- | --- | ---: | ---: | ---: |
| Automatic (RTMO, IoU) | 0.622 (0.547–0.694) | 369 | 247 | 51 |
| GT body boxes | 0.695 (0.635–0.751) | 312 | 226 | 0 |
| GT one-to-one re-selection | 0.750 (0.693–0.806) | 100 | 281 | 60 |
| GT boxes and linking | 0.719 | 276 | 220 | 0 |

![](paper_template_v7_revised_assets/fig_diagnostics_reviewed.png)

Fig. 3. Separate ground-truth diagnostics and residual swap labels; these are not a complete causal decomposition.

Fig. 4는 상대 혼입이 가장 많았던 프레임이다. 두 선수 몸 박스가 크게 겹친 상태에서, 한 선수에 연결된 예측의 다리 관절이 상대 선수의 다리 위에 놓였다.

![](paper_template_v7_revised_assets/fig9_failure_example.png)

Fig. 4. Representative failure frame with ten opponent-swapped joints (circles: ground truth, red A and blue B; crosses and lines: RTMW joints linked to each athlete; yellow: opponent swap; video by LockerRoom India, CC BY).

### 4.5 무릎 각도와 신뢰도 점수

무릎 각도 오차는 상대 관절을 사용한 경우 더 컸다(Table 5). 주 모델에서 상대 관절이 하나라도 쓰인 각도(26.3%)의 오차 중앙값은 41.9°로, 자기 관절만 쓴 경우(6.9°)의 5배가 넘었다. 가장 심한 가림이 L2인 각도에서는 상대 관절 사용이 41.7%였다. 두 주석자의 무릎각 차이는 중앙값 3.2°였다.

Table 5. Projected 2D knee angle (hip–knee–ankle; 369 athlete-sides with all three ground-truth points)

| Model | Median error | Opponent joint used | L2 median error |
| --- | ---: | ---: | ---: |
| RTMW (main) | 9.7° | 26.3% | 24.7° |
| PMPose-S | 11.1° | 28.6% | 19.3° |
| ViTPose-B | 11.0° | 32.3% | 24.4° |
| BMPv2 | 8.9° | 25.1% | 27.2° |
| RTMO-L | 13.0° | 25.4% | 28.1° |
| DWPose-L | 15.8° | 36.5% | 22.9° |
| YOLO11x | 23.8° | 32.4% | 29.6° |

신뢰도 점수로는 상대 혼입을 거의 걸러내지 못했다(RQ4). 주 모델의 관절 점수는 정답 여부를 AUROC 0.743으로 구분했지만, 상대 혼입 여부는 0.619로 거의 구분하지 못했다. 점수가 0.8 이상인 예측에서도 상대 혼입은 19.6%였다. 점수 상위 20%만 남기면 정확도는 0.856으로 올랐지만, 남은 관절 중 상대 혼입은 10.8%로만 줄었다(Fig. 5). AUROC는 판별력을 평가하며 확률 보정 자체를 검증하지 않는다. 확률 보정의 문제를 다룬 선행 연구(Gu et al., 2024)와는 평가 대상을 구분한다.

![](paper_template_v7_revised_assets/fig8_confidence_curve.png)

Fig. 5. Accuracy and opponent-swap rate of the joints kept by score (RTMW).

### 4.6 정답의 신뢰도와 외부 자료

2차 주석자 비교에서 좌표는 두 주석자가 모두 점을 남긴 244쌍 중 233쌍(0.05·s 이내 95.5%)이 일치했고, 1차 점 264개 중 20개는 2차 좌표가 없었다. 소유권 일치는 98.5%였다. 모델 평가와 표본·분모가 달라 직접 우열 비교는 제한되지만 불일치는 모델 오류보다 적었다. 가림 유형 판단의 κ는 0.69, 고관절은 0.56이었다. Harmony4D(Khirodkar et al., 2024)의 그래플링 16·MMA 9 시퀀스에서는 모든 모델이 그래플링(0.74–0.80)에서 MMA(0.87–0.92)보다 낮았다. 다만 3D 인체 맞춤 결과를 투영한 의사 정답이며, 본 자료와 정답 정의·촬영 조건이 다르다.

### 4.7 수정 OKS/AP와의 차이

같은 저장 예측을 수정 OKS/AP로 채점하면 모델 순위가 달랐다(Table 6). 1위만 같았고 ViTPose-B는 AP 5위·본 지표 2위였다. 수정 OKS 0.5 이상인 인스턴스에 대응된 선수의 16–34%에서 본 혼입 규칙이 한 관절 이상 검출되었다. 반대 슬롯에서 자기 관절이 검출된 경우도 포함하므로, 모두 해당 인스턴스 안의 상대 관절로 해석하지 않는다. OKS는 관절 유사도를 인스턴스별로 평균해 일부 오류가 있어도 문턱을 넘을 수 있다(Liu et al., 2024). 본 순위·혼입 결과는 수정 구현에 한정하며 공식 COCO 평가 전체로 일반화하지 않는다.

Table 6. Modified lower-body OKS/AP versus ownership-aware accuracy (rank in parentheses)

| Model | Mod. AP | Accuracy | Swap-labelled athletes among modified OKS ≥0.5 passes |
| --- | --- | --- | ---: |
| RTMW | 0.555 (1) | 0.622 (1) | 21.2% |
| ViTPose-B | 0.408 (5) | 0.562 (2) | 32.9% |
| PMPose-S | 0.448 (4) | 0.560 (3) | 29.5% |
| RTMO-L | 0.483 (3) | 0.517 (5) | 25.9% |
| BMPv2 | 0.488 (2) | 0.519 (4) | 15.9% |
| DWPose-L | 0.278 (7) | 0.419 (6) | 31.8% |
| YOLO11x | 0.333 (6) | 0.349 (7) | 33.8% |

### 4.8 오류 요인

여러 요인을 함께 넣은 탐색적 로지스틱 회귀에서 장면(그룹) 효과는 보이지 않았다(Fig. 6). 낮은 정확도와 관련된 요인은 관절 단위의 상대 가림(오즈비 0.32), 자기 가림(0.50), 두 선수 박스 겹침(1 SD당 0.55)이었다. 상대 혼입은 상대 가림(1.70배)과 겹침(2.13배)에서 늘었다. 프레임 자세를 더하면 다리가 실제로 얽힌 프레임에서 상대 혼입 오즈가 2.75배(1.51–6.83)였다. 이 분석은 결과를 본 뒤 계획한 탐색이며 인과를 보이지 않는다.

![](paper_template_v7_revised_assets/fig9_forest_v.png)

Fig. 6. Factors of RTMW joint outcomes from exploratory logistic regression (red: interval excludes 1).

관절 신뢰도 문턱, 선수 연결 규칙, 위치 기준을 바꾼 30개 설정에서도 소유권이 병목이라는 점, 가림별 정확도 순서, 수정 OKS/AP와의 순위 차이, 무릎각 결론은 모두 유지되었다. 그렇다면 이 소유권 오류를 실제로 줄일 수 있는가? 다음 장에서 결과의 의미와 함께 후속 실험을 정리한다.

## 5. 고찰

### 5.1 병목은 위치보다 소유권이다

주 모델이 틀린 관절의 55%(369/667)는 상대 혼입으로 분류되었다. 위치만 따지면 0.750이지만 소유권까지 요구하면 0.622다. 수정 OKS/AP와 본 지표의 순위·오류 검출도 달랐다. 정답 기반 재선택은 개선 가능성을 보이지만 실제 신원 연결의 정확성을 보장하지 않는다. 따라서 선수 연결과 관절 단위 소유권 추정을 구분해 검증해야 한다. 큰 모델에서도 혼입률이 비슷한 경향이었으나, 크기 변경에 따른 혼입률 차이의 95% 구간은 모두 0을 포함해 동등성을 입증한 것은 아니다.

### 5.2 다리 얽힘과 프레임 단위 오류의 관련성

장면 단위의 가설은 지지되지 않았지만, 다리가 실제로 얽힌 프레임과 그때 생기는 상대 가림·겹침은 오류와 관련되었다. 다리 얽힘 그룹이 대부분 느린 시연이고 선수가 크게 찍혀, 그 불리함을 가린 것으로 보인다. 이 결과는 상대 가림·겹침과 오류의 관련성을 시사하지만 표본이 작은 사후 분석으로 매개 경로나 인과를 확정하지 않는다. 운동학 측면에서는 상대 관절이 섞인 무릎각의 오차가 40°를 넘었고 점수로 걸러지지 않았으므로, 단일 카메라 2D로 하체 각도를 계산할 때는 상대 가림 구간을 보류하거나 소유권을 따로 확인해야 한다.

### 5.3 후속 실험

후속 실험에서 모의 클릭의 시작 마스크 보정은 개발 자료의 기준을 충족했으나 새 경기의 실제 사용자 시험에서는 감소가 확인되지 않았다(Table 7). 각 실험의 규칙과 합격 기준은 채점 전에 고정하였다. 개발 자료 탐색과 방법을 고정한 뒤 처음 실시한 외부·독립 시험을 구분한다. G71–G80은 최초 시험 때 독립 자료였지만 재사용한 뒤에는 개발 자료이며, G81–G88은 실제 사용자 확인에 처음 사용한 8그룹이다.

Table 7. Summary of follow-up experiments

| Approach | Main result | Verdict |
| --- | --- | --- |
| Video tracking + leg reassignment | Development swaps 208 → 104; independent live accuracy 0.575 → 0.345 | Not confirmed in independent test |
| Masking the opponent | Development swaps 208 → 108; independent live accuracy 0.575 → 0.469 | Not confirmed in independent test |
| Video-based swap warning | Development AUROC 0.840; independent live 0.530 (score 0.660) | Failed independent test |
| Mask tracking → mask-conditioned pose | Live third-person jump rate 34% → 13% | Not a candidate |
| Better first-frame assignment | Live accuracy 0.618; cross-validated accuracy change −0.079 | Not a candidate |
| Start-mask correction, simulated clicks | Swap rate 0.153 → 0.097; accuracy 0.636 → 0.692 | Passed on development data |
| Automatic start and clicks | Accuracy 0.387 | Failed |
| Training with pasted opponent legs | Swap rate 0.230 → 0.217; missing 120 → 172 | Failed |
| Real-use check, human clicks on new matches | Judged swap rate 0.320 → 0.348 | Failed |
| Joint-specified input, simulated clicks | Unclicked-joint swap 0.183 → 0.129; accuracy 0.510 → 0.482 | Failed |

세 가지를 배웠다. 첫째, 추적과 마스크 방법은 개발 자료에서 유망했지만 독립 실전 시험에서 개선이 확인되지 않았다. 둘째, 정답 점으로 흉내 낸 시작 마스크 보정은 상대 혼입을 줄였지만, 시작을 자동으로 정하면 정확도가 크게 떨어졌다. 셋째, 실제 사용자 클릭과 새 경기 8그룹의 눈가림 판정에서는 상대 혼입 감소가 확인되지 않았다(차이 +0.029, 95% 구간 −0.003–+0.058). 입력 도구의 화면 배율 좌표 변환·계산 중 입력 문제는 수정됐으나 기존 입력에 미친 영향은 완전히 확인하지 못했다. 따라서 방법과 도구·입력 절차의 효과를 분리할 수 없다. 사용자는 선수당 평균 3.6회 클릭했고, 16개 선수 시작 중 8개에 실패 표시가 붙었다. 이 판정형 혼입률은 모의 클릭의 좌표 채점 수치와 직접 비교할 수 없고, 8그룹이라 작은 효과를 가려낼 힘이 약하다. 학습으로 상대 다리를 무시하게 하는 시도와 관절을 지정하는 입력은 상대 혼입을 일부 줄였지만, 정답이 늘지 않고 누락이나 위치 이탈이 늘어 기준을 통과하지 못했다.

### 5.4 한계

첫째, 평가 정답은 1차 주석자 한 명이 만들었고, 일치도는 2차 주석자 1명의 35장으로만 측정했다. 독립 실전 15장의 2차 검토는 완료하지 못해 일치도에 넣지 않았다. 둘째, 계획한 250장 중 159장만 주석되었고, 실전 다리 얽힘 관절은 140개뿐이다. 셋째, 다리 얽힘 그룹은 주로 시연·노기, 비교군은 실전·기 비중이 커서 조건 간 차이에 활동 유형과 복장이 섞여 있다. 넷째, CC 영상만 써서 엘리트 경기와 힐훅 장면이 없다. 다섯째, 단안 2D 좌표만 평가했으므로 3D 굴곡각·부하·부상 위험은 추정하지 않는다. 여섯째, 원인 분석과 큰 모델 비교는 결과를 본 뒤의 사후 분석이다. 일곱째, 실사용 확인 실험은 새 경기 8그룹뿐이고 클릭과 판정을 모두 저자 1인이 했으며, 이 8그룹은 결과를 보았으므로 최종 시험 자료로 다시 쓸 수 없다. 선별 단계의 키프레임 확인에는 AI 보조자를 썼다. 채널·세션을 재표집 단위로 삼았으나 선수 중복 등에 따른 그룹 간 잔여 상관을 배제하지 못한다. 수정 OKS/AP는 공식 평가와 동등성 검증을 하지 않았고, 실사용 시험은 입력 도구 문제의 영향을 분리하지 못했다.

## 6. 결론

단일 카메라 BJJ 영상에서 주 파이프라인이 낸 하체 관절은 판정 관절의 62.2%가 올바른 선수의 올바른 위치에 놓였다. 가장 빈번한 오류 분류는 상대 혼입이었고 상대 가림에서 그 비율이 가장 높았으나, 자기 가림 대비 차이는 불확실했다. 정답 기반 일대일 재선택은 혼입을 369→100개로 줄였지만 잔여 오류의 원인을 완전히 분리하지는 못했다. 관절 점수만으로 혼입을 충분히 걸러내지 못했고 상대 관절을 사용한 2D 무릎각 오차가 컸다. 수정 OKS/AP와 소유권 지표는 다른 순위를 보였으며, 주 비교 7개 모델의 순위 차이 등은 30개 설정에서 유지되었다.

따라서 두 선수 장면의 하체 운동학 분석에는 위치 정확도와 별도로 선수 소유권 검증이 필요하다. 후속 실험에서 모의 클릭의 시작 마스크 보정은 개발 자료에서 상대 혼입을 줄였지만, 실제 사용자 클릭과 새 경기에서는 확인되지 않았다. 향후에는 실전 다리 얽힘 자료와 주석자를 늘리고, 남은 혼입이 몰려 있는 무릎·발목의 관절 단위 소유권 판단을 다뤄야 한다. 본 결과는 한 명이 만든 정답에 기반한 탐색적 2D 평가이며, 부상 위험이나 관절 부하를 추정하지 않는다.

연구윤리와 자료 이용: 다운로드 시점에 CC 표시가 있는 공개 영상과 공개 연구 자료(ViCoS, CC BY-NC-SA 4.0)만 사용하였고, 지도교수 확인 결과 별도 연구윤리 심의 대상이 아니다. 미성년자가 보이는 영상은 제외하고 원본 영상은 배포하지 않는다(Legewie and Nassauer, 2018).

## 7. 참고문헌

<p class="ref">김정수(2024) 딥러닝 자세 추정 모델을 이용한 지하공동구 다중 작업자 낙상 검출 모델 비교, 한국재난정보학회 논문집, 20(2), 302-314.</p>
<p class="ref">김태완, 배상일, 이태현, 김영훈, 김성연(2020) 2017-2019 국제유도대회 영상분석을 통한 국내 유도선수의 경기력 향상방안연구, 한국스포츠학회지, 18(4), 1009-1016.</p>
<p class="ref">박재용, 이정우, 송영주(2025) 브라질리언 주짓수 수련자의 벨트 레벨에 따른 상해, 회복 및 예방 행동 분석, Journal of Sport and Dance Science, 5(2), 103-111.</p>
<p class="ref">Aulton, C.; Wakili, L.; Strafford, B.W.; Davids, K.; Chiu, C.-Y. (2025) The application of deep learning human pose estimation in sport: a systematic review, Sports Med. Open, 11, 155.</p>
<p class="ref">COCO API(2015) "Python keypoint evaluation: cocoeval.py", https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py, (2026.11.14.).</p>
<p class="ref">Cuevas Velasquez, H.; Yiannakidis, A.; Shin, S.; Becherini, G.; Höschle, M.; Tesch, J.; Obersat, T.; Alexiadis, T.; Halilaj, E.; Black, M.J. (2026) MAMMA: markerless accurate multi-person motion acquisition, Proc. CVPR, 7175-7186.</p>
<p class="ref">Das, S.; Gogi, V.J.; Shah, A. (2026) Validity of a computer vision-based framework for the detection, tracking, and scoring of fighters in combat sports, ISICVA 2025, LNNS, Springer, 190-201.</p>
<p class="ref">Döring, A.; Chen, D.; Zhang, S.; Schiele, B.; Gall, J. (2022) PoseTrack21: a dataset for person search, multi-object tracking and multi-person pose tracking, Proc. CVPR, 20963-20972.</p>
<p class="ref">Fabbri, M.; Lanzi, F.; Calderara, S.; Palazzi, A.; Vezzani, R.; Cucchiara, R. (2018) Learning to detect and track visible and occluded body joints in a virtual world, Proc. ECCV.</p>
<p class="ref">Fieraru, M.; Zanfir, M.; Oneata, E.; Popa, A.-I.; Olaru, V.; Sminchisescu, C. (2020) Three-dimensional reconstruction of human interactions, Proc. CVPR, 7214-7223.</p>
<p class="ref">Gu, K.; Chen, R.; Yu, X.; Yao, A. (2024) On the calibration of human pose estimation, Proc. ICML, PMLR 235, 16530-16547.</p>
<p class="ref">Hinz, M.; Kleim, B.D.; Berthold, D.P.; Geyer, S.; Lambert, C.; Imhoff, A.B.; Mehl, J. (2021) Injury patterns, risk factors, and return to sport in Brazilian jiu jitsu: a cross-sectional survey of 1140 athletes, Orthop. J. Sports Med., 9(12), 23259671211062568.</p>
<p class="ref">Hudovernik, V.; Skočaj, D. (2022) Video-based detection of combat positions and automatic scoring in jiu-jitsu, Proc. 5th Int. ACM Workshop on Multimedia Content Analysis in Sports (MMSports '22).</p>
<p class="ref">Jiang, T.; Xie, X.; Li, Y. (2024) RTMW: real-time multi-person 2D and 3D whole-body pose estimation, arXiv:2407.08634.</p>
<p class="ref">Jocher, G.; Qiu, J. (2024) Ultralytics YOLO11 [software], version 11.0.0, https://github.com/ultralytics/ultralytics, (2026.09.11.).</p>
<p class="ref">Khirodkar, R.; Chari, V.; Agrawal, A.; Tyagi, A. (2021) Multi-instance pose networks: rethinking top-down pose estimation, Proc. ICCV, 3122-3131.</p>
<p class="ref">Khirodkar, R.; Song, J.-T.; Cao, J.; Luo, Z.; Kitani, K. (2024) Harmony4D: a video dataset for in-the-wild close human interactions, NeurIPS Datasets and Benchmarks Track, 107270-107285.</p>
<p class="ref">Kreiswirth, E.M.; Myer, G.D.; Rauh, M.J. (2014) Incidence of injury among male Brazilian jiujitsu fighters at the World Jiu-Jitsu No-Gi Championship 2009, J. Athl. Train., 49(1), 89-94.</p>
<p class="ref">Latyshev, M.V.; Rybak, L.O.; Shtanahei, D.V.; Volskyi, D.S.; Omelchuk, M.K. (2023) Modern technologies for determining body links of wrestlers, Martial Arts, 4(30), 49-58.</p>
<p class="ref">Legewie, N.; Nassauer, A. (2018) YouTube, Google, Facebook: 21st century online video research and research ethics, Forum Qualitative Social Research, 19(3), Art. 32.</p>
<p class="ref">Li, J.; Wang, C.; Zhu, H.; Mao, Y.; Fang, H.-S.; Lu, C. (2019) CrowdPose: efficient crowded scenes pose estimation and a new benchmark, Proc. CVPR, 10863-10872.</p>
<p class="ref">Liu, W.; Tan, J.; Lan, G.; Li, A.; Li, D.; Zhao, L.; Yuan, X.; Dong, N. (2024) Benchmarking fish dataset and evaluation metric in keypoint detection, arXiv:2405.12476.</p>
<p class="ref">Lu, P.; Jiang, T.; Li, Y.; Li, X.; Chen, K.; Yang, W. (2024) RTMO: towards high-performance one-stage real-time multi-person pose estimation, Proc. CVPR, 1491-1500.</p>
<p class="ref">Maier-Hein, L.; Eisenmann, M.; Reinke, A.; Onogur, S.; Stankovic, M.; Scholz, P.; Arbel, T.; Bogunovic, H.; Bradley, A.P.; Carass, A.; Feldmann, C.; Frangi, A.F.; Full, P.M.; van Ginneken, B.; Hanbury, A.; Honauer, K.; Kozubek, M.; Landman, B.A.; März, K.; Maier, O.; Maier-Hein, K.; Menze, B.H.; Müller, H.; Neher, P.F.; Niessen, W.; Rajpoot, N.; Sharp, G.C.; Sirinukunwattana, K.; Speidel, S.; Stock, C.; Stoyanov, D.; Taha, A.A.; van der Sommen, F.; Wang, C.-W.; Weber, M.-A.; Zheng, G.; Jannin, P.; Kopp-Schneider, A. (2018) Why rankings of biomedical image analysis competitions should be interpreted with care, Nat. Commun., 9, 5217.</p>
<p class="ref">Martin, Z.; Hendricks, S.; Patel, A. (2021) Automated tackle injury risk assessment in contact-based sports: a rugby union example, Proc. CVPR Workshops, 4594-4603.</p>
<p class="ref">Miller, E. (2024) Adding error bars to evals: a statistical approach to language model evaluations, arXiv:2411.00640.</p>
<p class="ref">Moriarty, C.; Charnoff, J.; Felix, E.R. (2019) Injury rate and pattern among Brazilian jiu-jitsu practitioners: a survey study, Phys. Ther. Sport, 39, 107-113.</p>
<p class="ref">Piekarski, M.; Kreiswirth, E.; Barber Foss, K.; Jimenez, M.L.; Myer, G.D.; Montalvo, A.M. (2026) Knee injury in competitive Brazilian jiu jitsu athletes: implications for training, Sports Health, 18(4), 890-897.</p>
<p class="ref">Purkrabek, M.; Kolomiiets, C.; Matas, J. (2026) BBoxMaskPose v2: expanding mutual conditioning to 3D, arXiv:2601.15200.</p>
<p class="ref">Purkrabek, M.; Matas, J. (2025) ProbPose: a probabilistic approach to 2D human pose estimation, Proc. CVPR, 27124-27133.</p>
<p class="ref">Ronchi, M.R.; Perona, P. (2017) Benchmarking and error diagnosis in multi-instance pose estimation, Proc. ICCV, 369-378.</p>
<p class="ref">Tassybayev, D.; Dadabayev, O.; Savitskii, V. (2026) Development of a real-time automated wrestling match analysis system based on YOLO26x-pose and athlete re-identification, Sport Science Research, 6(1), 60-69.</p>
<p class="ref">Utsuro, Y.; Shishido, H.; Kameda, Y. (2024) Sumo action classification using mawashi keypoints, Proc. VISAPP, 401-408.</p>
<p class="ref">Wade, L.; Needham, L.; Evans, M.; McGuigan, P.; Colyer, S.; Cosker, D.; Bilzon, J. (2023) Examination of 2D frontal and sagittal markerless motion capture: implications for markerless applications, PLoS ONE, 18(11), e0293917.</p>
<p class="ref">Xu, Y.; Zhang, J.; Zhang, Q.; Tao, D. (2022) ViTPose: simple vision transformer baselines for human pose estimation, Proc. NeurIPS, 38571-38584.</p>
<p class="ref">Xu, Y.; Zhang, J.; Zhang, Q.; Tao, D. (2024) ViTPose++: vision transformer for generic body pose estimation, IEEE Trans. Pattern Anal. Mach. Intell., 46, 1212-1230.</p>
<p class="ref">Yang, Z.; Zeng, A.; Yuan, C.; Li, Y. (2023) Effective whole-body pose estimation with two-stages distillation, Proc. ICCV Workshops, 4212-4222.</p>
<p class="ref">Yin, Y.; Guo, C.; Kaufmann, M.; Zarate, J.J.; Song, J.; Hilliges, O. (2023) Hi4D: 4D instance segmentation of close human interaction, Proc. CVPR, 17016-17027.</p>
<p class="ref">Zhang, S.-H.; Li, R.; Dong, X.; Rosin, P.L.; Cai, Z.; Han, X.; Yang, D.; Huang, H.-Z.; Hu, S.-M. (2019) Pose2Seg: detection free human instance segmentation, Proc. CVPR, 889-898.</p>
<p class="ref">Zhao, L.; Xu, J.; Gong, C.; Yang, J.; Zuo, W.; Gao, X. (2021) Learning to acquire the quality of human pose estimation, IEEE Trans. Circuits Syst. Video Technol., 31(4), 1555-1568.</p>
<p class="ref">Zhou, M.; Stoffl, L.; Mathis, M.W.; Mathis, A. (2023) Rethinking pose estimation in crowds: overcoming the detection information bottleneck and ambiguity, Proc. ICCV.</p>
