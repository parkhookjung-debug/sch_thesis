# 추가 모델 비교 v108 계획 — 채점 전에 고정 (2026-10-23)

- **성격**: 사후 탐색 비교다. 본 평가 자료(38그룹 234장, 판정 관절 1,764개)는 이미 여러 번 본 자료이므로, 이 결과는 본 결과(논문 표 2, 기존 7개 모델 숫자)를 바꾸지 않는다.
- **쓰지 않는 자료**: G81–G88, G89 이후 자료는 보지도 쓰지도 않는다.
- **위치**: 코드는 `tools/two_athlete/models_v108/`, 결과는 `data/derived/two_athlete/models_v108/`다. 기존 결과와 원본 영상은 고치지 않는다.
- **재학습·조정 없음**: 공개 가중치와 각 모델의 기본 추론 설정만 쓴다.

## 1. 모델 (이번 판에서 실행)

| 이름 | 체크포인트 | SHA-256 | 출처·라이선스 | 입력 |
| --- | --- | --- | --- | --- |
| pmpose_l | PMPose-l-1.0.0.pth (1,704,836,116 B) | 931b2f14486c199feee57714d6ab7e162fb904495050efa4d2142306395dc250 | HF vrg-prague/BBoxMaskPose, GPL-3.0 | 256×192, flip test(설정 기본값), 마스크 없음 |
| pmpose_h | PMPose-h-1.0.0.pth (3,259,992,404 B) | ca3e5577839e5ce22390d1d6409241f61526346c80086d3ee1990b503dd93635 | 같음 | 같음 |
| vitpose_plus_h | HF usyd-community/vitpose-plus-huge, revision 9f36d7aec1800d23e97f10c2e74393aee92aa53f, model.safetensors (3,597,730,876 B) | 0ecb49f1ab0b18cc2f18446b8100442cec88bd99dd53779ad5a7f8c71aa08506 | ViTPose 저자 조직의 HF 저장소, Apache-2.0. **CrowdPose 학습판이 아니다**: 학습 자료는 COCO+AIC+MPII+AP-10K+APT-36K+COCO-WholeBody(ViTPose++)다. 요청된 ViTPose-H*(COCO+AIC+MPII+CrowdPose)는 OneDrive 내려받기가 막혀 대체했다 | 256×192, HF transformers 4.57.6, dataset_index 0(COCO 머리), flip test 없음(기존 ViTPose-B와 같은 경로) |
| (참고) pmpose_s | PMPose-s-1.0.0.pth (기존) | 7255986ab80a4e2c7b60f135fd4b0ffb9438991f21ac1c23a7c54cd1ecf79bee | 같음 | 같음 |

- **설정 파일**: 기존 vendor BBoxMaskPose의 `mmpose/configs/ProbMaskPose/PMPose-{l,h}-1.0.0.py`를 쓴다.
- **코드 경로**: PMPose-S와 같다(`pmpose_probe.load_pmpose`와 같은 절차). MaskBackground 변환은 빼고 마스크 없이 돌린다. `scores`는 keypoint_scores다.
- **보류된 모델**:
  - ViTPose-H*(OneDrive)는 내려받기가 막혀 vitpose_plus_h로 대체했다(코디네이터 지시, 2026-10-23).
  - CIGPose-x(외부 mmpose 프로젝트 코드)는 코드 통합이 자동 권한 분류기에 막혔다. 결정이 오면 이 문서의 새 판(v108b)으로 규칙을 고정한 뒤 추가한다.
  - CIGPose-x CrowdPose 가중치는 받아 두었다(cigpose-x_crowdpose-384x288.pth, SHA-256 7eab8c793bcccc0e8ed15756946ff7f37d07edb9c7434cbd2a1528320c250369). 아직 열거나 실행하지 않았다.

## 2. 조건 (기존 모델과 같게)

- **① 검출 박스**: 기존 PMPose-S가 받은 것과 같은 RTMO-L 박스다(`eval_v98_merged/v99_38g/inference/pmpose_s/<g>.json`의 box_xyxy, rtmo_l 파일과 같은지 확인).
- **② 정답 박스(진단)**: 합본 주석(`v99_38g/annotations`)에서 identity_visibility = identifiable이고 body_box가 있는 선수의 몸 박스다. 기존 rtmw_gtbox 입력 박스와 같은지 확인한다.
  - PMPose-S와 ViTPose-B도 같은 정답 박스 조건으로 새로 돌려 참고 기준으로 삼는다(기존 결과 파일은 그대로 둔다).
- **하체 6점 매핑**: PMPose body23 출력의 앞 17점과 ViTPose의 COCO-17 출력을 쓴다. 고관절 11·12, 무릎 13·14, 발목 15·16을 쓴다(기존과 같음).

## 3. 채점 (기존 코드 그대로)

- **채점 함수**: `eval_v79.evaluate`(고관절 포함, 무순서 매칭)를 쓴다. 선수 연결은 IoU 일대일(IoU < 0.1 제외), 관절 문턱 0.3, 위치 기준 0.05·s다.
- **지표**:
  - 정확도(소유권+위치)와 그룹 bootstrap 95% CI(2,000회)
  - 위치만 정확도(`mode='position_only'`에 해당하는 기존 지표, 소유권 무시)
  - 상대 혼입·위치 이탈·누락 비율(판정 관절 대비)
  - 가림 수준 L0·L1·L2별 정확도와 상대 혼입 비율
  - OKS 기반 AP: 검출 박스 조건만, `eval_v91_oks.evaluate_ap`, 면적 × 1.0, 하체 6점. 표 8과 같은 방식이다.
- **비교**:
  - 그룹 단위 짝지은 bootstrap 2,000회(시드 108)로 RTMW와의 정확도 차이와 95% CI를 구한다. 검출 박스 조건은 rtmo_rtmw와, 정답 박스 조건은 rtmw_gtbox와 비교한다.
  - Holm 보정은 각 조건 안의 새 모델끼리(pmpose_l, pmpose_h, vitpose_plus_h; 3개 비교) 한다.
- **해석 질문**: "더 큰 모델로 바꾸면 상대 혼입이 줄어드나, 아니면 선수 연결 문제라 그대로인가."
  - (a) 검출 박스 조건에서 상대 혼입 비율의 차이(PMPose-S − L, S − H, ViTPose-B − ViTPose++-H)를 같은 짝지은 bootstrap으로 구한다. 95% CI가 0보다 크면 "줄었다"고 본다.
  - (b) 모델마다 정답 박스로 바꿨을 때 상대 혼입이 줄어든 비율(1 − 정답 박스 혼입 수 / 검출 박스 혼입 수)을 보고한다.
  - (c) 판단: (a)의 감소가 없거나 작은데 (b)가 크면 "연결 문제가 주된 원인"으로 적는다. 모델이 커질수록 (a)가 뚜렷하면 "모델 크기로 일부 줄어든다"고 적는다.
- **원칙**: 결과를 본 뒤 설정·지표를 더하지 않고, 결과가 나빠도 그대로 보고한다.

## 4. 안전

- **GPU 추론**: RTX 5070 8GB를 쓴다. GPU 90°C 또는 CPU 100°C를 넘으면 멈추고 보고한다. 사용자가 "멈춰"라고 하면 끝난 그룹을 저장하고 멈춘다.
- **가중치 로드**: 해시가 맞을 때만 연다(기존 PMPose-S와 같은 방식).
