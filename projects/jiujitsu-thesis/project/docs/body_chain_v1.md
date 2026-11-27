# 상체-골반-무릎-발목 연결 후보 실험

## 판단

단일 카메라 BJJ 두 선수의 하체 소유권을 추적하기 위해 현재 골반 후보와 연결 정보를 추가했다.
같은 선수 보류 clean의 약한 점수는 소폭 좋아졌으나 synthetic 가림은 악화했다.
실제 영상의 두 선수 하체 복구와 위험 경고 개선은 입증하지 못했다. **운영 승격하지 않는다.**
후보 검출 부재와 후보 배정/보류 실패를 분리하는 도구 및 재현 가능한 음성 결과를 남긴다.

## 문헌

[Cao et al., CVPR 2017, Part Affinity Fields](https://arxiv.org/abs/1611.08050)은 신체 부위의 위치뿐 아니라
사람별 연결을 학습하는 문제를 다룬다. 이번 CVF 페이지 직접 열기는 403이었고 저자 arXiv 초록을 확인했다.
[Newell et al., NeurIPS 2017, Associative Embedding](https://proceedings.neurips.cc/paper/2017/hash/8edd72158ccd2a879f79cb2538568fdc-Abstract.html)은
검출과 그룹 연결을 함께 학습하는 접근이다. 공식 초록을 확인했다.

이번 구현은 이 문제 구분을 참고한 작은 자체 실험이다. 공식 PAF/embedding 모델 재현, 벡터 필드 학습,
end-to-end embedding 학습, 논문의 성능 재현을 주장하지 않는다.
기존 `torso_paf_probe` 결과를 새 실험 성과로 세지도 않는다.

## 고정 입력과 구조 변화

이전 shank_quality의 원 무릎-발목 후보/점수/특징/약한 라벨/split/영상 21개를 그대로 보존했다.
기존 pose head/backbone 및 early_prompt 96 checkpoint는 변경하지 않았다.
새 포즈 forward/업데이트, 새 유튜브 영상, 새 인간 답지는 모두 0이다.
ViCoS 약한 비상업 학습 승인 및 CC BY-NC-SA 4.0 범위는 기존 그대로다.
유튜브 훈련/재배포 권한은 확인되지 않았으며 로컬 비교로만 사용한다.

무릎-발목 각 slot 6개 후보에 같은 사람·같은 쪽의 골반(11/12) peak 최대 3개를 붙인다.
floor .05/NMS3은 이전과 같다. 골반-무릎 길이 1px 미만, 영상 밖 골반은 제외한다.
골반/무릎/발목은 모두 실제 현재 heatmap의 정수 peak이며 평균이나 생성 좌표가 아니다.
slot당 최대 18 triplet, frame당 최대 72 triplet이다.
새 골반이 없으면 full-chain 후보도 없다. 숨은 골반을 만들어 넣지 않는다.

상체 기준점은 기존 코·어깨 Gaussian map의 중심이다. **해부학적 어깨/관절 좌표가 아니다.**
51개 특징 중 기존23 + 골반 node7 + 연결 edge21:
- node: 골반 점수/상대 최대값/상대 사람 반응/상체 cosine/상체 중심 거리.
- edge: 상체기준-골반, 골반-무릎, 무릎-발목마다 정규화 길이, 끝점 cosine,
  경로 7개 고정 샘플의 자기/상대 평균 cosine, 차이 평균/최소, 인접 샘플 cosine.

현재 frozen 384x16x12 특징에서만 샘플한다. 직선 경로는 피사체의 실제 표면을 검증한 것이 아니며,
가림에서 상대 신체를 가로지를 수 있다. 골반부터 실제 다리까지 이어졌다는 증거가 아니다.
서 있을 때의 방향/위아래/고정 관절각을 강제하지 않는다.

| 조건 | 변경 |
|---|---|
| old_torso | 이전 출력 그대로, 재학습/재배정 없음 |
| hip_nodes | 현재 골반 정보 + 기존23, 특징30, weak triplet 학습 |
| chain_edges | 같은 triplet/labels/학습 절차, edge21 추가, 특징51 |
| chain_graph | chain_edges 모델/문턱 그대로, 동일 허벅지 경쟁 추가 |

hip_nodes와 chain_edges는 같은 입력 후보·triplet 약한 정답·학습 절차에서 edge 특징을 대조한다.
문턱은 같은 OOF 선택 절차로 각각 선택되므로 고정 문턱만의 순수 비교는 아니다.
old_torso와 비교하면 감독 대상도 2관절에서 3관절로 바뀐다. 골반 하나의 순수 인과 효과로 해석하지 않는다.

## 계층 배정과 한계

각 무릎-발목 후보마다 골반 alternative 점수 최대를 선택해 최대 6개 shank로 줄인 뒤 전역 배정한다.
따라서 모든 골반 alternative를 동시에 탐색하는 정확한 전역 최적화는 아니다.
local 최고가 잘못된 골반이면 그 전처리에서 맞는 triplet을 잃을 수 있어 별도 진단한다.

기존 두 끝점 1.5px 중복 제한/NULL0/물리적으로 다른 shank 대안 margin .05는 유지한다.
골반 margin은 다른 골반 및 NULL 문턱과 비교해 .05 미만이면 `proposed_hip` 출력만 보류한다.
공식 측정용 `hip`은 항상 null, hip_observed/identity/measurement는 false, risk_warning은 null이다.
chain_graph는 확신 있는 동일 골반+무릎 1.5px 후보를 경쟁시킨다. 한 점만 접촉하면 금지하지 않는다.
골반 불확실 시 추가 허벅지 경쟁은 적용하지 않는다. 진짜 두 사람이 영상에서 접촉하는 상황을 완벽히 구분하지 못한다.
골반이 보류되어도 shank 자체는 독립적으로 표시될 수 있지만 측정 가능으로 승격하지 않는다.

## 약한 학습

기존 14 원본 image_id 그룹의 반전/가림 view를 함께 묶었다. oldhold2는 fit와 문턱 선택에서 제외한다.
골반/무릎/발목 weight가 모두 1인 후보만 각 자기 weak target 4px 이내를 양성으로 쓴다.
미주석은 -1 제외. 이 라벨은 실제 가시성/신체 표면 연결/임상 위험 정답이 아니다.
2522 triplet 행 중 약한 양성 218, 반복 조합을 독립 사례 수로 세지 않는다.

기존 격리 sklearn1.5.2/Scaler/이미지 균형 weight/LogisticRegression C1/lbfgs1000/seed1003 재사용.
각 모델 scorer-only LOGO14 + final = 실제 30개의 작은 fit, 원 pose 재학습 0.
최종 모델은 safe JSON scaler/계수이며 sklearn/pickle 없이 점수를 계산한다.
포즈 모델은 이미 같은 14 원본에 학습됐다. 따라서 새 scorer의 OOF도 전체 독립 검증이 아니다.

사전 grid [.2,.3,...,.9], 후보 OOF weak precision>=.8/support>=12 중 weak TP 최대 선택:

| 모델 | 선택 문턱 | OOF weak TP/support | weak Brier |
|---|---:|---:|---:|
| hip_nodes | .5 | 139/172 | .03508 |
| chain_edges | .6 | 131/156 | .03468 |

서로 다른 이전 shank-only 라벨/분모의 Brier와 직접 성능 우열로 비교하지 않는다.
OOF의 .8 목표는 배정 결과/실제 영상/안전 경고 precision 보장이 아니다.

## 실제 결과

무릎·발목 weak target 4px 이내 점 수, 보류도 실패 포함. 작은 동일선수 weak 개발자료이며 독립 PCK가 아니다.

| 자료 | old_torso | hip_nodes | chain_edges | chain_graph |
|---|---:|---:|---:|---:|
| easy clean /124 | 82 | 92 | 84 | 82 |
| easy synthetic /124 | 76 | 88 | 79 | 77 |
| hard clean /88 | 40 | 44 | 42 | 42 |
| hard synthetic /88 | 33 | 36 | 32 | 32 |
| oldhold clean /28 | 23 | 23 | 24 | 24 |
| oldhold synthetic /28 | 18 | 18 | 13 | 13 |

표시한 골반까지 3점 모두 weak target 4px 이내인 full chain:

| 자료 | 원 triplet pool 접근 가능 상한 | hip_nodes | chain_edges | chain_graph |
|---|---:|---:|---:|---:|
| easy clean /62 | 57 | 44 | 41 | 40 |
| easy synthetic /62 | 49 | 39 | 35 | 34 |
| hard clean /44 | 37 | 21 | 20 | 20 |
| hard synthetic /44 | 33 | 17 | 16 | 16 |
| oldhold clean /14 | 14 | 11 | 12 | 12 |
| oldhold synthetic /14 | 10 | 7 | 6 | 6 |

상한은 weak target 부근에 원 후보가 있는지만 보며, 충돌/점수/가시성/소유권 검증을 통과했다는 뜻이 아니다.
hard clean chain_graph 44의 분해: raw 부재7 / local 골반순위에서 손실3 / NULL10 / 배정 모호4 / weak근접출력20.
hard synthetic: raw 부재11 / local손실1 / NULL12 / 모호4 / weak근접출력16.
약한 개발자료에서는 raw 부족뿐 아니라 점수/보류도 큰 요인이다. 이 분해를 실제 유튜브 정답 통계로 일반화하지 않는다.
추가 graph는 easy의 weak slot2개만 바꾸고, 접촉/oldhold에서는 변경0이었다.
실제 영상에서도 edge와 graph 출력은 동일하다. graph 추가 개선 근거가 없고 운영 채택하지 않는다.

| 실제 영상 21 고정 프레임 | old_torso | hip_nodes | chain_edges | chain_graph |
|---|---:|---:|---:|---:|
| 출력 shank | 12 | 9 | 6 | 6 |
| A/B 둘 다 표시된 프레임 | 1 | 1 | 1 | 1 |
| 표시된 proposed hip | 0 | 9 | 6 | 6 |

동시 출력의 장면은 서로 다르며 개수만으로 인식 성공이라 하지 않는다.
21개/7sheet 개발자 전수 시각 검토(not 전문가 GT):
- K2 frame60: edge가 B 조건의 추가 하퇴를 표시한다. 새로운 비교 사례지만 소유권/골반 연결 검증은 없다.
- K2 frame151: A 두 하퇴 중 하나만 남고 B 누락은 계속된다.
- K2 frame333: hip_nodes가 팔 부근을 연결하는 의심 오류, edge는 보류한다.
- c2 frame2088: 이전 양쪽 표시/소유권 혼동 의심 장면에서 edge는 모두 보류, 복구가 아니다.
- ONE frame4995: hip_nodes는 두 조건 표시, edge는 B 두 후보만 표시. 회색 골반 연결도 잘못된 몸을 가로지르는 의심이 남는다.
- ONE frame11239/11738: 기존 출력은 있으나 edge는 보류한다. 경고 분석 성공으로 볼 수 없다.
- 나머지 가림·회전·근접 및 상체 후보 없음 장면은 다수 누락된다.

## 재현과 보호

새 unit30 + 관련 회귀 총375 C 통과. packet8+77/fit3+27/compare8+77 실제 중단/재개.
85packet/원 weak64/30fold/OOF JSON확률/문턱/원정수좌표/전역제약/집계/보호SHA 재감사 통과.
감사 중 새 fit/pose0. fit solver 재학습 동등성을 검증한 감사는 아니다.
모든 기존 전문가2head/사용자identityhead/원 MaskPose가중치 동일. 기존 snapshot/기본모델/UI/위험경고 미변경.
CPU 캐시 재사용 실험이며 실시간 전체 FPS/IDSW/독립정확도/임상경고 recall·오경보·선행시간은 측정되지 않았다.

파일은 D:/Assign/JIUJITSU/tools/two_athlete의 body_chain.py / body_chain_experiment.py /
body_chain_diagnostics.py / test_body_chain.py, docs/body_chain_v1.md,
configs/body_chain_visual_review_v1.json에 설치한다.
결과는 derived/two_athlete 아래 body_chain_packet_v1 / body_chain_fit_v1 /
body_chain_compare_v1 / body_chain_audit_v1 / body_chain_diagnostics_v1.
앞 3 실험의 당시 코드 snapshot/cursor/SHA를 보존하며 완료 명령은 추가 실행 없이 검증 후 종료한다.
최종 D 설치·감사 확인은 RESUME의 최신 설치 블록을 따른다.

## 다음 승인에서의 방향

같은 정적 점수/제약을 더 추가하는 것만으로 해결됐다고 하지 않는다.
현재 21개는 떨어진 프레임이며 시간 추적 성능을 시험한 자료가 아니다.
다음은 기존 연속 구간에서 **가리기 전 선수별 연결을 유지하는 인과적 영상 association**과
사람별 지역 특징을 실제 두선수 선택과 함께 비교할 후보가 있다. 컷/가림/ID변경은 보류하고 미래프레임은 사용하지 않는다.
더 나아가 접촉 환경의 관절 연결 표현 자체를 학습하려면 다양한 선수의 권한 확인된 자료가 필요하다.
전수 답지 대신 핵심 소유권·가시성의 최소 독립 검토를 사용하되 자동 결과를 GT로 승격하지 않는다.
발목 단일점/2D연결만으로 Heel Hook 회전·인대 부하·과신전·부상 예방을 확정하지 않는다.
