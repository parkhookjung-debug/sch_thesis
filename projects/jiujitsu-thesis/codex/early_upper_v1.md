# 상체 조건의 이른 결합: 개발 실험 2026-10-03

## 결론

같은 RGB에서 두 사람을 구분하는 상체 조건을 Transformer의 마지막 특징 뒤가 아니라 **마지막 3개 블록 앞**에 넣었다. 같은 학습 자료·초기값·용량·96회 업데이트로 비교했을 때 약한 하체 위치/소유권 기준은 개선됐다. 그러나 **실제 영상의 독립 추적 정확도와 부상 전 경고 향상은 아직 입증되지 않았다**. 실험 모델만 보관하며 운영 모델/UI/위험 경고는 변경하지 않았다.

단일 카메라 BJJ 두 선수의 무릎·발목/시공간 운동학/위험 움직임 proxy라는 원래 목표를 유지한다. 이번 단계는 소유권 표현 학습이며 연속 추적·발목 각도·위험 사건 모델의 완성 단계가 아니다.

## 문헌과 구현 범위

[MIPNet ICCV2021 저자 프로젝트](https://rawalkhirodkar.github.io/mipnet/)는 한 박스에 한 사람이라는 가정과 가림 상황의 한계를 다루며 인스턴스별 특징 조절을 제안한다. 우리 실험도 같은 박스에서 두 사람의 조건을 구분하지만 공식 MIMB/전체 MIPNet을 재현한 것은 아니다.

[TokenPose ICCV2021 저자 코드](https://github.com/leeyegy/TokenPose)는 관절 토큰으로 시각 정보와 관절 관계를 함께 표현한다. 이를 참고해 조건을 추론 과정의 더 이른 위치에 넣는 자체 실험을 했다. 우리 모델에는 새 관절 토큰이나 공식 TokenPose 구조가 없다. 이번 재검색에서 CVF 본문 재열기는403으로 실패했고 저자 README/프로젝트를 확인했다. 논문의 발표 성능을 우리 성능으로 사용하지 않는다.

실제 고정 모델은 MMPRETRAIN VisionTransformer 12블록/384채널/192패치(16x12)/CLS 없음이다. 공식 forward의 zero-based block9 입력을 pre-hook으로 추출한다. 입력 토큰에 기존 상체 Gaussian 조건 adapter를 적용한 뒤 고정된 block9~11 및 마지막 정규화/기존 head를 통과한다. backbone 가중치는 동결하지만 마지막3블록의 입력 gradient는 adapter로 전달한다. 공식 backbone을 임의의 다른 구조로 가정하지 않았다.

입력 조건은 현재 사람/상대의 코·양어깨만이다. 정답 무릎·발목 좌표를 추론 프롬프트로 넣지 않는다. 같은 프레임의 같은 RGB/박스를 두 행에 사용한다. 두 행은 독립된 조건부 계산이지 두 사람의 다리를 경쟁적으로 공동 배정하는 decoder는 아니다. 특징 위치가 달라지면서 입력 통계/gradient 경로도 달라지므로 용량 일치가 연산량 일치를 뜻하지 않는다.

## 대조 조건과 자료

| 조건 | 조건 위치 | 상체 정보 | 업데이트 |
|---|---|---|---:|
| late_prompt | 마지막 특징 뒤 | 있음 |96|
| early_zero | block9 앞 | 모두0 |96|
| early_prompt | block9 앞 | 있음 |96|
| early_prompt_direct | 위와 같음/중단 재현 대조 | 있음 |96|

trainable head+adapter **2,663,191개**, seed1003/AdamW/동결 BN/gradient clip1/head LR1e-5/adapter LR.001. 기존 MSE+weak ranking.005+공간 손실.0005(temp.05) 유지. 총 **384 optimizer update**. early_prompt는48+48 실제 재개, direct는 별도96회다.

자료는 이전 ViCoS CC BY-NC-SA4.0 로컬 비상업 약한 학습 경로를 그대로 사용한다. 16원본 이미지 중 train14/기존 이미지 holdout2, flip 포함32쌍. 같은 이미지의 두 인물 인스턴스를32고유 선수라고 하지 않는다. 선수/세션 독립 보류가 아니다. 실제 겹침 hard6장은 주로 가드 접촉으로 Heel Hook 특화 독립 라벨이 아니다.

기존 약한 좌표·관절별 weights·제외 기준·승인·split·상체 prompt·하체 cutout을 그대로 유지했다. 발 추가6채널 weights0, 자연 가시성 미확인. 작은 하체 평균색 cutout은 실제 완전 가림 정답이 아니다. 신규 인간 주석0, 신규 유튜브 학습0.

## 약한 기준 결과

아래는 48x64 heatmap의 약한 목표 peak와 예측 peak 사이 거리 중앙값이다. 작을수록 해당 약한 기준에 가깝지만 **PCK/추적 정확도/실제 관절 오차가 아니다**.

| 조건 | hard6 clean | hard6 synthetic | 기존 holdout clean | 기존 holdout synthetic |
|---|---:|---:|---:|---:|
| 학습 전 |5.90|6.65|2.24|2.24|
| late_prompt |6.71|6.71|2.24|2.53|
| early_zero |4.06|4.12|3.00|3.64|
| early_prompt |**1.41**|**1.41**|**1.00**|**1.41**|

hard clean의 선택된 약한 분리 점112개에서 자신의 약한 목표에 더 가까운 비율은 late54/112, zero56/112, early92/112다. 실제 가림 소유권 정답이나 독립 정확도가 아니다. 학습 이미지 지표 개선/작은 동일 인물 이미지 holdout 개선으로 새로운 선수 일반화를 확정하지 않는다. 단일 seed/96step의 탐색 실험이다.

CPU4 optimizer step 중앙값 late58.27ms/early96.14ms/zero99.64ms/direct98.03ms. 초기 cache 추출/평가/저장/카메라/표시 제외다. 조기 결합은 마지막3블록의 역전파 비용이 추가되므로 더 느리다. 이 값은 전체 추론 지연이나 실시간 FPS가 아니다.

## 새 영상과 실제 비교

[ONE 공식 원본 안내](https://www.onefc.com/videos/ones-first-ever-grappling-super-fight-garry-tonon-vs-shinya-aoki/)의 [Tonon–Aoki 영상](https://www.youtube.com/watch?v=aX0xVlO-MjU)을 추가했다. 실제500초/12,489프레임/17,585,560bytes. 기존 ONE 영상과 출처 계열은 같지만 다른 선수 조합이다. `dhziGnwMcLk`는 동일 경기 중복으로 별도 독립 표본에서 제외한다. 권한 미확인: 로컬 개발 비교용이며 학습·발표 이미지 재배포 허락을 뜻하지 않는다.

10/25/40/55/70/85%의6프레임을 먼저 고정했다. 원본6장 검토 후, 학습 출력 전에90/94/98% 후반3프레임을 추가했다. 이3장은 표적 개발 표본으로 무작위 시험이 아니다. 기존12프레임+새9프레임=총21프레임/3영상. 방송 컷/승리 장면/정상 구간도 포함한다. 각 프레임은 한 카메라이며 컷 사이 ID 연결이나 다중 시점 융합을 하지 않는다.

전체 RGB RTMO → 상체 묶음 → 어깨 폭 큰2후보라는 이전 제안을 고정했다. **선수/심판/관중 구분기는 아니며 두 선수 ID가 아니다.** 기존12 detector 결과를 재사용하고 새9회만 추론했다. 같은 입력/박스/프롬프트로 base/late/early_zero/early_prompt를 비교했다.

21중17에는 미검증 상체2후보,4장은 보류(기존3+새1)다. **17/21은 인식률이 아니다.** 비교시트7장/21관측을 개발자가 모두 시각 검토했다. 전문가 정답은 아니다.

- 세로 영상60/151에서는 조건별 출력이 달라지지만 가려진 선수의 다리가 복구됐다고 보기 어렵다. 후반424/515는 상체 부족 보류다.
- 훈련 편집본12088/5220은 팔·골반·다리 연결/두 선수 중복이 남는다. 14617/17749에서는 early 출력 표시가 크게 줄었다. 누락을 성공으로 세지 않는다.
- 새 ONE4995/6868/10614/11239에서는 혼합 골격/동일 다리 중복이 남는다. 11738은 두 출력이 더 구분되지만 무릎/발목의 정확한 소유권은 미확인이고 팔 연결 의심이 남는다.
- 새 ONE3122는 상체 부족 보류,12238은 경기 후 인물/심판 장면으로 하체 분석 근거가 없다. 정상/컷/경기 후 구간을 위험 양성으로 만들지 않는다.

score>=.3인 양쪽 같은 관절만 대상으로, crop 최대변의2% 이내 출력 일치 진단: base80/80, late41/49, zero52/52, early23/35. 이는 접촉한 실제 관절일 수도 있다. **early는 분모도 줄어들어서 중복 감소를 정확도/coverage 향상으로 해석할 수 없다.** 점수 미보정이며 문턱 아래도 원시 heatmap은 보존한다. 모든 출력 identity/measurement=false/risk=null.

## 검증과 산출물

- 원본32캐시의 clean/가림 입력 총64회 공식 backbone forward/64회 suffix replay. 기존 특징과 bitwise 일치. 기존 약한 캐시 필드/라벨/승인 변경0.
- 새 학습 head batch2 forward960회(실제384 update+초기/최종 약한 평가 포함), 그중 suffix batch2 forward736회. 캐시 replay와 분리 집계한다.
- 영상 prefix17 full backbone/17 suffix replay. 비교85 head batch2/51 suffix batch2, raw heatmap/조건 교환 결과 보존. 추가 RTMO9/기존 재사용12.
- early48+48/direct96의 head/adapter/optimizer/표본 및 손실 이력 정확 일치(step_ms 제외). 새 late96도 이전 spatial-occlusion96과 정확 일치. 기존9 eligible 영상의 base/late heatmap도 이전과 정확 일치.
- 동결 원본 가중치/BN 불변, zero 조건의 두 출력 동일, 상체 조건 교환 시 출력 교환, 입력/산출물 SHA 검증. 이는 구현과 재현성 증거로 정확한 관절 소유권 증거가 아니다.
- 관련301테스트 CPU환경 통과(새15 포함). 최초 혼합300검사는 기존 Harmony 로더의 불완전 NumPy `_core` namespace에서2오류였다. 안전한 기존 multiarray fallback만 보완했고 pickle allowlist/GT/학습 승인 확대0. NumPy2 환경에서도 자료16+신규 호환1 검사 통과. 기존 실험 snapshot은 변경하지 않는다.

D `tools/two_athlete/early_upper_conditioning.py`, `early_upper_experiment.py`, `early_upper_video.py`, `early_upper_audit.py`; 결과는 D `data/derived/two_athlete/early_upper_*_v1` 및 최종 `early_upper_audit_v2`다. 최종 audit v2는 긴 비교 라벨을 짧게 재렌더했으며 새 추론은 하지 않았다. C의 중간 audit v1은 보존하되 최종 증거는 v2를 사용한다.

각 완료 폴더의 code snapshot/progress/SHA/checkpoint를 보존한다. 완료 재검증은 추가 최적화/추론 없이 가능하다. 중단 학습은 `.running.lock`과24step checkpoint로 이어간다. 실제 프로세스 생존 여부를 확인하지 않고 lock을 삭제하지 않는다. 다운로드의 일부 중단 지점이나 원격 작업 강제 중단을 전부 실증한 것은 아니다.

설치 완료: 수동 코드/설정/문서11파일+8실험 폴더382파일(698,941,998bytes), 총393파일 C/D SHA 일치. D설치 코드에서도301테스트 통과/원본 보호 SHA 및 전체 감사 통과. 학습/영상 snapshot 완료 상태를 추가 학습·추론 없이 재확인했다. 학습 snapshot 첫 기본권한 실행은 D 잠금파일 권한으로 시작 전 실패했고 승인된 권한에서 완료 확인했다. 새 추론 실패나 학습 재시작은 아니다.

## 다음 판단

이른 상체 조건은 **유망한 표현 학습 후보**로 유지한다. 지금 모델을 기본 추적기/부상 경고로 승격하지 않는다. 다음은 이 표현을 유지한 채 두 사람의 다리 가설이 동일 다리를 경쟁적으로 선택하지 않도록 공동 배정하는 대조를 검토한다. 동시에 경기의 심판/관중 선택과 불완전 상체는 별도 전단 문제로 남는다.

대규모 학습 반복보다 소수 독립 핵심 장면에서 선수별 소유권/가시성/관절 위치를 검증해야 한다. 전프레임 답지를 요구하지 않고 실패 유형을 우선한 최소 검토를 사용한다. 위험 사건은 전문가2명이 원본을 독립 검토한다. 아직 독립 PCK/IDSW/사건 recall/오경보/유효 선행시간은 null이다. 무릎2D unsigned angle로 실제 과신전, 발목점 하나로 발각·축회전·힘·인대 손상을 확정하지 않는다. 부상 유도 수집0, 예약/백그라운드 작업0, 논문/PPT 생성0.
