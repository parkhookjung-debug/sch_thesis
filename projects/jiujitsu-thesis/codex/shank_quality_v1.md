# 상체 특징을 이용한 하퇴 후보 점수 보정 실험

## 결론

단일 카메라 BJJ 두 선수의 무릎·발목 소유권을 안정적으로 확보하는 것이 목표다.
이번에는 기존 포즈 모델을 고정하고, 현재 프레임 후보에 작은 점수 보정기를 학습했다.
같은 선수의 보류 이미지에서는 약한 기준에 가까운 점이 증가했지만, 실제 영상의 두 선수 하체 인식 개선은 입증하지 못했다.
운영 모델, 검토 UI, 위험 경고를 변경하지 않았다. 논문·PPT 작성 단계로 승격하지 않는다.

## 문헌과 적용 범위

[Gu et al., ICML 2024, On the Calibration of Human Pose Estimation](https://proceedings.mlr.press/v235/gu24a.html)은
히트맵 최대값과 위치 정확도의 불일치 및 별도 신뢰도 학습을 다룬다. 공식 초록을 확인했다.
이번 방식은 그 문제의식을 참고한 자체 약한 라벨 로지스틱 보정기다. CCNet 재현이나 검증된 확률 보정으로 부르지 않는다.
실제 가시성 정답이 없으므로 가시성·관측·부상 확률을 예측한다고 주장하지 않는다.

[scikit-learn LeaveOneGroupOut](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneGroupOut.html)과
[LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)의 기존 구현을 사용했다.
실행 버전은 최신 문서 버전이 아니라 격리 설치한 scikit-learn 1.5.2다.

## 고정 입력과 세 조건

- 이전 early_prompt 96-step 포즈 모델의 원시 히트맵과 원본 고정 backbone 특징만 재사용한다.
- ViCoS 16 원본의 좌우 반전, clean/인위적 가림 64 view. 학습 14 원본, 기존 보류 2 원본.
- 유튜브 3 영상 21 고정 프레임. 상체 쌍 후보 사용 가능 17, 보류 4. 영상 학습·새 영상 수집은 0.
- 유튜브 저작권/훈련·재배포 허가는 확인되지 않았다. 기존 로컬 개발 비교 외로 사용하지 않는다.
- ViCoS 비상업적 약한 학습 범위와 CC BY-NC-SA 4.0 조건은 기존 승인 그대로 유지한다.
- 후보는 A-L/A-R/B-L/B-R의 현재 무릎·발목 2점. floor .05, 각 관절 peak 3, NMS 3px, 조합 최대 6.
- 길이 1px 미만 제외. 영상 밖 후보는 6개 제한 후 공통 제외하며 대안을 보충하지 않는다.
- 정수 히트맵 좌표/기존 실제 vendor 역변환을 그대로 사용한다. 관절 이동·평균·숨은 좌표 생성은 없다.

| 조건 | 입력 | 배정 보상 |
|---|---|---|
| floor_only | 확장한 공통 후보 | 원 점수 평균-.3 + .2 상대 히트맵 대비 |
| quality_score | 히트맵 특징 12개 | 학습 점수-학습자료 선택 문턱 |
| torso_score | 같은 12개 + 상체 관계 특징 11개 | 같은 학습/문턱 선택/배정 |

quality와 torso의 비교만 상체 특징 추가 대조다. floor와 학습 조건은 보상 함수도 달라 순수 문턱 변화 효과로 부르지 않는다.
학습 입력에 이미 상대 히트맵 대비가 있으므로 .2 수동 보너스를 다시 더하지 않는다.
공통 전역 배정은 NULL=0, 동일 두 점 모두 1.5px 이내 중복 제한, 대안 여유 .05 보류다.
중복 0은 좌표 규칙에 대한 결과이지 실제 서로 다른 다리임을 보장하지 않는다.

히트맵 특징은 두 점수/최소/평균/각 최대값 대비/엔트로피/국소 질량/상대 대비/정규화 길이다.
상체 특징은 코·어깨 Gaussian map으로 모은 두 사람의 기존 특징과 무릎·발목 위치 특징의 cosine,
자기-상대 cosine 차이, 무릎-발목 cosine, 상체 map 중심까지의 거리다.
384x16x12의 거친 기존 특징을 사용한다. 실제 몸통-골반-허벅지 연결을 검증하거나 학습한 모델이 아니다.

## 약한 학습과 문턱 선택

무릎과 발목 두 약한 weight가 모두 1인 후보만 라벨링한다. 각각 자기 약한 target과 4px 이내면 양성,
그 밖이면 약한 음성이다. 한 점이라도 미주석이면 -1로 제외하고 음성으로 바꾸지 않는다.
1206 후보 행 중 약한 양성 206. 서로 독립된 1206 사례가 아니라 조합/반전/가림이 반복된 14 이미지다.

이미지별 균형 sample weight, StandardScaler, LogisticRegression(C=1, lbfgs, max_iter=1000, seed=1003).
반전/가림을 원본 image_id 그룹에 함께 둔 14-fold LeaveOneGroupOut과 최종 fit를 두 조건에 수행했다.
총 실제 작은 scorer fit 30회. 포즈 모델 업데이트/포즈 forward는 0.
OOF 후보 weak precision >=.8, support >=12를 만족하는 사전 고정 [.2,.3,...,.9] 중 weak TP 최대를 선택한다.
없으면 문턱 1로 전부 보류. 두 조건 모두 .6이 선택됐다. 전역 배정/여유 보류 이후의 precision 보장이 아니다.

| 조건 | scorer OOF 선택 후보 weak TP/support | weak Brier |
|---|---|---|
| quality | 114/136 | .06654 |
| torso | 130/152 | .06023 |

중요: OOF는 새 scorer만 이미지 분리한다. 고정 포즈 head는 이미 같은 14 원본으로 학습됐다.
따라서 OOF 자체도 독립 포즈 정확도나 임상 신뢰도 보정 검증이 아니다.
보류 이미지 0107048/0204401은 fit/문턱 선택에서 제외했지만 선수 독립 시험도 아니다.
안전한 JSON에 scaler/계수만 저장하며 추론 시 sklearn/pickle/joblib 로딩이 필요 없다.

## 결과

아래는 약한 무릎·발목 정답 4px 내 출력 점 수다. 출력하지 않은 점도 실패에 포함한다.
분모는 반전/가림 반복을 포함하며 실제 독립 PCK로 사용할 수 없다.

| 자료 | 기존 .3 ownership | floor_only | quality | torso |
|---|---:|---:|---:|---:|
| 쉬운 학습 clean, /124 | 기존 결과 참고 | 76 | 87 | 82 |
| 쉬운 학습 가림, /124 | 기존 결과 참고 | 70 | 69 | 76 |
| 접촉 학습 clean, /88 | 36 | 39 | 34 | 40 |
| 접촉 학습 가림, /88 | 22 | 25 | 20 | 33 |
| 같은 선수 보류 clean, /28 | 18 | 20 | 19 | 23 |
| 같은 선수 보류 가림, /28 | 15 | 13 | 16 | 18 |

상체 특징을 넣으면 모든 조건이 좋아지는 것은 아니다. 쉬운 clean은 quality보다 낮고, 이득은 작고 편향된 자료에 국한된다.

| 실제 영상 21 프레임 | 기존 .3 ownership | floor_only | quality | torso |
|---|---:|---:|---:|---:|
| 출력 하퇴 후보 | 8 | 10 | 5 | 12 |
| A/B 조건 모두 출력된 프레임 | 0 | 1 | 0 | 1 |
| 좌표 규칙상 중복 쌍 | 0 | 0 | 0 | 0 |

출력 증가를 정확도/선수 인식률 증가로 해석하지 않는다.
21 프레임/7 sheet를 개발자가 전수 시각 확인했고, 소유권 혼동·팔 연결 의심·하체 누락이 남았다.
유일한 A/B 동시 출력은 c2JcG8fy18g frame2088이며 두 진짜 선수의 다리를 올바르게 나눈 성공으로 판정하지 않았다.
K2 frame151은 torso에서만 두 하퇴를 표시하지만 상대 선수는 여전히 누락된다.
ONE frame11239의 추가 선분도 두 다리 복구가 아니라 같은 다리 분할/연결 의심이 있어 검토 대상으로만 둔다.
원본/코·어깨 후보가 심판·관중을 고르는 문제는 이번 보정기로 해결하지 못한다.
가림/화면 밖/불확실을 안전으로 해석하지 않으며 identity/measurement=false, hip/risk=null을 유지한다.
발목 한 점으로 발 방향·축 회전·인대 하중을 계산하지 않는다. 2D 무릎각/과신전 경고도 추가하지 않았다.

## 검증과 재개

신규 단위 테스트 25개, 관련 회귀 총 345개 통과(C). D 설치 후 동일 검증을 추가한다.
packet은 8+77, fit는 3+27, compare는 8+77 실제 중단/재개했다.
감사는 원 자료/약한 targets 64개/특징 85개/fold 30개/JSON 확률/문턱/전역 결정/집계/보호 파일을 재계산했다.
감사 중 추가 fit와 포즈 forward는 0이며, sklearn 재학습 재현을 주장하는 감사는 아니다.
포즈 원본 가중치, 전문가 2명 및 사용자 기존 검토 파일을 변경하지 않았다.
학습/후처리 캐시를 재사용했으므로 실시간 전체 처리 FPS나 임상 경고 성능을 측정한 것이 아니다.

결과 폴더는 D:/Assign/JIUJITSU/data/derived/two_athlete 아래의
shank_quality_packet_v1 / shank_quality_fit_v1 / shank_quality_compare_v1 / shank_quality_audit_v1.
각 실험 폴더에 당시 코드 snapshot, 진행 cursor, SHA가 있다. 변경된 코드로 같은 폴더를 덮어쓰지 않는다.
fit 재현 시 C:/Users/parkh/Documents/ChatGPT/주짓수 논문/output/sklearn_runtime_v1의 격리 런타임을 지정한다.
기존 venv 패키지는 변경하지 않았다.

```powershell
& 'D:\Assign\JIUJITSU\.venv-maskpose\Scripts\python.exe' -B `
  'D:\Assign\JIUJITSU\tools\two_athlete\shank_quality_experiment.py' compare `
  --packet D:/Assign/JIUJITSU/data/derived/two_athlete/shank_quality_packet_v1 `
  --fitted D:/Assign/JIUJITSU/data/derived/two_athlete/shank_quality_fit_v1 `
  --output D:/Assign/JIUJITSU/data/derived/two_athlete/shank_quality_compare_v1 --max-tasks 8
```

완료된 출력은 SHA/contract 확인 후 추가 배정·추론·학습 없이 종료한다.

## 다음 승인 때

점수 보정만 반복하지 말고, 선수 두 명 선택과 상체-골반-하지 연결을 함께 평가하는 구조가 필요하다.
다음 후보는 원 영상에서 두 선수 영역의 연속성을 이용한 사람별 지역 특징/관절 연결이다.
팔 연결/같은 다리 분할을 별도 실패로 다루고, 동일 원시 후보의 접근 가능 상한과 연결 오류를 먼저 구분한다.
전수 답지 대신 소수 핵심 프레임의 선수/하지 소유권·가시성 독립 검토를 확보한다.
자동 보정/분할 출력을 정답으로 승격하지 않는다. 독립 정확도/IDSW/경고 recall/오경보/선행시간은 현재 null이다.

## 최종 설치 확인

C/D 양쪽 관련 345 tests 통과. 수동 6파일 + 4 결과 폴더의 247파일(12,284,719 bytes), 총 253파일 SHA 일치.
설치된 D 코드로 85 packet/64 원 weak targets/30 folds/점수·배정·집계/보호 파일 감사를 다시 통과했다.
C output/shank_quality_installed_audit_v1는 D 자료 재계산 감사이며 신규 학습·모델 실행 결과가 아니다.
D의 완료 비교 명령은 추가 배정/fit 없이 확인만 하고 종료했다. 필요한 실행 세션은 모두 종료됐다.
compare_006.jpg의 앱 열기는 queued였으며 사용자 화면에 표시됐다는 확인은 없다. 파일 링크로 확인 가능하다.
