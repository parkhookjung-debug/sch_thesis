# Evaluation Plan v0.2

## 1. 자료 분할

프레임이나 겹치는 window를 무작위 분할하지 않는다. 먼저 source, bout, session, 선수 연결과 중복 영상을 확인하고 그룹을 고정한 뒤 clip/window를 생성한다. 같은 경기의 다른 카메라본, 재방송, 잘라낸 clip은 반드시 같은 그룹이다.

가능하면 선수 및 세션을 공유하는 자료의 연결 성분 단위로 train/validation/test를 나누어 미관측 선수 평가를 한다. 연결 성분이 너무 크면 경기/세션 단위 평가로 범위를 축소하고 선수 일반화는 검증하지 못했다고 보고한다. 신원 미상 사례가 있으면 완전한 athlete-disjoint 주장도 하지 않는다.

파일럿은 지침 및 파라미터 개발에 사용하고 최종 holdout에서 제외한다. 독립 그룹과 양성 사례가 충분할 때 별도 test set을 잠근다. 그렇지 않으면 nested group cross-validation을 사용하며 그룹이 매우 적으면 기술통계 중심의 파일럿 결과로 제한한다. 고정된 80:20 분할을 데이터 확인 전에 강제하지 않는다.

전처리, confidence 기준, 필터 파라미터, feature 선택, imputation, scaler, class weight, 모델 튜닝 및 threshold는 각 training/development fold에서만 학습한다. 증강본은 원본과 같은 fold에 둔다.

## 2. 정답 구성

추적 평가에는 모든 frame에 선수 ID와 평가 가능한 box를 주석한 짧은 dense block을 사용한다. 관절 평가는 가시성과 localizable 여부를 가진 수동 landmark를 사용한다. 일반 frame과 어려운 구간을 분리 표집하고 각 표집 비율을 보고한다. 어려운 구간 과표집 결과를 전체 경기 평균으로 해석하지 않는다.

전문가 주의 구간은 독립 주석과 합의본을 모두 보존한다. 수동으로 수정한 test pose를 end-to-end 입력으로 넣지 않는다. 수동 pose 기반 분류 실험은 입력 품질 상한을 보기 위한 별도 oracle 조건이다.

## 3. 1차 지표

| 영역 | 지표 및 보고 방법 |
| --- | --- |
| 선수 추적 | IDF1, ID switch count와 평가 가능 선수-분당 비율; HOTA 보조 |
| 소유권 | 평가 가능한 예측 landmark 중 다른 선수에 붙은 비율 및 좌우 swap 비율 |
| 위치 | pixel MAE와 PCK@0.05/0.10; reference GT box diagonal 기준, visible/partial 분리 |
| 각도 | 동일 2D 수동 landmark에서 계산한 각도 대비 MAE 및 방향의 circular error |
| coverage | GT localizable 기회 중 유효 출력 비율; 전체 frame의 산출 가능 비율도 별도 보고 |
| 가림 | 자연 가림에서는 결측/보류 및 재출현 후 회복시간; 보이지 않는 좌표 정확도는 미측정 |

IDF1/HOTA 계산은 [TrackEval 공식 구현](https://github.com/JonathonLuiten/TrackEval)을 사용하고 commit 및 설정을 기록할 계획이다. body box matching은 landmark 소유권 정확도를 대체하지 못한다. 모델 confidence 평균은 품질 모니터링 값이며 정확도 지표가 아니다.

누락 prediction은 PCK 전체 평가 denominator에서 실패로 센다. 출력이 있는 점의 조건부 MAE와 coverage를 함께 보고한다. 완전 가림과 소유권 불명 GT는 위치 오차 denominator에 넣지 않고 제외 수와 지속시간을 별도 보고한다.

## 4. 시간 보정 평가

같은 dense block에서 원본과 보정 결과를 비교한다. 잔차 오차, 동작 peak 감쇠, peak 시각 오차 및 coverage를 함께 본다. raw jitter 감소만으로 성공 판정하지 않는다.

관측된 정답 구간을 인위적으로 가리는 실험으로 short-gap 보간 오차를 측정할 수 있다. 공백 길이와 동작 속도별로 보고하고 자연 가림 복원 정확도와 구분한다. 자연 가림 후 recovery는 이후 평가 가능한 점에서 올바른 ID와 PCK 조건을 다시 만족하는 시점으로 정하며 지속 조건은 development 자료에서 고정한다.

## 5. 구간 분류와 탐지

창 레이블은 assessable하고 consensus가 확정된 시간의 비율이 80% 이상인 창에만 부여한다(파일럿 제안). 창 중 확정 양성 비율이 50% 이상이면 양성, 양성 0%인 경우 음성, 그 사이는 학습에서 제외하고 경계 분석으로 남긴다. 이 수치는 검증된 위험 기준이 아니다.

주요 분류 지표는 average precision(AP)이다. 보조로 precision, recall, F1, confusion matrix와 평가 집합 양성 비율을 보고한다. AP와 선형 보간 PR-AUC를 혼용하지 않는다. 단일 class fold의 AP/AUC는 유효성 여부를 명시하며 평균을 위해 임의 값으로 대체하지 않는다.

연속 구간 탐지는 window 점수를 시간 축에 모으고 validation에서 고정한 threshold/최소 지속시간/merge gap을 적용한다. 예측 구간과 정답 구간을 one-to-one maximum-IoU matching하여 temporal IoU >= 0.3 및 0.5에서 event precision/recall/F1을 보고한다. onset error와 평가 가능 영상 분당 unmatched false alert를 함께 보고한다.

불확실 정답 구간은 scoring mask로 분리한다. 정답/예측 구간을 mask 경계에서 절단하고 어느 쪽이든 경계에 닿는 구간은 검열된 구간으로 표시해 onset 분석에서 제외한다. unassessable 시간을 음성 시간으로 세어 오탐률을 낮추지 않는다.

모델 abstain은 확정 정답 구간에서 누락 탐지로 평가하는 end-to-end event recall과, 판정을 낸 구간만의 조건부 성능을 모두 보고한다. risk score coverage를 함께 제시하여 보류를 늘려 성능이 좋아지는 현상을 확인한다. 점수 calibration을 평가하더라도 전문가 레이블에 대한 calibration이다.

## 6. 비교 실험

| 실험 | 비교 목적 |
| --- | --- |
| V0. 독립 frame pose + frame별 공간 순서 ID | 시간 연계 없는 약한 기준선; 실제 tracker 비교와 구분 |
| V1. 같은 pose + 표준 tracker | 시간 연계의 효과 |
| V2. V1 + 소유권/가시성 품질 필터 | 품질-coverage tradeoff |
| V3. V2 + 제한적 시간 보정 | 오차, coverage, peak 보존 |
| M0. class-prior 상수 점수 | 양성 비율 기준선 |
| M1. 사전 정의 rule | 간단한 feature 규칙 기준선 |
| M2. Logistic regression | 해석 가능한 학습 기준선 |
| M3. Random Forest | 비선형 비교 |
| M4. 품질/missingness 전용 모델 | 촬영/가림 shortcut 확인 |

자동 pose 기반 M2/M3를 주 분석으로 하고 수동 pose, 정답 target limb 및 phase 제공 조건은 각각 별도 표시한다. 딥러닝은 독립 그룹 수와 learning curve를 확인한 뒤 후속 검토한다.

## 7. 통계와 결과 해석

독립 분할 그룹 단위 paired bootstrap으로 차이와 95% CI를 추정할 계획이다. 프레임 수를 독립 표본 수로 취급하지 않는다. 그룹 수가 부족하면 CI 불안정성을 기록하고 과도한 유의성 주장을 피한다.

단계별 분석은 같은 선수/경기 내 반복과 subtype, 시점, 가림, source domain을 고려한다. 충분한 그룹이 있을 때 혼합효과 분석을 검토하며 다수 탐색 feature의 비교에는 다중검정 또는 탐색적 해석을 명시한다. 허용 가능한 peak 손실 등 비열등성 한계는 최종 평가 전에 전문가와 정해야 하며 현재 미확정이다.
