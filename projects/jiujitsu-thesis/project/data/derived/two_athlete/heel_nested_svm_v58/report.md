# 원본 내부 선택 SVM 및 이중 인코더 비교 v58

같은 개발 자료의 중첩 원본 제외 비교다. 새로운 독립 검증이나 임상 안전성 평가가 아니다.

## 방법

- 기존 ResNet-18 정적 프레임 시간 평균 512D, VideoMAE 순서 유지 768D, 두 특징의 고정 동일 비중 결합 1280D를 사용했다. 인코더 재추론 및 업데이트는 0회다.
- 각 행만 L2 정규화한다. 결합은 각각 1/sqrt(2)로 곱해 연결한다. 전체 평가 자료에서 정규화 통계나 차원 축소를 학습하지 않는다.
- sklearn SVC의 RBF 커널을 사용했다. C 4개, gamma 3개, 판정 임계값 -0.5/0/0.5를 후보로 고정했다.
- 평가 원본 전체를 제외한 뒤, 남은 원본 7개로 내부 원본 제외 검증을 수행했다. 각 내부 학습에서도 검증 원본 전체를 제외한다.
- 내부 OOF 재현율 60% 이상·특이도 50% 이상 후보를 우선하고 원본별 평균 균형 정확도로 선택했다. 이 기준은 임상 안전 기준이 아니다. 적합 후보가 없으면 미충족 표시와 함께 최상 원본 평균 후보를 사용한다.
- 내부 선택으로 고른 같은 C/gamma 모델을 임계값 0과 내부 선택 임계값으로 모두 채점했다. 임계값 0 조건을 위해 C/gamma를 별도로 다시 고른 것은 아니다.
- SVM은 결정적 LIBSVM fit이며 같은 모델을 시드 3개로 반복하지 않는다. 기존 선형 기준은 기존 시드 3개 평균을 표시한다. 분류기 구조·용량 및 내부 설정 선택 비용이 다르다.
- 내부 SVM fit 2016개, 바깥 최종 fit 24개, 기존 선형 분류기 48개 재사용이다. 같은 SVM을 임계값별 2번 채점해 SVM 48작업·기준 48작업이다. fit 수는 독립 표본 수나 딥러닝 업데이트 횟수가 아니다.
- 전체 커널을 캐시하지만 fit에는 학습×학습 블록만, 예측에는 검증×학습 블록만 전달한다. 평가 행이나 평가 정답을 SVM fit·내부 설정 선택에 전달하지 않는다.

## 같은 범위 결과

| 범위 | 조건 | 균형 정확도 | 원본별 평균 균형 정확도 | 파지 재현율 | 비파지 특이도 |
| --- | --- | ---: | ---: | ---: | ---: |
| old216 | resnet_linear | 76.62% | 51.15% | 88.24% | 65.00% |
| old216 | video_linear | 67.13% | 69.80% | 74.26% | 60.00% |
| old216 | resnet_svm_zero | 49.93% | 46.87% | 32.35% | 67.50% |
| old216 | resnet_svm_inner_threshold | 49.93% | 46.87% | 32.35% | 67.50% |
| old216 | video_svm_zero | 61.29% | 65.57% | 58.82% | 63.75% |
| old216 | video_svm_inner_threshold | 61.29% | 65.57% | 58.82% | 63.75% |
| old216 | dual_svm_zero | 49.60% | 63.06% | 65.44% | 33.75% |
| old216 | dual_svm_inner_threshold | 49.60% | 63.06% | 65.44% | 33.75% |
| new350 | resnet_linear | 54.66% | 50.36% | 49.40% | 59.93% |
| new350 | video_linear | 52.54% | 50.58% | 28.92% | 76.15% |
| new350 | resnet_svm_zero | 42.52% | 38.74% | 16.87% | 68.16% |
| new350 | resnet_svm_inner_threshold | 45.40% | 47.00% | 30.12% | 60.67% |
| new350 | video_svm_zero | 53.12% | 52.76% | 20.48% | 85.77% |
| new350 | video_svm_inner_threshold | 50.19% | 47.77% | 27.71% | 72.66% |
| new350 | dual_svm_zero | 54.02% | 53.49% | 19.28% | 88.76% |
| new350 | dual_svm_inner_threshold | 52.23% | 50.18% | 21.69% | 82.77% |
| all566 | resnet_linear | 67.31% | 50.70% | 73.52% | 61.10% |
| all566 | video_linear | 64.75% | 58.82% | 57.08% | 72.43% |
| all566 | resnet_svm_zero | 47.25% | 42.22% | 26.48% | 68.01% |
| all566 | resnet_svm_inner_threshold | 46.88% | 46.94% | 31.51% | 62.25% |
| all566 | video_svm_zero | 62.49% | 58.25% | 44.29% | 80.69% |
| all566 | video_svm_inner_threshold | 58.82% | 55.40% | 47.03% | 70.61% |
| all566 | dual_svm_zero | 62.01% | 57.59% | 47.95% | 76.08% |
| all566 | dual_svm_inner_threshold | 60.16% | 55.70% | 48.86% | 71.47% |

원본별 균형 정확도 평균은 양성과 음성이 함께 있는 7개 운영상 그룹만 사용한다. 음성 전용 1개는 이 평균에서 제외하되 특이도는 따로 평가한다. 내부 선택 역시 양·음성 원본 평균을 사용하며 음성 전용 자료는 pooled 특이도 제약에 포함한다.

## 내부 선택

| 특징 | 평가 원본 | C | gamma | 임계값 | 내부 조건 충족 |
| --- | --- | ---: | ---: | ---: | --- |
| resnet | battlebeetle_penco_session | 1.0 | 1.0 | 0.0 | False |
| resnet | cobrinha_footlock_7v9t | 0.1 | 4.0 | 0.0 | False |
| resnet | strong_for_life_demo_OB5Z | 100.0 | 1.0 | 0.0 | False |
| resnet | v50_EQxraY_GIkQ_publisher_session_pending | 0.1 | 4.0 | 0.0 | False |
| resnet | v50_EfBYDWe4SRE_publisher_session_pending | 0.1 | 4.0 | 0.0 | False |
| resnet | v50_Yg3-k-tEaxI_publisher_session_pending | 100.0 | 4.0 | -0.5 | True |
| resnet | v50_otCtiQDiP1c_publisher_session_pending | 0.1 | 4.0 | 0.0 | True |
| resnet | v50_xnsPymfgZu4_publisher_session_pending | 0.1 | 1.0 | 0.0 | True |
| video | battlebeetle_penco_session | 1.0 | 1.0 | 0.0 | False |
| video | cobrinha_footlock_7v9t | 0.1 | 1.0 | 0.0 | False |
| video | strong_for_life_demo_OB5Z | 0.1 | 1.0 | 0.0 | False |
| video | v50_EQxraY_GIkQ_publisher_session_pending | 0.1 | 1.0 | 0.0 | False |
| video | v50_EfBYDWe4SRE_publisher_session_pending | 0.1 | 1.0 | 0.0 | False |
| video | v50_Yg3-k-tEaxI_publisher_session_pending | 10.0 | 1.0 | -0.5 | False |
| video | v50_otCtiQDiP1c_publisher_session_pending | 0.1 | 1.0 | 0.0 | False |
| video | v50_xnsPymfgZu4_publisher_session_pending | 10.0 | 1.0 | -0.5 | True |
| dual | battlebeetle_penco_session | 1.0 | 1.0 | 0.0 | False |
| dual | cobrinha_footlock_7v9t | 0.1 | 4.0 | 0.0 | False |
| dual | strong_for_life_demo_OB5Z | 0.1 | 1.0 | 0.0 | False |
| dual | v50_EQxraY_GIkQ_publisher_session_pending | 0.1 | 1.0 | 0.0 | False |
| dual | v50_EfBYDWe4SRE_publisher_session_pending | 0.1 | 1.0 | 0.0 | False |
| dual | v50_Yg3-k-tEaxI_publisher_session_pending | 1.0 | 1.0 | 0.0 | False |
| dual | v50_otCtiQDiP1c_publisher_session_pending | 0.1 | 1.0 | 0.0 | True |
| dual | v50_xnsPymfgZu4_publisher_session_pending | 100.0 | 1.0 | -0.5 | True |

## 논문 연결과 제한

[중첩 검증 공식 설명](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)에 따라 설정 선택과 바깥 평가를 분리했다. 같은 개발 자료를 반복 사용했기 때문에 이 분리만으로 새로운 독립 평가가 되는 것은 아니다.
[다중 커널 학습 연구](https://www.jmlr.org/papers/v12/kloft11a.html)는 이질적 특징 결합의 관련 근거다. 이번에는 특징을 고정 같은 비중으로 연결한 단일 RBF SVM이며 커널 가중치 학습이나 원 논문 재현이 아니다.
자료의 기술 의미, 권리·도메인·촬영 세션 독립성은 미확정이다. 검토자 1이 AI 제안을 본 개발 답지이며 같은 창·클립·시드를 독립 사례 수로 세지 않는다.
SVM 점수와 임계값은 확률로 교정하지 않았다. 선수 ID·관절 소유자, 회전 토크·과신전·부상 확률, 실시간 경고나 탭-해제 지연을 검증하지 않는다. 후보를 운영 모델로 자동 승격하지 않는다.
