# 상호작용 문맥 영역 비교 v44

전체 화면 / 영역 문맥 / 두 특징의 고정 평균을 같은 답지와 원본 그룹 제외 조건으로 비교했다. ACRN이나 GNN을 재현한 것이 아니라 관절 기반 영역 RGB 특징의 작은 비교실험이다.

BJJ 중심 216개 중 기하 후보 65개, 실제 다른 crop 65개, 전체 화면 폴백 151개다. 이 수치는 관절·접촉·소유자 정확도가 아니다.
새 crop 1040개를 고정 인코더로 추론했다. 실제 인코더 입력은 재현 검사 포함 1072개다. 인코더 학습은 0회다.
새 분류기 36개, 기존 분류기 재사용 18개, 실제 optimizer 업데이트 3,600회다.

## 같은 평가 범위의 비교

| 입력 | 특징 | 균형 정확도 | 비파지 특이도 | 파지 재현율 | 그룹 평균 균형 정확도 | 오탐 시간(초) |
|---|---|---:|---:|---:|---:|---:|
| single_frame | global_scene | 0.5724 | 0.2625 | 0.8824 | 0.4671 | 22.626 |
| single_frame | interaction_context | 0.5287 | 0.1750 | 0.8824 | 0.4650 | 24.862 |
| single_frame | global_context_mean | 0.5423 | 0.1875 | 0.8971 | 0.4750 | 24.545 |
| temporal_mean | global_scene | 0.5809 | 0.2500 | 0.9118 | 0.4842 | 22.943 |
| temporal_mean | interaction_context | 0.5124 | 0.1375 | 0.8873 | 0.4643 | 25.829 |
| temporal_mean | global_context_mean | 0.5445 | 0.1625 | 0.9265 | 0.4888 | 25.179 |

## 범위별 균형 정확도

| 입력 | 특징 | 기존 | Strong 신규 | Cobrinha |
|---|---|---:|---:|---:|
| single_frame | global_scene | 0.4196 | 0.5000 | 0.4912 |
| single_frame | interaction_context | 0.3929 | 0.5000 | 0.5150 |
| single_frame | global_context_mean | 0.4107 | 0.5000 | 0.5250 |
| temporal_mean | global_scene | 0.4464 | 0.5000 | 0.5125 |
| temporal_mean | interaction_context | 0.3899 | 0.5000 | 0.5162 |
| temporal_mean | global_context_mean | 0.4375 | 0.5000 | 0.5363 |

## 해석 제한

- 영역은 창의 중심 프레임에서만 구하고 같은 1.28초 문맥에 고정했다. 이동하는 몸을 추적한 결과가 아니다.
- 상대 팔-발 근접 및 상체 관절을 포함한 범위일 뿐 실제 그립, 선수 ID, 관절 소유자 또는 공격 역할은 인증하지 않는다.
- 가림이나 두 사람 후보 부족으로 실패하면 기존 전체 화면 특징을 정확히 재사용했다. 실패 프레임을 평가에서 제외하지 않았다.
- 두 특징의 결합은 학습된 관계나 그래프가 아닌 고정 평균이다. 입력 차원 512와 분류기 1,026 파라미터를 유지했다.
- 검토자 1의 AI 보조 개발용 답지와 BJJ 원본 그룹 3개뿐이다. 통계적 우월성, 독립 검증, 부상 예방을 주장하지 않는다.
- 다른 발 관절기, 탭·해제 사건, 관절각, 회전 토크, 실시간 경고 성능은 이번 비교의 평가 대상이 아니다.
- 어떤 모델도 서비스에 승격하지 않았다. 이전 답지와 실패 결과를 보존했다.

## 참고 문헌

- [RTMO, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Lu_RTMO_Towards_High-Performance_One-Stage_Real-Time_Multi-Person_Pose_Estimation_CVPR_2024_paper.html): 보존된 공식 RTMO-L 추론 모델 사용.
- [Actor-centric Relation Network, ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/html/Chen_Sun_Actor-centric_Relation_Network_ECCV_2018_paper.html): 사람과 문맥 관계를 고려하는 발상의 참고 자료. 해당 네트워크의 재현이나 논문 수치 비교는 아니다.
