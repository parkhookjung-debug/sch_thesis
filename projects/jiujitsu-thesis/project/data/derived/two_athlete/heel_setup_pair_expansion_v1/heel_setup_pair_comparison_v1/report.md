# 경기 영상 상체 연결점 비교 진단

코 필수 기존 방식과 가시 어깨·골반 체인 방식. 같은 RTMO 캐시를 사용한 개발 비교이며 정확도 검증이 아니다.

| 구간 | 표본 | 기존 계산 가능 | 대안 계산 가능 | 기존/대안 지속 후보 프레임 |
|---|---:|---:|---:|---:|
| tonon_reviewed | 43 | 23 | 41 | 0/7 |
| tonon_guard_candidate | 42 | 1 | 10 | 0/0 |
| polaris_pair_candidate | 35 | 0 | 18 | 0/0 |

실제 새 포즈 추론 120회. 추가 학습 0회. 대안 비교를 위한 추가 포즈 추론 0회.
기존 양성 구간은 직전 8초 판정불가, 이후 2.12초 잠정 합의이며 실제 시작·해제 시점은 확인되지 않았다.
새 두 구간은 정답 미작성. 음성 후보를 자동 음성으로, 하체 얽힘을 자동 힐훅으로 처리하지 않는다.
공격자·대상·좌우 관절 대응이 검증되지 않아 재현율, 오경보율, 조기 경고 시간을 계산하지 않는다.
코 누락을 처리해도 하체 가림·잘못된 스켈레톤 연결은 해결된 것이 아니다.

## 참고 방향
[RTMO (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/html/Lu_RTMO_Towards_High-Performance_One-Stage_Real-Time_Multi-Person_Pose_Estimation_CVPR_2024_paper.html): 기존 포즈 백본 사용.
[SkeleTR (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/html/Duan_SkeleTR_Towards_Skeleton-based_Action_Recognition_in_the_Wild_ICCV_2023_paper.html): 짧은 스켈레톤 시퀀스와 사람 간 상호작용을 다루는 방향 참고. SkeleTR 학습·재현은 하지 않았으며 이번 규칙을 해당 논문 알고리즘으로 주장하지 않는다.
