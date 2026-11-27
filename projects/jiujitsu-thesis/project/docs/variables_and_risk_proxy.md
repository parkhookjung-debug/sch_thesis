# Variables and Motion Proxies v0.2

## 1. 공통 좌표와 품질

원본 좌표는 좌상단 원점의 pixel `(x, y)`다. 각도 계산 전 `(X, Y) = (x, -y)`로 변환하여 우향 X, 상향 Y를 사용한다. 각도는 degree, 시간은 second로 저장한다. 좌표를 `(x/width, y/height)`로 각각 정규화한 뒤 각도를 구하지 않는다. 가로/세로 배율이 다르면 각도가 바뀐다.

위치 정규화가 필요하면 양 축을 같은 scalar로 나눈다. 표적 선수의 신뢰 가능한 초기 관측 구간에서 정한 reference box diagonal을 clip 내 고정 scale로 쓰는 것을 파일럿 후보로 둔다. scale 산출 실패와 카메라 zoom은 표시하며 물리 거리로 해석하지 않는다. 각도는 원본 pixel 기준으로 계산한다.

키포인트는 좌우 각각 hip, knee, ankle, heel, big_toe, small_toe로 총 12점을 우선 저장한다. 추적에 쓰는 상체 keypoint는 별도 보존할 수 있다. anatomical joint center 실측으로 부르지 않고 영상에서 일관되게 식별하는 landmark로 정의한다.

## 2. 계산 정의

`H, K, A, E, B, S`는 같은 선수, 같은 쪽의 hip, knee, ankle, heel, big toe, small toe다. `T=(B+S)/2`는 발 앞쪽 midpoint다. 아래 식은 본 프로젝트의 운영 정의다.

| 저장 변수 | 식 및 단위 | 해석 |
| --- | --- | --- |
| knee_angle_2d_deg | acos(clip(dot(H-K,A-K)/(norm(H-K)*norm(A-K)), -1, 1)) * 180/pi | 영상 평면 hip-knee-ankle 내각, 0~180 |
| knee_bend_proxy_deg | 180 - knee_angle_2d_deg | 위 내각의 보각; 해부학적 굴곡각으로 명명하지 않음 |
| shank_orientation_2d_deg | atan2((A-K).Y,(A-K).X) * 180/pi | 무릎에서 발목 방향 |
| foot_orientation_2d_deg | atan2((T-E).Y,(T-E).X) * 180/pi | 뒤꿈치에서 전족부 방향 |
| shank_foot_angle_2d_deg | wrap180(foot_orientation_2d_deg - shank_orientation_2d_deg) | 하퇴-발 투영 상대 방향, [-180,180) |
| angular_velocity_2d_deg_s | (angle[t+1]-angle[t-1])/(PTS[t+1]-PTS[t-1]) | 내부 frame 중심 차분, 경계는 null |
| angular_excursion_2d_deg | max(angle)-min(angle) in valid contiguous window | 구간 내 투영각 범위; 임상 ROM과 구분 |
| angle_iqr_2d_deg | Q75(angle)-Q25(angle) | 이상치 영향을 줄인 보조 범위 |
| valid_fraction | valid frames / all frames in window | 변수별 산출 가능 비율 |

방향 및 상대 방향 시계열은 유효한 연속 구간 안에서 unwrap한 뒤 속도와 excursion을 계산한다. 결측 구간을 넘어 unwrap 또는 차분하지 않는다. 0 길이 또는 픽셀 식별 한계보다 짧은 벡터, 비유한 값, 불명확한 소유권은 null이다. 최소 길이 threshold는 development 자료에서 정하고 기록한다.

일부 toe가 없으면 이 정의의 발 방향은 null이다. 단일 toe 대체식을 쓸 경우 별도 변수 이름과 검증으로 분리한다. ankle만으로 발 방향을 만들어내지 않는다. shank-foot angle을 dorsiflexion/plantarflexion 또는 tibial internal/external rotation으로 이름 붙이지 않는다.

## 3. 시간 특징

파일럿 시작값은 1.0초 trailing window, 0.25초 stride다. 분석은 오프라인이므로 중심 필터 및 중심 차분을 사용할 수 있고, 이 경우 미래 frame 사용 범위를 명시한다. 실시간 선행 경고로 해석하지 않는다.

창 전체의 coverage를 저장하고, 연속 유효 run별로 각도와 속도를 요약한다. 공백을 이어 붙여 excursion을 만들지 않는다. 기본 후보는 median, IQR, 10/90 percentile, 절대 각속도의 90 percentile, 유효 관측 비율이다. 각가속도와 좌우 비대칭은 관측 오차 및 비대칭 자세의 영향을 먼저 검토한 후 탐색적으로 추가한다.

빠른 움직임, 작은 무릎 이동과 큰 발 방향 변화, 지속적인 하지 얽힘은 탐색 feature 후보다. 단일 영상으로 고정력이나 조직 부하를 확인했다는 의미가 아니다. 매트 homography는 매트 평면에 한정되며 높이가 다른 관절의 3D 보정에 적용하지 않는다.

## 4. 레이블과 분리

모델 출력은 `concern_present` 주석에 대한 점수다. 각속도 threshold로 만든 레이블을 같은 각속도로 예측해서 전문가 위험 탐지 성능이라고 보고하지 않는다. 규칙 baseline의 threshold는 development set에서만 선택한다.

tap, release, 경기 결과, 전문가 정답 phase, injury 여부는 기본 risk classifier 입력에서 제외한다. 실제 부상 자료는 확보하지 않은 상태다. 예측 phase를 추가하는 확장 실험은 training에서 out-of-fold 예측을 사용하고 정답 phase 사용 결과와 구분한다.

품질 정보로만 예측하는 baseline을 별도 평가하여 가림이나 촬영 도메인이 레이블을 대신 설명하는지 점검한다. 필수 관측값이 부족하면 `abstain`을 출력한다. `score=null`과 낮은 점수 `score=0`은 다른 상태다.
