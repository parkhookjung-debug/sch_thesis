# Harmony4D 외부 평가 (공개 의사 정답, 사람 주석 아님)

# v77 평가 결과

| 모델 | 모드@문턱 | 평가 관절 | 소유권+위치 | 95% CI(그룹) | 위치만 | 상대 혼입 | 위치 이탈 | 누락 | 판단 불가 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| rtmo_rtmw | auto@0.05 | 3000 | 0.802 | 0.763–0.839 | 0.840 | 109 | 343 | 142 | 0 |
| rtmo_rtmw | oracle_assignment@0.05 | 3000 | 0.823 | 0.789–0.855 | 0.846 | 171 | 360 | 0 | 0 |
| rtmo_rtmw | auto_ordered_side@0.05 | 3000 | 0.800 | 0.760–0.837 | 0.840 | 111 | 348 | 142 | 0 |
| rtmo_rtmw | auto@0.1 | 3000 | 0.914 | 0.883–0.944 | 0.950 | 135 | 27 | 95 | 0 |
| rtmo_rtmw | oracle_assignment@0.1 | 3000 | 0.944 | 0.924–0.963 | 0.954 | 134 | 33 | 0 | 0 |
| rtmo_rtmw | auto_ordered_side@0.1 | 3000 | 0.915 | 0.884–0.945 | 0.950 | 134 | 25 | 95 | 0 |
| rtmo_l | auto@0.05 | 3000 | 0.789 | 0.737–0.840 | 0.832 | 88 | 395 | 151 | 0 |
| rtmo_l | oracle_assignment@0.05 | 3000 | 0.806 | 0.756–0.853 | 0.838 | 170 | 409 | 3 | 0 |
| rtmo_l | auto_ordered_side@0.05 | 3000 | 0.782 | 0.727–0.835 | 0.832 | 88 | 414 | 151 | 0 |
| rtmo_l | auto@0.1 | 3000 | 0.913 | 0.878–0.944 | 0.947 | 108 | 53 | 101 | 0 |
| rtmo_l | oracle_assignment@0.1 | 3000 | 0.936 | 0.911–0.960 | 0.947 | 128 | 60 | 3 | 0 |
| rtmo_l | auto_ordered_side@0.1 | 3000 | 0.904 | 0.865–0.939 | 0.947 | 112 | 76 | 101 | 0 |
| rtmo_dwpose | auto@0.05 | 3000 | 0.812 | 0.755–0.864 | 0.853 | 143 | 240 | 180 | 0 |
| rtmo_dwpose | oracle_assignment@0.05 | 3000 | 0.829 | 0.776–0.876 | 0.855 | 224 | 261 | 29 | 0 |
| rtmo_dwpose | auto_ordered_side@0.05 | 3000 | 0.810 | 0.752–0.863 | 0.853 | 144 | 245 | 180 | 0 |
| rtmo_dwpose | auto@0.1 | 3000 | 0.888 | 0.843–0.930 | 0.925 | 183 | 24 | 128 | 0 |
| rtmo_dwpose | oracle_assignment@0.1 | 3000 | 0.918 | 0.883–0.948 | 0.928 | 184 | 32 | 30 | 0 |
| rtmo_dwpose | auto_ordered_side@0.1 | 3000 | 0.885 | 0.839–0.927 | 0.925 | 186 | 31 | 128 | 0 |
| yolo11x_pose | auto@0.05 | 3000 | 0.824 | 0.768–0.874 | 0.865 | 95 | 293 | 140 | 0 |
| yolo11x_pose | oracle_assignment@0.05 | 3000 | 0.835 | 0.789–0.879 | 0.865 | 163 | 329 | 2 | 0 |
| yolo11x_pose | auto_ordered_side@0.05 | 3000 | 0.822 | 0.767–0.873 | 0.865 | 94 | 299 | 140 | 0 |
| yolo11x_pose | auto@0.1 | 3000 | 0.907 | 0.863–0.942 | 0.945 | 128 | 53 | 98 | 0 |
| yolo11x_pose | oracle_assignment@0.1 | 3000 | 0.932 | 0.903–0.956 | 0.943 | 152 | 53 | 0 | 0 |
| yolo11x_pose | auto_ordered_side@0.1 | 3000 | 0.906 | 0.864–0.941 | 0.945 | 126 | 57 | 98 | 0 |
| vitpose_b | auto@0.05 | 3000 | 0.838 | 0.795–0.881 | 0.879 | 125 | 193 | 167 | 0 |
| vitpose_b | oracle_assignment@0.05 | 3000 | 0.859 | 0.820–0.895 | 0.885 | 185 | 224 | 15 | 0 |
| vitpose_b | auto_ordered_side@0.05 | 3000 | 0.839 | 0.795–0.882 | 0.879 | 128 | 188 | 166 | 0 |
| vitpose_b | auto@0.1 | 3000 | 0.902 | 0.865–0.937 | 0.939 | 160 | 18 | 115 | 0 |
| vitpose_b | oracle_assignment@0.1 | 3000 | 0.935 | 0.910–0.957 | 0.943 | 156 | 25 | 15 | 0 |
| vitpose_b | auto_ordered_side@0.1 | 3000 | 0.902 | 0.866–0.937 | 0.939 | 163 | 16 | 114 | 0 |
| pmpose_s | auto@0.05 | 3000 | 0.832 | 0.786–0.873 | 0.867 | 175 | 183 | 147 | 0 |
| pmpose_s | oracle_assignment@0.05 | 3000 | 0.854 | 0.814–0.892 | 0.872 | 228 | 207 | 4 | 0 |
| pmpose_s | auto_ordered_side@0.05 | 3000 | 0.831 | 0.784–0.873 | 0.867 | 176 | 185 | 147 | 0 |
| pmpose_s | auto@0.1 | 3000 | 0.898 | 0.865–0.930 | 0.936 | 192 | 11 | 102 | 0 |
| pmpose_s | oracle_assignment@0.1 | 3000 | 0.929 | 0.906–0.951 | 0.939 | 190 | 18 | 4 | 0 |
| pmpose_s | auto_ordered_side@0.1 | 3000 | 0.895 | 0.861–0.926 | 0.936 | 202 | 12 | 102 | 0 |
| bmp_v2 | auto@0.05 | 3000 | 0.815 | 0.749–0.876 | 0.866 | 166 | 149 | 240 | 0 |
| bmp_v2 | oracle_assignment@0.05 | 3000 | 0.844 | 0.793–0.894 | 0.865 | 231 | 219 | 17 | 0 |
| bmp_v2 | auto_ordered_side@0.05 | 3000 | 0.817 | 0.754–0.877 | 0.866 | 167 | 141 | 240 | 0 |
| bmp_v2 | auto@0.1 | 3000 | 0.866 | 0.809–0.918 | 0.925 | 204 | 18 | 180 | 0 |
| bmp_v2 | oracle_assignment@0.1 | 3000 | 0.913 | 0.878–0.945 | 0.924 | 215 | 31 | 16 | 0 |
| bmp_v2 | auto_ordered_side@0.1 | 3000 | 0.864 | 0.807–0.916 | 0.925 | 209 | 20 | 180 | 0 |

## 가림 수준별(주 분석 축) — 소유권+위치 정확도

| 모델 | 모드@문턱 | L0 | L1 | L2 |
| --- | --- | --- | --- | --- |
| rtmo_rtmw | auto@0.05 | 0.802 (n=3000, g=25) | - | - |
| rtmo_rtmw | oracle_assignment@0.05 | 0.823 (n=3000, g=25) | - | - |
| rtmo_rtmw | auto_ordered_side@0.05 | 0.800 (n=3000, g=25) | - | - |
| rtmo_rtmw | auto@0.1 | 0.914 (n=3000, g=25) | - | - |
| rtmo_rtmw | oracle_assignment@0.1 | 0.944 (n=3000, g=25) | - | - |
| rtmo_rtmw | auto_ordered_side@0.1 | 0.915 (n=3000, g=25) | - | - |
| rtmo_l | auto@0.05 | 0.789 (n=3000, g=25) | - | - |
| rtmo_l | oracle_assignment@0.05 | 0.806 (n=3000, g=25) | - | - |
| rtmo_l | auto_ordered_side@0.05 | 0.782 (n=3000, g=25) | - | - |
| rtmo_l | auto@0.1 | 0.913 (n=3000, g=25) | - | - |
| rtmo_l | oracle_assignment@0.1 | 0.936 (n=3000, g=25) | - | - |
| rtmo_l | auto_ordered_side@0.1 | 0.904 (n=3000, g=25) | - | - |
| rtmo_dwpose | auto@0.05 | 0.812 (n=3000, g=25) | - | - |
| rtmo_dwpose | oracle_assignment@0.05 | 0.829 (n=3000, g=25) | - | - |
| rtmo_dwpose | auto_ordered_side@0.05 | 0.810 (n=3000, g=25) | - | - |
| rtmo_dwpose | auto@0.1 | 0.888 (n=3000, g=25) | - | - |
| rtmo_dwpose | oracle_assignment@0.1 | 0.918 (n=3000, g=25) | - | - |
| rtmo_dwpose | auto_ordered_side@0.1 | 0.885 (n=3000, g=25) | - | - |
| yolo11x_pose | auto@0.05 | 0.824 (n=3000, g=25) | - | - |
| yolo11x_pose | oracle_assignment@0.05 | 0.835 (n=3000, g=25) | - | - |
| yolo11x_pose | auto_ordered_side@0.05 | 0.822 (n=3000, g=25) | - | - |
| yolo11x_pose | auto@0.1 | 0.907 (n=3000, g=25) | - | - |
| yolo11x_pose | oracle_assignment@0.1 | 0.932 (n=3000, g=25) | - | - |
| yolo11x_pose | auto_ordered_side@0.1 | 0.906 (n=3000, g=25) | - | - |
| vitpose_b | auto@0.05 | 0.838 (n=3000, g=25) | - | - |
| vitpose_b | oracle_assignment@0.05 | 0.859 (n=3000, g=25) | - | - |
| vitpose_b | auto_ordered_side@0.05 | 0.839 (n=3000, g=25) | - | - |
| vitpose_b | auto@0.1 | 0.902 (n=3000, g=25) | - | - |
| vitpose_b | oracle_assignment@0.1 | 0.935 (n=3000, g=25) | - | - |
| vitpose_b | auto_ordered_side@0.1 | 0.902 (n=3000, g=25) | - | - |
| pmpose_s | auto@0.05 | 0.832 (n=3000, g=25) | - | - |
| pmpose_s | oracle_assignment@0.05 | 0.854 (n=3000, g=25) | - | - |
| pmpose_s | auto_ordered_side@0.05 | 0.831 (n=3000, g=25) | - | - |
| pmpose_s | auto@0.1 | 0.898 (n=3000, g=25) | - | - |
| pmpose_s | oracle_assignment@0.1 | 0.929 (n=3000, g=25) | - | - |
| pmpose_s | auto_ordered_side@0.1 | 0.895 (n=3000, g=25) | - | - |
| bmp_v2 | auto@0.05 | 0.815 (n=3000, g=25) | - | - |
| bmp_v2 | oracle_assignment@0.05 | 0.844 (n=3000, g=25) | - | - |
| bmp_v2 | auto_ordered_side@0.05 | 0.817 (n=3000, g=25) | - | - |
| bmp_v2 | auto@0.1 | 0.866 (n=3000, g=25) | - | - |
| bmp_v2 | oracle_assignment@0.1 | 0.913 (n=3000, g=25) | - | - |
| bmp_v2 | auto_ordered_side@0.1 | 0.864 (n=3000, g=25) | - | - |

## 2D 무릎 각도(투영각, 임상 기준 없음)

| 모델 | 각도 사례 | 계산 가능 | 오차 중앙값(°) | 20° 이내/전체 | 상대 관절 사용 비율 | L2 오차 중앙값 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rtmo_rtmw | 1000 | 940 | 5.9 | 0.894 | 0.045 | - |
| rtmo_l | 1000 | 938 | 5.7 | 0.882 | 0.046 | - |
| rtmo_dwpose | 1000 | 909 | 6.1 | 0.836 | 0.068 | - |
| yolo11x_pose | 1000 | 942 | 6.2 | 0.858 | 0.051 | - |
| vitpose_b | 1000 | 921 | 6.0 | 0.876 | 0.054 | - |
| pmpose_s | 1000 | 934 | 5.9 | 0.882 | 0.067 | - |
| bmp_v2 | 1000 | 883 | 5.6 | 0.844 | 0.044 | - |
