# v77 평가 결과

| 모델 | 모드@문턱 | 평가 관절 | 소유권+위치 | 95% CI(그룹) | 위치만 | 상대 혼입 | 위치 이탈 | 누락 | 판단 불가 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| rtmo_rtmw | auto@0.05 | 290 | 0.372 | 0.198–0.598 | 0.428 | 29 | 89 | 64 | 430 |
| rtmo_rtmw | oracle_assignment@0.05 | 290 | 0.441 | 0.290–0.652 | 0.462 | 21 | 141 | 0 | 430 |
| rtmo_rtmw | auto_ordered_side@0.05 | 290 | 0.334 | 0.165–0.593 | 0.428 | 30 | 99 | 64 | 430 |
| rtmo_rtmw | auto@0.1 | 290 | 0.538 | 0.291–0.792 | 0.593 | 32 | 39 | 63 | 430 |
| rtmo_rtmw | oracle_assignment@0.1 | 290 | 0.634 | 0.445–0.843 | 0.659 | 21 | 85 | 0 | 430 |
| rtmo_rtmw | auto_ordered_side@0.1 | 290 | 0.469 | 0.266–0.758 | 0.593 | 33 | 58 | 63 | 430 |
| rtmo_l | auto@0.05 | 290 | 0.245 | 0.099–0.465 | 0.310 | 31 | 120 | 68 | 430 |
| rtmo_l | oracle_assignment@0.05 | 290 | 0.324 | 0.170–0.531 | 0.352 | 10 | 184 | 2 | 430 |
| rtmo_l | auto_ordered_side@0.05 | 290 | 0.200 | 0.069–0.431 | 0.310 | 30 | 134 | 68 | 430 |
| rtmo_l | auto@0.1 | 290 | 0.397 | 0.180–0.641 | 0.500 | 44 | 64 | 67 | 430 |
| rtmo_l | oracle_assignment@0.1 | 290 | 0.541 | 0.360–0.743 | 0.586 | 22 | 109 | 2 | 430 |
| rtmo_l | auto_ordered_side@0.1 | 290 | 0.334 | 0.161–0.606 | 0.500 | 47 | 79 | 67 | 430 |
| rtmo_dwpose | auto@0.05 | 290 | 0.131 | 0.053–0.263 | 0.166 | 18 | 108 | 126 | 430 |
| rtmo_dwpose | oracle_assignment@0.05 | 290 | 0.186 | 0.110–0.331 | 0.200 | 11 | 157 | 68 | 430 |
| rtmo_dwpose | auto_ordered_side@0.05 | 290 | 0.107 | 0.035–0.242 | 0.166 | 19 | 109 | 131 | 430 |
| rtmo_dwpose | auto@0.1 | 290 | 0.300 | 0.125–0.598 | 0.369 | 35 | 45 | 123 | 430 |
| rtmo_dwpose | oracle_assignment@0.1 | 290 | 0.383 | 0.229–0.675 | 0.410 | 22 | 91 | 66 | 430 |
| rtmo_dwpose | auto_ordered_side@0.1 | 290 | 0.266 | 0.099–0.572 | 0.369 | 36 | 50 | 127 | 430 |
| yolo11x_pose | auto@0.05 | 290 | 0.128 | 0.053–0.235 | 0.172 | 14 | 176 | 63 | 430 |
| yolo11x_pose | oracle_assignment@0.05 | 290 | 0.134 | 0.055–0.244 | 0.159 | 14 | 237 | 0 | 430 |
| yolo11x_pose | auto_ordered_side@0.05 | 290 | 0.107 | 0.033–0.229 | 0.172 | 16 | 180 | 63 | 430 |
| yolo11x_pose | auto@0.1 | 290 | 0.307 | 0.159–0.503 | 0.379 | 22 | 116 | 63 | 430 |
| yolo11x_pose | oracle_assignment@0.1 | 290 | 0.331 | 0.177–0.542 | 0.369 | 26 | 163 | 5 | 430 |
| yolo11x_pose | auto_ordered_side@0.1 | 290 | 0.269 | 0.130–0.485 | 0.379 | 26 | 123 | 63 | 430 |
| vitpose_b | auto@0.05 | 290 | 0.314 | 0.151–0.553 | 0.355 | 23 | 92 | 84 | 430 |
| vitpose_b | oracle_assignment@0.05 | 290 | 0.366 | 0.227–0.582 | 0.397 | 22 | 142 | 20 | 430 |
| vitpose_b | auto_ordered_side@0.05 | 290 | 0.262 | 0.098–0.546 | 0.355 | 32 | 98 | 84 | 430 |
| vitpose_b | auto@0.1 | 290 | 0.462 | 0.234–0.714 | 0.521 | 37 | 36 | 83 | 430 |
| vitpose_b | oracle_assignment@0.1 | 290 | 0.534 | 0.344–0.758 | 0.576 | 33 | 85 | 17 | 430 |
| vitpose_b | auto_ordered_side@0.1 | 290 | 0.376 | 0.163–0.696 | 0.521 | 44 | 55 | 82 | 430 |
| pmpose_s | auto@0.05 | 290 | 0.300 | 0.153–0.469 | 0.341 | 24 | 101 | 78 | 430 |
| pmpose_s | oracle_assignment@0.05 | 290 | 0.355 | 0.205–0.527 | 0.376 | 18 | 162 | 7 | 430 |
| pmpose_s | auto_ordered_side@0.05 | 290 | 0.259 | 0.123–0.453 | 0.341 | 26 | 107 | 82 | 430 |
| pmpose_s | auto@0.1 | 290 | 0.445 | 0.234–0.681 | 0.500 | 36 | 50 | 75 | 430 |
| pmpose_s | oracle_assignment@0.1 | 290 | 0.555 | 0.399–0.738 | 0.586 | 31 | 91 | 7 | 430 |
| pmpose_s | auto_ordered_side@0.1 | 290 | 0.383 | 0.204–0.660 | 0.500 | 38 | 62 | 79 | 430 |
| bmp_v2 | auto@0.05 | 290 | 0.348 | 0.191–0.548 | 0.393 | 20 | 71 | 98 | 430 |
| bmp_v2 | oracle_assignment@0.05 | 290 | 0.393 | 0.263–0.569 | 0.403 | 23 | 132 | 21 | 430 |
| bmp_v2 | auto_ordered_side@0.05 | 290 | 0.293 | 0.145–0.524 | 0.393 | 19 | 84 | 102 | 430 |
| bmp_v2 | auto@0.1 | 290 | 0.455 | 0.254–0.675 | 0.552 | 37 | 32 | 89 | 430 |
| bmp_v2 | oracle_assignment@0.1 | 290 | 0.545 | 0.391–0.718 | 0.572 | 33 | 77 | 22 | 430 |
| bmp_v2 | auto_ordered_side@0.1 | 290 | 0.390 | 0.201–0.663 | 0.552 | 36 | 48 | 93 | 430 |
| rtmw_gtbox_interim_v83 | auto@0.05 | 290 | 0.369 | 0.222–0.587 | 0.403 | 24 | 159 | 0 | 430 |
| rtmw_gtbox_interim_v83 | oracle_assignment@0.05 | 290 | 0.372 | 0.222–0.587 | 0.403 | 29 | 153 | 0 | 430 |
| rtmw_gtbox_interim_v83 | auto_ordered_side@0.05 | 290 | 0.341 | 0.190–0.583 | 0.403 | 26 | 165 | 0 | 430 |
| rtmw_gtbox_interim_v83 | auto@0.1 | 290 | 0.517 | 0.326–0.707 | 0.566 | 35 | 105 | 0 | 430 |
| rtmw_gtbox_interim_v83 | oracle_assignment@0.1 | 290 | 0.528 | 0.343–0.711 | 0.562 | 37 | 100 | 0 | 430 |
| rtmw_gtbox_interim_v83 | auto_ordered_side@0.1 | 290 | 0.452 | 0.277–0.688 | 0.566 | 38 | 121 | 0 | 430 |
| dwpose_gtbox_interim_v83 | auto@0.05 | 290 | 0.145 | 0.065–0.308 | 0.169 | 18 | 57 | 173 | 430 |
| dwpose_gtbox_interim_v83 | oracle_assignment@0.05 | 290 | 0.155 | 0.073–0.320 | 0.166 | 14 | 37 | 194 | 430 |
| dwpose_gtbox_interim_v83 | auto_ordered_side@0.05 | 290 | 0.131 | 0.048–0.294 | 0.169 | 18 | 60 | 174 | 430 |
| dwpose_gtbox_interim_v83 | auto@0.1 | 290 | 0.238 | 0.112–0.490 | 0.276 | 22 | 27 | 172 | 430 |
| dwpose_gtbox_interim_v83 | oracle_assignment@0.1 | 290 | 0.248 | 0.122–0.500 | 0.276 | 20 | 13 | 185 | 430 |
| dwpose_gtbox_interim_v83 | auto_ordered_side@0.1 | 290 | 0.221 | 0.085–0.490 | 0.276 | 22 | 31 | 173 | 430 |

## 가림 수준별(주 분석 축) — 소유권+위치 정확도

| 모델 | 모드@문턱 | L0 | L1 | L2 |
| --- | --- | --- | --- | --- |
| rtmo_rtmw | auto@0.05 | 0.428 (n=208, g=6) | 0.225 (n=40, g=5) | 0.238 (n=42, g=6) |
| rtmo_rtmw | oracle_assignment@0.05 | 0.500 (n=208, g=6) | 0.300 (n=40, g=5) | 0.286 (n=42, g=6) |
| rtmo_rtmw | auto_ordered_side@0.05 | 0.389 (n=208, g=6) | 0.150 (n=40, g=5) | 0.238 (n=42, g=6) |
| rtmo_rtmw | auto@0.1 | 0.558 (n=208, g=6) | 0.425 (n=40, g=5) | 0.548 (n=42, g=6) |
| rtmo_rtmw | oracle_assignment@0.1 | 0.663 (n=208, g=6) | 0.575 (n=40, g=5) | 0.548 (n=42, g=6) |
| rtmo_rtmw | auto_ordered_side@0.1 | 0.495 (n=208, g=6) | 0.350 (n=40, g=5) | 0.452 (n=42, g=6) |
| rtmo_l | auto@0.05 | 0.269 (n=208, g=6) | 0.175 (n=40, g=5) | 0.190 (n=42, g=6) |
| rtmo_l | oracle_assignment@0.05 | 0.351 (n=208, g=6) | 0.275 (n=40, g=5) | 0.238 (n=42, g=6) |
| rtmo_l | auto_ordered_side@0.05 | 0.216 (n=208, g=6) | 0.150 (n=40, g=5) | 0.167 (n=42, g=6) |
| rtmo_l | auto@0.1 | 0.413 (n=208, g=6) | 0.250 (n=40, g=5) | 0.452 (n=42, g=6) |
| rtmo_l | oracle_assignment@0.1 | 0.558 (n=208, g=6) | 0.475 (n=40, g=5) | 0.524 (n=42, g=6) |
| rtmo_l | auto_ordered_side@0.1 | 0.341 (n=208, g=6) | 0.250 (n=40, g=5) | 0.381 (n=42, g=6) |
| rtmo_dwpose | auto@0.05 | 0.139 (n=208, g=6) | 0.075 (n=40, g=5) | 0.143 (n=42, g=6) |
| rtmo_dwpose | oracle_assignment@0.05 | 0.202 (n=208, g=6) | 0.125 (n=40, g=5) | 0.167 (n=42, g=6) |
| rtmo_dwpose | auto_ordered_side@0.05 | 0.115 (n=208, g=6) | 0.075 (n=40, g=5) | 0.095 (n=42, g=6) |
| rtmo_dwpose | auto@0.1 | 0.317 (n=208, g=6) | 0.150 (n=40, g=5) | 0.357 (n=42, g=6) |
| rtmo_dwpose | oracle_assignment@0.1 | 0.409 (n=208, g=6) | 0.275 (n=40, g=5) | 0.357 (n=42, g=6) |
| rtmo_dwpose | auto_ordered_side@0.1 | 0.279 (n=208, g=6) | 0.175 (n=40, g=5) | 0.286 (n=42, g=6) |
| yolo11x_pose | auto@0.05 | 0.144 (n=208, g=6) | 0.125 (n=40, g=5) | 0.048 (n=42, g=6) |
| yolo11x_pose | oracle_assignment@0.05 | 0.154 (n=208, g=6) | 0.075 (n=40, g=5) | 0.095 (n=42, g=6) |
| yolo11x_pose | auto_ordered_side@0.05 | 0.120 (n=208, g=6) | 0.125 (n=40, g=5) | 0.024 (n=42, g=6) |
| yolo11x_pose | auto@0.1 | 0.332 (n=208, g=6) | 0.275 (n=40, g=5) | 0.214 (n=42, g=6) |
| yolo11x_pose | oracle_assignment@0.1 | 0.351 (n=208, g=6) | 0.250 (n=40, g=5) | 0.310 (n=42, g=6) |
| yolo11x_pose | auto_ordered_side@0.1 | 0.293 (n=208, g=6) | 0.225 (n=40, g=5) | 0.190 (n=42, g=6) |
| vitpose_b | auto@0.05 | 0.337 (n=208, g=6) | 0.200 (n=40, g=5) | 0.310 (n=42, g=6) |
| vitpose_b | oracle_assignment@0.05 | 0.399 (n=208, g=6) | 0.225 (n=40, g=5) | 0.333 (n=42, g=6) |
| vitpose_b | auto_ordered_side@0.05 | 0.279 (n=208, g=6) | 0.175 (n=40, g=5) | 0.262 (n=42, g=6) |
| vitpose_b | auto@0.1 | 0.495 (n=208, g=6) | 0.300 (n=40, g=5) | 0.452 (n=42, g=6) |
| vitpose_b | oracle_assignment@0.1 | 0.562 (n=208, g=6) | 0.450 (n=40, g=5) | 0.476 (n=42, g=6) |
| vitpose_b | auto_ordered_side@0.1 | 0.399 (n=208, g=6) | 0.250 (n=40, g=5) | 0.381 (n=42, g=6) |
| pmpose_s | auto@0.05 | 0.317 (n=208, g=6) | 0.175 (n=40, g=5) | 0.333 (n=42, g=6) |
| pmpose_s | oracle_assignment@0.05 | 0.385 (n=208, g=6) | 0.175 (n=40, g=5) | 0.381 (n=42, g=6) |
| pmpose_s | auto_ordered_side@0.05 | 0.274 (n=208, g=6) | 0.125 (n=40, g=5) | 0.310 (n=42, g=6) |
| pmpose_s | auto@0.1 | 0.447 (n=208, g=6) | 0.325 (n=40, g=5) | 0.548 (n=42, g=6) |
| pmpose_s | oracle_assignment@0.1 | 0.577 (n=208, g=6) | 0.400 (n=40, g=5) | 0.595 (n=42, g=6) |
| pmpose_s | auto_ordered_side@0.1 | 0.380 (n=208, g=6) | 0.250 (n=40, g=5) | 0.524 (n=42, g=6) |
| bmp_v2 | auto@0.05 | 0.356 (n=208, g=6) | 0.400 (n=40, g=5) | 0.262 (n=42, g=6) |
| bmp_v2 | oracle_assignment@0.05 | 0.409 (n=208, g=6) | 0.400 (n=40, g=5) | 0.310 (n=42, g=6) |
| bmp_v2 | auto_ordered_side@0.05 | 0.308 (n=208, g=6) | 0.275 (n=40, g=5) | 0.238 (n=42, g=6) |
| bmp_v2 | auto@0.1 | 0.471 (n=208, g=6) | 0.525 (n=40, g=5) | 0.310 (n=42, g=6) |
| bmp_v2 | oracle_assignment@0.1 | 0.577 (n=208, g=6) | 0.525 (n=40, g=5) | 0.405 (n=42, g=6) |
| bmp_v2 | auto_ordered_side@0.1 | 0.409 (n=208, g=6) | 0.425 (n=40, g=5) | 0.262 (n=42, g=6) |
| rtmw_gtbox_interim_v83 | auto@0.05 | 0.404 (n=208, g=6) | 0.250 (n=40, g=5) | 0.310 (n=42, g=6) |
| rtmw_gtbox_interim_v83 | oracle_assignment@0.05 | 0.409 (n=208, g=6) | 0.250 (n=40, g=5) | 0.310 (n=42, g=6) |
| rtmw_gtbox_interim_v83 | auto_ordered_side@0.05 | 0.375 (n=208, g=6) | 0.200 (n=40, g=5) | 0.310 (n=42, g=6) |
| rtmw_gtbox_interim_v83 | auto@0.1 | 0.538 (n=208, g=6) | 0.425 (n=40, g=5) | 0.500 (n=42, g=6) |
| rtmw_gtbox_interim_v83 | oracle_assignment@0.1 | 0.548 (n=208, g=6) | 0.450 (n=40, g=5) | 0.500 (n=42, g=6) |
| rtmw_gtbox_interim_v83 | auto_ordered_side@0.1 | 0.481 (n=208, g=6) | 0.325 (n=40, g=5) | 0.429 (n=42, g=6) |
| dwpose_gtbox_interim_v83 | auto@0.05 | 0.159 (n=208, g=6) | 0.125 (n=40, g=5) | 0.095 (n=42, g=6) |
| dwpose_gtbox_interim_v83 | oracle_assignment@0.05 | 0.168 (n=208, g=6) | 0.150 (n=40, g=5) | 0.095 (n=42, g=6) |
| dwpose_gtbox_interim_v83 | auto_ordered_side@0.05 | 0.149 (n=208, g=6) | 0.075 (n=40, g=5) | 0.095 (n=42, g=6) |
| dwpose_gtbox_interim_v83 | auto@0.1 | 0.226 (n=208, g=6) | 0.300 (n=40, g=5) | 0.238 (n=42, g=6) |
| dwpose_gtbox_interim_v83 | oracle_assignment@0.1 | 0.240 (n=208, g=6) | 0.300 (n=40, g=5) | 0.238 (n=42, g=6) |
| dwpose_gtbox_interim_v83 | auto_ordered_side@0.1 | 0.212 (n=208, g=6) | 0.250 (n=40, g=5) | 0.238 (n=42, g=6) |

## 2D 무릎 각도(투영각, 임상 기준 없음)

| 모델 | 각도 사례 | 계산 가능 | 오차 중앙값(°) | 20° 이내/전체 | 상대 관절 사용 비율 | L2 오차 중앙값 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rtmo_rtmw | 73 | 58 | 15.4 | 0.438 | 0.224 | 33.5 |
| rtmo_l | 73 | 54 | 22.0 | 0.356 | 0.148 | 32.9 |
| rtmo_dwpose | 73 | 35 | 21.3 | 0.205 | 0.257 | 21.3 |
| yolo11x_pose | 73 | 54 | 23.6 | 0.356 | 0.167 | 26.5 |
| vitpose_b | 73 | 47 | 15.7 | 0.370 | 0.362 | 27.8 |
| pmpose_s | 73 | 50 | 15.2 | 0.425 | 0.280 | 23.8 |
| bmp_v2 | 73 | 39 | 8.4 | 0.384 | 0.051 | 38.5 |
| rtmw_gtbox_interim_v83 | 73 | 69 | 18.7 | 0.493 | 0.203 | 18.7 |
| dwpose_gtbox_interim_v83 | 73 | 18 | 8.6 | 0.164 | 0.444 | 13.3 |
