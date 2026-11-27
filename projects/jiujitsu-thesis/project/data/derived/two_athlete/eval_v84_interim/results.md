# v77 평가 결과

| 모델 | 모드@문턱 | 평가 관절 | 소유권+위치 | 95% CI(그룹) | 위치만 | 상대 혼입 | 위치 이탈 | 누락 | 판단 불가 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| rtmo_rtmw | auto@0.05 | 570 | 0.539 | 0.340–0.710 | 0.579 | 44 | 152 | 67 | 150 |
| rtmo_rtmw | oracle_assignment@0.05 | 570 | 0.591 | 0.423–0.741 | 0.609 | 30 | 203 | 0 | 150 |
| rtmo_rtmw | auto_ordered_side@0.05 | 570 | 0.496 | 0.285–0.684 | 0.579 | 48 | 172 | 67 | 150 |
| rtmo_rtmw | auto@0.1 | 570 | 0.695 | 0.464–0.873 | 0.740 | 55 | 54 | 65 | 150 |
| rtmo_rtmw | oracle_assignment@0.1 | 570 | 0.765 | 0.580–0.909 | 0.786 | 34 | 100 | 0 | 150 |
| rtmo_rtmw | auto_ordered_side@0.1 | 570 | 0.633 | 0.401–0.830 | 0.740 | 60 | 84 | 65 | 150 |
| rtmo_l | auto@0.05 | 570 | 0.396 | 0.200–0.575 | 0.440 | 50 | 220 | 74 | 150 |
| rtmo_l | oracle_assignment@0.05 | 570 | 0.460 | 0.261–0.624 | 0.482 | 22 | 279 | 7 | 150 |
| rtmo_l | auto_ordered_side@0.05 | 570 | 0.353 | 0.146–0.545 | 0.440 | 50 | 242 | 77 | 150 |
| rtmo_l | auto@0.1 | 570 | 0.565 | 0.337–0.753 | 0.651 | 71 | 107 | 70 | 150 |
| rtmo_l | oracle_assignment@0.1 | 570 | 0.667 | 0.467–0.831 | 0.714 | 36 | 152 | 2 | 150 |
| rtmo_l | auto_ordered_side@0.1 | 570 | 0.518 | 0.255–0.740 | 0.651 | 76 | 128 | 71 | 150 |
| rtmo_dwpose | auto@0.05 | 570 | 0.223 | 0.102–0.338 | 0.265 | 49 | 234 | 160 | 150 |
| rtmo_dwpose | oracle_assignment@0.05 | 570 | 0.261 | 0.145–0.379 | 0.282 | 38 | 290 | 93 | 150 |
| rtmo_dwpose | auto_ordered_side@0.05 | 570 | 0.191 | 0.083–0.294 | 0.265 | 61 | 234 | 166 | 150 |
| rtmo_dwpose | auto@0.1 | 570 | 0.456 | 0.216–0.669 | 0.518 | 77 | 77 | 156 | 150 |
| rtmo_dwpose | oracle_assignment@0.1 | 570 | 0.514 | 0.291–0.712 | 0.539 | 61 | 125 | 91 | 150 |
| rtmo_dwpose | auto_ordered_side@0.1 | 570 | 0.414 | 0.173–0.632 | 0.518 | 88 | 85 | 161 | 150 |
| yolo11x_pose | auto@0.05 | 570 | 0.207 | 0.103–0.299 | 0.298 | 66 | 316 | 70 | 150 |
| yolo11x_pose | oracle_assignment@0.05 | 570 | 0.223 | 0.110–0.324 | 0.289 | 67 | 376 | 0 | 150 |
| yolo11x_pose | auto_ordered_side@0.05 | 570 | 0.170 | 0.072–0.258 | 0.298 | 77 | 326 | 70 | 150 |
| yolo11x_pose | auto@0.1 | 570 | 0.447 | 0.250–0.607 | 0.532 | 70 | 176 | 69 | 150 |
| yolo11x_pose | oracle_assignment@0.1 | 570 | 0.467 | 0.275–0.627 | 0.521 | 71 | 228 | 5 | 150 |
| yolo11x_pose | auto_ordered_side@0.1 | 570 | 0.370 | 0.193–0.528 | 0.532 | 97 | 193 | 69 | 150 |
| vitpose_b | auto@0.05 | 570 | 0.405 | 0.239–0.543 | 0.475 | 78 | 165 | 96 | 150 |
| vitpose_b | oracle_assignment@0.05 | 570 | 0.456 | 0.313–0.583 | 0.507 | 64 | 218 | 28 | 150 |
| vitpose_b | auto_ordered_side@0.05 | 570 | 0.347 | 0.167–0.513 | 0.475 | 95 | 180 | 97 | 150 |
| vitpose_b | auto@0.1 | 570 | 0.584 | 0.367–0.745 | 0.674 | 92 | 51 | 94 | 150 |
| vitpose_b | oracle_assignment@0.1 | 570 | 0.640 | 0.455–0.781 | 0.711 | 76 | 105 | 24 | 150 |
| vitpose_b | auto_ordered_side@0.1 | 570 | 0.507 | 0.272–0.713 | 0.674 | 111 | 76 | 94 | 150 |
| pmpose_s | auto@0.05 | 570 | 0.416 | 0.235–0.576 | 0.451 | 55 | 184 | 94 | 150 |
| pmpose_s | oracle_assignment@0.05 | 570 | 0.461 | 0.293–0.616 | 0.477 | 43 | 241 | 23 | 150 |
| pmpose_s | auto_ordered_side@0.05 | 570 | 0.382 | 0.188–0.564 | 0.451 | 61 | 193 | 98 | 150 |
| pmpose_s | auto@0.1 | 570 | 0.598 | 0.359–0.796 | 0.646 | 73 | 66 | 90 | 150 |
| pmpose_s | oracle_assignment@0.1 | 570 | 0.670 | 0.487–0.828 | 0.696 | 61 | 113 | 14 | 150 |
| pmpose_s | auto_ordered_side@0.1 | 570 | 0.554 | 0.308–0.783 | 0.646 | 81 | 79 | 94 | 150 |
| bmp_v2 | auto@0.05 | 570 | 0.463 | 0.296–0.627 | 0.511 | 49 | 126 | 131 | 150 |
| bmp_v2 | oracle_assignment@0.05 | 570 | 0.504 | 0.350–0.648 | 0.514 | 45 | 200 | 38 | 150 |
| bmp_v2 | auto_ordered_side@0.05 | 570 | 0.414 | 0.242–0.577 | 0.511 | 48 | 150 | 136 | 150 |
| bmp_v2 | auto@0.1 | 570 | 0.595 | 0.402–0.774 | 0.682 | 76 | 39 | 116 | 150 |
| bmp_v2 | oracle_assignment@0.1 | 570 | 0.667 | 0.502–0.813 | 0.693 | 63 | 89 | 38 | 150 |
| bmp_v2 | auto_ordered_side@0.1 | 570 | 0.542 | 0.330–0.731 | 0.682 | 77 | 63 | 121 | 150 |
| rtmw_gtbox_interim_v83 | auto@0.05 | 570 | 0.500 | 0.304–0.688 | 0.525 | 52 | 233 | 0 | 150 |
| rtmw_gtbox_interim_v83 | oracle_assignment@0.05 | 570 | 0.504 | 0.308–0.688 | 0.525 | 65 | 218 | 0 | 150 |
| rtmw_gtbox_interim_v83 | auto_ordered_side@0.05 | 570 | 0.474 | 0.263–0.663 | 0.525 | 57 | 243 | 0 | 150 |
| rtmw_gtbox_interim_v83 | auto@0.1 | 570 | 0.640 | 0.449–0.791 | 0.672 | 73 | 132 | 0 | 150 |
| rtmw_gtbox_interim_v83 | oracle_assignment@0.1 | 570 | 0.646 | 0.463–0.793 | 0.670 | 77 | 125 | 0 | 150 |
| rtmw_gtbox_interim_v83 | auto_ordered_side@0.1 | 570 | 0.591 | 0.392–0.754 | 0.672 | 77 | 156 | 0 | 150 |
| dwpose_gtbox_interim_v83 | auto@0.05 | 570 | 0.261 | 0.110–0.396 | 0.300 | 57 | 141 | 223 | 150 |
| dwpose_gtbox_interim_v83 | oracle_assignment@0.05 | 570 | 0.268 | 0.113–0.402 | 0.295 | 52 | 117 | 248 | 150 |
| dwpose_gtbox_interim_v83 | auto_ordered_side@0.05 | 570 | 0.244 | 0.090–0.381 | 0.300 | 63 | 144 | 224 | 150 |
| dwpose_gtbox_interim_v83 | auto@0.1 | 570 | 0.402 | 0.175–0.603 | 0.444 | 67 | 52 | 222 | 150 |
| dwpose_gtbox_interim_v83 | oracle_assignment@0.1 | 570 | 0.409 | 0.179–0.613 | 0.442 | 66 | 32 | 239 | 150 |
| dwpose_gtbox_interim_v83 | auto_ordered_side@0.1 | 570 | 0.368 | 0.140–0.571 | 0.444 | 74 | 63 | 223 | 150 |

## 가림 수준별(주 분석 축) — 소유권+위치 정확도

| 모델 | 모드@문턱 | L0 | L1 | L2 |
| --- | --- | --- | --- | --- |
| rtmo_rtmw | auto@0.05 | 0.607 (n=407, g=6) | 0.366 (n=71, g=6) | 0.370 (n=92, g=6) |
| rtmo_rtmw | oracle_assignment@0.05 | 0.668 (n=407, g=6) | 0.408 (n=71, g=6) | 0.391 (n=92, g=6) |
| rtmo_rtmw | auto_ordered_side@0.05 | 0.558 (n=407, g=6) | 0.324 (n=71, g=6) | 0.359 (n=92, g=6) |
| rtmo_rtmw | auto@0.1 | 0.713 (n=407, g=6) | 0.577 (n=71, g=6) | 0.707 (n=92, g=6) |
| rtmo_rtmw | oracle_assignment@0.1 | 0.786 (n=407, g=6) | 0.690 (n=71, g=6) | 0.728 (n=92, g=6) |
| rtmo_rtmw | auto_ordered_side@0.1 | 0.651 (n=407, g=6) | 0.521 (n=71, g=6) | 0.641 (n=92, g=6) |
| rtmo_l | auto@0.05 | 0.435 (n=407, g=6) | 0.268 (n=71, g=6) | 0.326 (n=92, g=6) |
| rtmo_l | oracle_assignment@0.05 | 0.506 (n=407, g=6) | 0.338 (n=71, g=6) | 0.348 (n=92, g=6) |
| rtmo_l | auto_ordered_side@0.05 | 0.381 (n=407, g=6) | 0.254 (n=71, g=6) | 0.304 (n=92, g=6) |
| rtmo_l | auto@0.1 | 0.595 (n=407, g=6) | 0.423 (n=71, g=6) | 0.543 (n=92, g=6) |
| rtmo_l | oracle_assignment@0.1 | 0.700 (n=407, g=6) | 0.577 (n=71, g=6) | 0.587 (n=92, g=6) |
| rtmo_l | auto_ordered_side@0.1 | 0.536 (n=407, g=6) | 0.408 (n=71, g=6) | 0.522 (n=92, g=6) |
| rtmo_dwpose | auto@0.05 | 0.241 (n=407, g=6) | 0.141 (n=71, g=6) | 0.207 (n=92, g=6) |
| rtmo_dwpose | oracle_assignment@0.05 | 0.287 (n=407, g=6) | 0.183 (n=71, g=6) | 0.207 (n=92, g=6) |
| rtmo_dwpose | auto_ordered_side@0.05 | 0.206 (n=407, g=6) | 0.141 (n=71, g=6) | 0.163 (n=92, g=6) |
| rtmo_dwpose | auto@0.1 | 0.477 (n=407, g=6) | 0.352 (n=71, g=6) | 0.446 (n=92, g=6) |
| rtmo_dwpose | oracle_assignment@0.1 | 0.548 (n=407, g=6) | 0.408 (n=71, g=6) | 0.446 (n=92, g=6) |
| rtmo_dwpose | auto_ordered_side@0.1 | 0.423 (n=407, g=6) | 0.352 (n=71, g=6) | 0.424 (n=92, g=6) |
| yolo11x_pose | auto@0.05 | 0.233 (n=407, g=6) | 0.155 (n=71, g=6) | 0.130 (n=92, g=6) |
| yolo11x_pose | oracle_assignment@0.05 | 0.246 (n=407, g=6) | 0.141 (n=71, g=6) | 0.185 (n=92, g=6) |
| yolo11x_pose | auto_ordered_side@0.05 | 0.187 (n=407, g=6) | 0.141 (n=71, g=6) | 0.120 (n=92, g=6) |
| yolo11x_pose | auto@0.1 | 0.464 (n=407, g=6) | 0.423 (n=71, g=6) | 0.391 (n=92, g=6) |
| yolo11x_pose | oracle_assignment@0.1 | 0.482 (n=407, g=6) | 0.408 (n=71, g=6) | 0.446 (n=92, g=6) |
| yolo11x_pose | auto_ordered_side@0.1 | 0.383 (n=407, g=6) | 0.324 (n=71, g=6) | 0.348 (n=92, g=6) |
| vitpose_b | auto@0.05 | 0.430 (n=407, g=6) | 0.296 (n=71, g=6) | 0.380 (n=92, g=6) |
| vitpose_b | oracle_assignment@0.05 | 0.489 (n=407, g=6) | 0.352 (n=71, g=6) | 0.391 (n=92, g=6) |
| vitpose_b | auto_ordered_side@0.05 | 0.366 (n=407, g=6) | 0.239 (n=71, g=6) | 0.348 (n=92, g=6) |
| vitpose_b | auto@0.1 | 0.604 (n=407, g=6) | 0.437 (n=71, g=6) | 0.609 (n=92, g=6) |
| vitpose_b | oracle_assignment@0.1 | 0.658 (n=407, g=6) | 0.535 (n=71, g=6) | 0.641 (n=92, g=6) |
| vitpose_b | auto_ordered_side@0.1 | 0.514 (n=407, g=6) | 0.394 (n=71, g=6) | 0.565 (n=92, g=6) |
| pmpose_s | auto@0.05 | 0.452 (n=407, g=6) | 0.211 (n=71, g=6) | 0.413 (n=92, g=6) |
| pmpose_s | oracle_assignment@0.05 | 0.509 (n=407, g=6) | 0.225 (n=71, g=6) | 0.435 (n=92, g=6) |
| pmpose_s | auto_ordered_side@0.05 | 0.418 (n=407, g=6) | 0.169 (n=71, g=6) | 0.391 (n=92, g=6) |
| pmpose_s | auto@0.1 | 0.609 (n=407, g=6) | 0.423 (n=71, g=6) | 0.685 (n=92, g=6) |
| pmpose_s | oracle_assignment@0.1 | 0.693 (n=407, g=6) | 0.493 (n=71, g=6) | 0.707 (n=92, g=6) |
| pmpose_s | auto_ordered_side@0.1 | 0.558 (n=407, g=6) | 0.394 (n=71, g=6) | 0.663 (n=92, g=6) |
| bmp_v2 | auto@0.05 | 0.496 (n=407, g=6) | 0.423 (n=71, g=6) | 0.348 (n=92, g=6) |
| bmp_v2 | oracle_assignment@0.05 | 0.545 (n=407, g=6) | 0.423 (n=71, g=6) | 0.380 (n=92, g=6) |
| bmp_v2 | auto_ordered_side@0.05 | 0.447 (n=407, g=6) | 0.338 (n=71, g=6) | 0.326 (n=92, g=6) |
| bmp_v2 | auto@0.1 | 0.614 (n=407, g=6) | 0.620 (n=71, g=6) | 0.489 (n=92, g=6) |
| bmp_v2 | oracle_assignment@0.1 | 0.698 (n=407, g=6) | 0.634 (n=71, g=6) | 0.554 (n=92, g=6) |
| bmp_v2 | auto_ordered_side@0.1 | 0.555 (n=407, g=6) | 0.549 (n=71, g=6) | 0.478 (n=92, g=6) |
| rtmw_gtbox_interim_v83 | auto@0.05 | 0.538 (n=407, g=6) | 0.352 (n=71, g=6) | 0.446 (n=92, g=6) |
| rtmw_gtbox_interim_v83 | oracle_assignment@0.05 | 0.543 (n=407, g=6) | 0.352 (n=71, g=6) | 0.446 (n=92, g=6) |
| rtmw_gtbox_interim_v83 | auto_ordered_side@0.05 | 0.506 (n=407, g=6) | 0.324 (n=71, g=6) | 0.446 (n=92, g=6) |
| rtmw_gtbox_interim_v83 | auto@0.1 | 0.649 (n=407, g=6) | 0.563 (n=71, g=6) | 0.663 (n=92, g=6) |
| rtmw_gtbox_interim_v83 | oracle_assignment@0.1 | 0.654 (n=407, g=6) | 0.577 (n=71, g=6) | 0.663 (n=92, g=6) |
| rtmw_gtbox_interim_v83 | auto_ordered_side@0.1 | 0.597 (n=407, g=6) | 0.507 (n=71, g=6) | 0.630 (n=92, g=6) |
| dwpose_gtbox_interim_v83 | auto@0.05 | 0.287 (n=407, g=6) | 0.155 (n=71, g=6) | 0.228 (n=92, g=6) |
| dwpose_gtbox_interim_v83 | oracle_assignment@0.05 | 0.290 (n=407, g=6) | 0.197 (n=71, g=6) | 0.228 (n=92, g=6) |
| dwpose_gtbox_interim_v83 | auto_ordered_side@0.05 | 0.273 (n=407, g=6) | 0.127 (n=71, g=6) | 0.207 (n=92, g=6) |
| dwpose_gtbox_interim_v83 | auto@0.1 | 0.408 (n=407, g=6) | 0.408 (n=71, g=6) | 0.370 (n=92, g=6) |
| dwpose_gtbox_interim_v83 | oracle_assignment@0.1 | 0.415 (n=407, g=6) | 0.423 (n=71, g=6) | 0.370 (n=92, g=6) |
| dwpose_gtbox_interim_v83 | auto_ordered_side@0.1 | 0.371 (n=407, g=6) | 0.366 (n=71, g=6) | 0.359 (n=92, g=6) |

## 2D 무릎 각도(투영각, 임상 기준 없음)

| 모델 | 각도 사례 | 계산 가능 | 오차 중앙값(°) | 20° 이내/전체 | 상대 관절 사용 비율 | L2 오차 중앙값 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rtmo_rtmw | 150 | 134 | 11.4 | 0.600 | 0.194 | 21.6 |
| rtmo_l | 150 | 126 | 16.6 | 0.460 | 0.183 | 28.0 |
| rtmo_dwpose | 150 | 96 | 21.3 | 0.300 | 0.365 | 20.7 |
| yolo11x_pose | 150 | 129 | 26.5 | 0.287 | 0.310 | 26.5 |
| vitpose_b | 150 | 114 | 11.8 | 0.480 | 0.395 | 20.3 |
| pmpose_s | 150 | 121 | 11.1 | 0.567 | 0.256 | 16.2 |
| bmp_v2 | 150 | 99 | 8.4 | 0.467 | 0.111 | 14.4 |
| rtmw_gtbox_interim_v83 | 150 | 145 | 17.9 | 0.527 | 0.228 | 18.7 |
| dwpose_gtbox_interim_v83 | 150 | 69 | 12.5 | 0.267 | 0.449 | 14.9 |
