import json
import collections

B = 'D:/Assign/JIUJITSU/'
d = json.load(open(B + 'data/derived/two_athlete/eval_v84_interim/results.json', encoding='utf-8'))
ov = d['interim']['transition_overridden_in_memory']
by = collections.defaultdict(list)
for g, i in ov:
    by[g].append(i)
L = ['# v84: "장면 전환" 표시 일괄 "없음" 처리 기록 (2026-10-08)', '',
     '사용자 결정("일단 다 없음으로 하면 될거 같아")에 따라, 지금까지 "장면 전환 있음"으로 표시된 **28장**을 "없음"으로 보고 평가했다.', '',
     '**저장된 주석 파일은 바꾸지 않았다.** 저장소에 새 리비전을 쓰는 일괄 수정은 이 실행 환경의 권한 검사에서 거부되었다. '
     '그래서 평가 코드(`tools/two_athlete/eval_v84_interim.py`)가 **메모리 안에서만** 이 필드를 "없음"으로 바꿔 계산했다.',
     '주석 저장소에도 반영하려면 정답 표시 도구에서 해당 프레임의 장면 전환을 "없음"으로 바꾸면 된다(자동 저장). 그 뒤에는 이 메모리 처리 없이도 같은 결과가 나온다.', '',
     '백업: `archive/backup_20261008_v84scene/` (G01·G03·G04·G05·G08·G09 저장소 사본; 원본은 그대로).', '',
     '| 그룹 | 장수 | 프레임 번호 |', '| --- | ---: | --- |']
for g in sorted(by):
    L.append(f'| {g} | {len(by[g])} | {", ".join(map(str, by[g]))} |')
L.append(f'| 합계 | {len(ov)} | |')
open(B + 'docs/scene_flag_fix_v84.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')

v83 = json.load(open(B + 'data/derived/two_athlete/eval_v83_interim/results.json', encoding='utf-8'))
names = {'rtmo_rtmw': 'RTMW (주)', 'bmp_v2': 'BMPv2', 'pmpose_s': 'PMPose-S', 'vitpose_b': 'ViTPose-B', 'rtmo_l': 'RTMO-L',
         'rtmo_dwpose': 'DWPose-L', 'yolo11x_pose': 'YOLO11x', 'rtmw_gtbox_interim_v83': '진단: RTMW+정답 박스',
         'dwpose_gtbox_interim_v83': '진단: DWPose+정답 박스'}
R = ['# ⚠ 중간 결과 — 주장 불가 (v84, 2026-10-08)', '',
     '표본: 6개 그룹 60장 전부(장면 전환 28장을 사용자 결정에 따라 메모리에서 "없음" 처리, `docs/scene_flag_fix_v84.md`), 평가 관절 570개, 주석자 1명.',
     '코드 `tools/two_athlete/eval_v84_interim.py`, 출력 `data/derived/two_athlete/eval_v84_interim/`. v83 결과는 그대로 보존.', '',
     '## 모델별 (자동 대응)', '',
     '| 모델 | 위치+소유권 @0.05 (그룹 95% CI) | v83 | @0.10 | 위치만 @0.05 | 상대 혼입 | 위치 이탈 | 누락 |',
     '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for m, res in d['models'].items():
    s = res['auto@0.05']; ci = s['ownership_position_ci']; o = s['outcomes']
    old = v83['models'][m]['auto@0.05']['ownership_position_rate']
    R.append(f"| {names[m]} | {s['ownership_position_rate']:.3f} ({ci['lo']:.2f}–{ci['hi']:.2f}) | {old:.3f} | {res['auto@0.1']['ownership_position_rate']:.3f} | "
             f"{s['position_only_rate']:.3f} | {o['opponent_swap']} | {o['position_drift']} | {o['missing']} |")
s = d['models']['rtmo_rtmw']['auto@0.05']
R += ['', '## 주 모델(RTMW) 세부', '',
      '| 구분 | v84 | v83 |', '| --- | --- | --- |']
for k in ('L0', 'L1', 'L2'):
    a, b = s['by_occlusion'][k], v83['models']['rtmo_rtmw']['auto@0.05']['by_occlusion'][k]
    R.append(f"| 가림 {k} | {a['rate']:.2f} (n={a['scored']}) | {b['rate']:.2f} (n={b['scored']}) |")
for k in ('leg_entanglement', 'comparison'):
    a, b = s['secondary']['by_condition'][k], v83['models']['rtmo_rtmw']['auto@0.05']['secondary']['by_condition'][k]
    R.append(f"| {k} | {a['rate']:.2f} (n={a['scored']}) | {b['rate']:.2f} (n={b['scored']}) |")
ka, kb = d['knee_angle_2d']['rtmo_rtmw']['all'], v83['knee_angle_2d']['rtmo_rtmw']['all']
R.append(f"| 2D 무릎각 오차 중앙값 | {ka['median_abs_error']:.1f}° (계산 {ka['available']}/{ka['instances']}) | {kb['median_abs_error']:.1f}° ({kb['available']}/{kb['instances']}) |")
R.append(f"| 무릎각에 상대 관절 사용 | {ka['opponent_sourced_rate']:.1%} | {kb['opponent_sourced_rate']:.1%} |")
c4 = json.load(open(B + 'data/derived/two_athlete/eval_v84_interim/confidence.json', encoding='utf-8'))['analyses']
c3 = json.load(open(B + 'data/derived/two_athlete/eval_v83_interim/confidence.json', encoding='utf-8'))['analyses']
R += ['', '## 신뢰도 (AUROC)', '', '| 모델·신호 | 정답 구분 v84 / v83 | L2·L3 탐지 v84 / v83 | 확신(≥0.8) 중 상대 혼입 v84 |', '| --- | --- | --- | ---: |']
for a, b in zip(c4, c3):
    sw = a['ge_0.8']['swap']
    R.append(f"| {a['model']} · {a['signal']} | {a['auroc_correct']:.3f} / {b['auroc_correct']:.3f} | {a['auroc_detect_L2L3']:.3f} / {b['auroc_detect_L2L3']:.3f} | {'-' if sw is None else f'{sw:.3f}'} |")
R += ['', '## 읽는 법', '',
      '- 그룹 6개(다리 얽힘 3, 비교군 3)라 구간이 넓다. 모델 순위·조건 차이는 주장할 수 없다.',
      '- 방향 신호: 가림(L1·L2)에서 정확도가 L0보다 크게 낮고, 정답 박스를 줘도 RTMW가 나아지지 않으며(0.539→0.500), 확신 높은 예측에도 상대 혼입이 섞인다.',
      '- 다리 얽힘 그룹이 비교군보다 높게 나온 것은 그룹 구성(시연 대 실전) 영향일 수 있다(조건 혼재, `docs/gap_audit_v78.md`).']
open(B + 'docs/eval_interim_v84.md', 'w', encoding='utf-8').write('\n'.join(R) + '\n')
print('ok', {g: len(v) for g, v in by.items()})
