"""v98j: add the v114 result (real clicks, new matches) to a copy of v98i (v98i untouched). Each replacement must match exactly once."""
from pathlib import Path

D = Path('D:/Assign/JIUJITSU/docs'); s = (D/'paper_draft_v98i.md').read_text(encoding='utf-8')
R = [
 ('**논문 초안 v98i — 2026-10-29', '**논문 초안 v98j — 2026-10-31'),
 # abstract (Korean)
 ('실제 사용자 입력과 새 경기에서의 효과는 독립 확인이 필요하다.',
  '그러나 실제 사용자 클릭과 새 경기 8그룹의 눈가림 판정에서는 상대 혼입이 줄지 않았다(0.320 → 0.348, 차이 +0.029, 95% 구간 −0.003 – +0.058).'),
 # abstract (English): still said no criterion was passed
 ('Follow-up tracking and mask methods improved development data but passed no pre-registered criterion.',
  'Start-mask correction with simulated clicks improved development data, but real user clicks on eight new-match groups did not reduce opponent swaps in blinded judgment (0.320 to 0.348; difference +0.029, 95% interval −0.003 to +0.058).'),
 # section 8.5 lead
 ('아래는 모두 **이미 여러 번 본 개발 자료**(YouTube 25그룹, 실전 G71–G80, Harmony4D 의사 정답)에서 얻은 탐색적 수치다.',
  '아래는 마지막 v114 문단을 빼면 모두 **이미 여러 번 본 개발 자료**(YouTube 25그룹, 실전 G71–G80, Harmony4D 의사 정답)에서 얻은 탐색적 수치다.'),
 ('새 독립 자료에서 시험하는 것이다.', '새 독립 자료에서 시험하는 것이다. 그 시험 결과는 이 절 끝의 v114 문단에 있다.'),
 # conclusion
 ('개발 자료에서만 본 탐색적 결과다(8.5절).',
  '개발 자료에서만 본 탐색적 결과다(8.5절). 모의 클릭의 개선은 실제 사용자 클릭과 새 경기 8그룹에서는 확인되지 않았다.'),
]
for a, b in R:
    assert s.count(a) == 1, ('not unique/missing', a[:60]); s = s.replace(a, b)
v118 = '이 수치는 사후 진단이며 검정이 아니다.'
assert s.count(v118) == 1
s = s.replace(v118, v118 + '\n\n'
 '시작 보정을 실제 사람 입력으로 확인한 시험(v114)은 기준을 통과하지 못했다. 이 시험만 개발 자료가 아니라 새 경기 8그룹(G81–G88)이다. 사용자가 같은 시작 장면에서 박스만 그린 조건과 박스에 선수당 최대 5회 클릭을 더한 조건을 비교했고, 출력 점의 주인은 방법을 숨긴 채 사람이 판정했다. '
 '판정 혼입률은 0.320에서 0.348로 줄지 않았다(차이 +0.029, 95% 구간 −0.003 – +0.058, 기준은 상한 < 0). 누락 비율은 0.227에서 0.208로 조금 줄었고, "둘 다 아님"은 두 조건 모두 1.1%였다. 8그룹 중 2그룹에서만 혼입이 줄었다. '
 '작업은 그룹당 26–73초, 선수당 평균 3.6회 클릭이었고, 16개 선수 시작 중 8개에 실패 표시가 붙었다. G87은 저장된 박스와 자동 검출 박스의 겹침이 약 0.4로 낮았다.\n\n'
 '따라서 모의 클릭의 개선은 실제 입력으로는 확인되지 않았다. 다만 이 지표는 출력 점에 대한 사람 판정이라 v116의 좌표 채점 수치와 직접 비교할 수 없고, 위치 정확도도 확인하지 않았다. 8그룹이라 작은 효과를 가려낼 힘도 약하다.')
lim = '- **향후 연구(8장)**:'
assert s.count(lim) == 1
s = s.replace(lim, '- **실사용 시험(v114)**: 새 경기 8그룹뿐이고 클릭과 판정을 모두 사용자 1인이 했다. 좌표 정답이 없어 위치 정확도는 평가하지 않았다. G81–G88은 이제 결과를 보았으므로 최종 시험 자료로 다시 쓸 수 없다.\n' + lim)
row = s[s.index('| v118 | 붙여넣기 학습'):]; row = row[:row.index('\n') + 1]
s = s.replace(row, row + '| v114 | 실제 사용자 시작 보정(박스만 대 박스 + 최대 5클릭), 새 경기 G81–G88, 눈가림 사람 판정 640문항 | followup11_plan_v114 (10/25, 부록 1·2) | 판정 혼입률 차이 구간 상한 < 0 | 미통과(0.320 → 0.348, +2.9%p, 구간 −0.3 – +5.8%p; 누락 0.227 → 0.208; 실패 표시 8/16; 판정형 지표라 v116과 직접 비교 불가) |\n')
log = '### v98i에서 바뀐 점'
assert s.count(log) == 1
s = s.replace(log, '### v98j에서 바뀐 점\n\n| 위치 | 바뀐 내용 |\n| --- | --- |\n'
 '| 초록·Abstract | "독립 확인이 필요하다"를 v114 결과 한 문장으로 교체. Abstract의 "no pre-registered criterion" 문장도 함께 수정 |\n'
 '| 8.5절 | 머리말에 v114 예외 표시, 교훈 뒤 한 문장, 끝에 v114 결과 두 문단 |\n'
 '| 9장 | 실사용 시험 한계(G81–G88 재사용 불가) |\n'
 '| 10장 | 모의 클릭의 개선이 실제 입력으로 확인되지 않았다는 한 문장 |\n'
 '| 부록 E | v114 행 |\n\n'
 '근거: docs/followup11_results_v114.md. 기존 숫자는 그대로다.\n\n' + log, 1)
(D/'paper_draft_v98j.md').write_text(s, encoding='utf-8'); print('ok', len(s))
