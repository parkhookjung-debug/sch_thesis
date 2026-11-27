import json
p_in = 'D:/Assign/JIUJITSU/docs/paper_draft_v98b.md'
p_out = 'D:/Assign/JIUJITSU/docs/paper_draft_v98c.md'
sc = json.load(open('D:/Assign/JIUJITSU/data/derived/two_athlete/models_v109/scores.json', encoding='utf-8'))
S, C, AP = sc['summary'], sc['comparisons'], sc['ap']
s = open(p_in, encoding='utf-8').read()
CH = []


def rep(a, b, where, note):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80])
    s = s.replace(a, b, 1); CH.append((where, note))


f3 = lambda x: f'{x:.3f}'
n = lambda x: f'{x:.3f}'.replace('-', '−')

rep('**논문 초안 v98b — 2026-10-23', '**논문 초안 v98c — 2026-10-24', '머리', '판 번호·날짜')

A = 'ViTPose++-H는 CrowdPose로 학습한 판이 아니라 COCO·AIC·MPII 등 6개 자료로 학습한 판이며, 이미 본 자료에서 고른 비교다.\n'
rep(A, A +
    '같은 방식으로 겹침 벤치마크의 최고 설정(BMPv2+)과 3D 사람 모델(SAM 3D Body)도 사후 비교했다(부록 G, 표 G4).\n'
    f"두 모델은 표준 지표 AP가 오르거나(BMPv2+ {f3(AP['bmp_v2'])} → {f3(AP['bmp_v2_plus'])}) RTMW보다 높았지만(SAM 3D Body {f3(AP['sam3d_det'])} 대 {f3(AP['rtmo_rtmw'])}), 소유권+위치 정확도는 RTMW보다 낮았다({f3(S['bmp_v2_plus']['accuracy'])}, {f3(S['sam3d_det']['accuracy'])}).\n"
    f"SAM 3D Body는 상대 혼입이 적은 경향이었지만(검출 박스 {f3(S['sam3d_det']['swap'])} 대 {f3(S['rtmo_rtmw']['swap'])}, 차이의 95% 구간 {n(C['swap|sam3d_det']['lo'])}–{n(C['swap|sam3d_det']['hi'])}), 위치 이탈이 커서({f3(S['sam3d_det']['drift'])} 대 {f3(S['rtmo_rtmw']['drift'])}) 정확도가 낮았다.\n",
    '6.11절 끝', 'BMPv2+·SAM 3D Body 사후 비교 세 문장(AP는 오르거나 높아도 정확도 낮음, SAM 3D Body 혼입 감소 경향은 구간이 0 포함, 위치 이탈 큼)')

B = '미리 고정한 외부 시험으로는, Harmony4D 그래플링 16시퀀스에서 v101 고정 방법이 키프레임 추적보다 정확도가 +6.1 – +22.1%p 높았다(의사 정답, 1회 채점).\n'
rep(B, B + '\n**8.6 3D 몸 모델로 소유권 판단.** 사후 비교(6.11절, 부록 G)에서 몸 전체를 3D로 맞추는 SAM 3D Body는 상대 혼입이 적은 경향을 보였다. 3D 몸 모델의 결과를 2D 관절의 소유권 판단에 쓰는 방법은 향후 연구로 남긴다.\n',
    '8.6절(새 항목)', '"3D 몸 모델로 소유권 판단" 한 줄')

rows = [('bmp_v2', 'BMPv2(기존, 자체 검출기)', 'rtmo_rtmw', None), ('bmp_v2_plus', 'BMPv2+*(자체 검출기)', 'rtmo_rtmw', 'acc|bmp_v2_plus'),
        ('sam3d_gt', 'SAM 3D Body*(정답 박스)', 'rtmw_gtbox', 'acc|sam3d_gt'), ('sam3d_det', 'SAM 3D Body*(RTMO-L 박스)', 'rtmo_rtmw', 'acc|sam3d_det'),
        ('sam3d_bmpmask', 'SAM 3D Body*(BMPv2 박스+마스크)', 'rtmo_rtmw', 'acc|sam3d_bmpmask')]
t = ['', '표 G4. 겹침 벤치마크 최고 설정(BMPv2+)과 3D 사람 모델(SAM 3D Body)의 사후 비교(* = 사후 추가; 기준은 정답 박스 조건이면 RTMW 정답 박스, 나머지는 RTMW)', '',
     '| 모델(입력) | 정확도 (95% CI) | 위치만 | 상대 혼입 | 위치 이탈 | 누락 | L2 상대 혼입 | AP | 기준 − 모델 (95% 구간, Holm p) |',
     '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
for m, lab, base, k in rows:
    x = S[m]; ap = f3(AP[m]) if m in AP else '—'
    cmp = '—' if k is None else f"+{f3(C[k]['diff'])} ({f3(C[k]['lo'])} – {f3(C[k]['hi'])}, {'< 0.001' if C[k]['p_holm'] < 0.001 else f3(C[k]['p_holm'])})"
    t.append(f"| {lab} | {f3(x['accuracy'])} ({f3(x['ci'][0])}–{f3(x['ci'][1])}) | {f3(x['position_only'])} | {f3(x['swap'])} | {f3(x['drift'])} | {f3(x['missing'])} | {f3(x['occ']['L2']['swap'])} | {ap} | {cmp} |")
sw = lambda k, lab: f"{lab} {n(C[k]['diff'])} ({n(C[k]['lo'])} – {n(C[k]['hi'])})"
note = ('\n상대 혼입 비율의 차이(새 조건 − 기준, 음수 = 감소, 짝지은 그룹 bootstrap 2,000회): '
        + ', '.join([sw('swap|bmp_v2_plus', 'BMPv2+ − BMPv2'), sw('swap|sam3d_gt', 'SAM 3D Body(정답 박스) − RTMW(정답 박스)'),
                     sw('swap|sam3d_det', 'SAM 3D Body(RTMO-L 박스) − RTMW'), sw('swap|sam3d_bmpmask', 'SAM 3D Body(BMPv2 박스+마스크) − BMPv2')])
        + '. 네 구간 모두 0을 포함했다.\n')
intro = ('\n이 표의 규칙 문서는 models_plan_v109(2026-10-24 저장, 실행 전 보완 4건 포함)다. BMPv2+는 BMPv2 반복 뒤 PMPose-B를 한 번 더 돌리는 설정이다(BBoxMaskPose v2 논문 3.3절).\n'
         'BMPv2 최종 마스크가 다각형으로 바뀌지 않는 인스턴스 4개는 박스를 채운 마스크로 대신했다.\n'
         'SAM 3D Body는 공식 코드와 승인된 공개 가중치(dinov3판)를 썼고, 2D 관절은 MHR70 출력의 고관절·무릎·발목을 COCO 정의에 맞췄다.\n'
         'SAM 3D Body는 관절 신뢰도를 내지 않아 모든 관절 점수를 1.0으로 두었다. 그래서 관절 문턱은 영향이 없고, AP는 검출 점수로만 순위를 매긴다(정답 박스 조건은 AP 생략).\n'
         'BMPv2 재실행은 저장된 결과와 관절 좌표·사람 수가 같았다.\n')
s = s.rstrip('\n') + '\n' + intro + '\n'.join(t) + '\n' + note
CH.append(('부록 G', '표 G4(BMPv2+, SAM 3D Body 3조건)와 규칙·설정 설명, 상대 혼입 차이 추가'))
log = ('### v98c에서 바뀐 점\n\n| 위치 | 바뀐 내용 |\n| --- | --- |\n' + '\n'.join(f'| {w} | {x} |' for w, x in CH) +
       '\n\n초록과 결론은 바꾸지 않았다. 기존 숫자와 인용 번호는 v98b와 기계 대조로 바뀌지 않았음을 확인했다.\n\n')
rep('### v98b에서 바뀐 점\n', log + '### v98b에서 바뀐 점\n', '부록 D', 'v98c 변경 기록')
open(p_out, 'w', encoding='utf-8').write(s)
for w, x in CH: print(w, '|', x)
