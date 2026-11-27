"""v96: docs/paper_draft_v96.md from a COPY of docs/paper_draft_v95.md (v95 untouched). Results numbers unchanged (38-group v99).
Literature update of 2026-10-14 (cloud summary 최신_논문_보강_2026-10-14.md): Hudovernik & Skocaj numbers confirmed (2.4, table 0),
Piekarski 2026 heel-hook incidence in the introduction (secondary source; PMC / PubMed / SAGE pages could not be opened from the PC:
403 / cookie wall, not bypassed), MAMMA in 2.3, 2TRAX3 kickboxing and Das et al. in 2.5 / 6.5, DAM4SAM / LiAM-SAM / SAM2MOT / FERA in 8.3,
optional one-line v102 result (V102 below), new change table up front (v95 table kept below it)."""
from pathlib import Path

ROOT = Path('D:/Assign/JIUJITSU')
SRC = ROOT/'docs/paper_draft_v95.md'
DST = ROOT/'docs/paper_draft_v96.md'
V102 = ROOT/'data/derived/two_athlete/followup4_v102/paper_line_v96.txt'     # one or two sentences written after the v102 run


def rep(s, a, b, cnt=1):
    assert a in s, 'ANCHOR MISSING: ' + a[:80]
    return s.replace(a, b, cnt)


def main():
    s = SRC.read_text(encoding='utf-8')
    s = rep(s, '**논문 초안 v95 — 2026-10-14', '**논문 초안 v96 — 2026-10-15')
    v102 = V102.read_text(encoding='utf-8').strip() if V102.exists() else ''
    change = """## v96에서 바뀐 점

| 위치 | 바뀐 내용 |
| --- | --- |
| 1장 | 연구 동기에 Piekarski 등 2026의 힐훅 허용·금지 경기 무릎 부상 비교(1,000경기당 26.5 대 2.2, 약 12배)를 추가. **원문 초록을 PC에서 열지 못해(접근 차단, 우회하지 않음) 2차 출처 기준으로 표시** |
| 2.3절 | MAMMA(2025): 고립된 사람으로 학습한 관절 검출기가 밀착 상호작용에서 관절 주인을 구분하기 어렵다는 지적과 SAM2 마스크 결과 추가. 본 연구와의 차이(평균 오차·3D로만 잼, 관절 소유권을 따로 세지 않음)를 명시 |
| 2.4절·표 0 | Hudovernik·Skočaj 2022 수치를 원문으로 확인해 [확인 필요] 해제(1,248프레임·2,496주석, 학습 2,004/시험 492, AP 0.610 → 0.678, 오연결 0.41%). 0.41%는 좋은 포즈가 나온 프레임의 사람 단위 오연결이라 관절 단위 상대 혼입(21%)과 재는 단위가 다르다는 점을 한 줄로 명시 |
| 2.5절·6.5절 | 킥복싱 2TRAX3(2026) 혼자 차는 킥의 넙다리 각도 오차 중앙값 6.95°(ViTPose-L)를 참고값으로 추가(측정 대상이 달라 직접 비교 아님). 격투 종목 추적+포즈 결합 사례(Das 외 2026)는 수치 없이 인용 |
| 8.3절 | 실패 원인(추적이 제3의 인물로 넘어감)을 최신 추적 연구와 연결: DAM4SAM(방해물 기억), LiAM-SAM(밀착 중 기억 표류·재식별), SAM2MOT(가림 시 ID 맞바꿈), FERA(두 선수와 심판·관중 구분 검출기 부재)""" + \
        ("\n| 8.3절 | 후속 연구 v102(개발 자료, 탐색적) 결과 한두 줄 추가 |" if v102 else '') + """
| 참고문헌 | [2] PMID·PMC 번호 추가, [14]·[33] 확인 표시 해제, [34]–[38] 추가 |
| 숫자 | **결과 숫자는 v95와 같다(38그룹 234장, v99).** |

### v95에서 바뀐 점(이전 판)
"""
    s = rep(s, '## v95에서 바뀐 점\n', change)

    # ---------- 1 introduction ----------
    s = rep(s, '특히 힐훅은\n무릎 손상과 관련해 경기 규정 논의가 이어져 왔으며[2], 이는 하체 동작을 영상으로 정량화하려는 동기가 된다.',
            '특히 힐훅은\n무릎 손상과 관련해 경기 규정 논의가 이어져 왔다. 2021년 Pan IBJJF 노기 대회 분석에서 힐훅을 허용한 경기의 무릎 부상은 1,000경기당 26.5건으로 '
            '금지한 경기(2.2건)의 약 12배였다[2](2차 출처 요약 기준, 원문 초록 미확인). 이는 하체 동작을 영상으로 정량화하려는 동기가 된다.')

    # ---------- 2.3 MAMMA ----------
    s = rep(s, '이웃 프레임의 관절 정보를 모으는 영상 포즈 모델(TAR-ViTPose)[27]이 제안되었다.',
            '이웃 프레임의 관절 정보를 모으는 영상 포즈 모델(TAR-ViTPose)[27]이 제안되었다.\n'
            'MAMMA[34]는 고립된 사람으로 학습한 관절 검출기가 밀착 상호작용에서 관절이 누구의 것인지 구분하기 어렵다고 명시하고, '
            'Harmony4D에서 두 사람 박스가 크게 겹친(IoU > 0.5) 프레임의 2D 관절 오차를 SAM2 마스크로 31.96px에서 18.33px로 줄였다. '
            '즉 밀착 장면의 소유권 문제는 알려져 있으나, 이 연구는 다시점 3D 복원과 평균 위치 오차로만 쟀고 관절이 상대에게 붙은 경우를 따로 세지 않았다.')

    # ---------- 2.4 Hudovernik ----------
    s = rep(s, '이 연구는 스파링 영상 1,248장(선수 2,496명)을 직접 표시해 포즈 추정을 평가했으며,\nViTPose-H의 AP는 0.610에서 주짓수 자료로 미세조정한 뒤 0.678로 올랐고, 사람 단위 추적의 오대응은 0.41%였다.\n'
            '이 0.41%는 사람 전체의 대응 오류이고, 본 연구의 상대 관절 혼입(판정 관절의 21%)은 관절 단위 오류이며 영상·모델·지표가 모두 달라 직접 비교할 수 없다.',
            '이 연구는 스파링 영상 1,248프레임(포즈 주석 2,496개; 학습 2,004·시험 492)을 직접 표시해 포즈 추정을 평가했으며,\nViTPose-H의 AP는 0.610에서 주짓수 자료로 미세조정한 뒤 0.678로 올랐고, '
            '포즈가 다른 사람에게 배정되는 오연결은 0.41%(평균 약 0.1초 지속)였다.\n'
            '단 이 0.41%는 검출기가 좋은 포즈를 낸 프레임만 대상으로 한 포즈(사람) 단위 오연결이어서, 본 연구의 관절 단위 상대 혼입(판정 관절의 21%)과는 재는 단위가 다르며 영상·모델도 달라 직접 비교할 수 없다.')
    s = s.replace('사람 단위 추적의 오연결 0.41% 보고 [확인 필요: 수치는 원문 전문으로 재확인]',
                  '좋은 포즈가 나온 프레임에서 사람 단위 오연결 0.41% 보고(학습 2,004/시험 492)')
    assert '수치는 원문 전문으로 재확인' not in s

    # ---------- 2.5 kickboxing / combat tracking ----------
    s = rep(s, '2D 마커리스 보행 검증에서는 카메라 반대쪽(가려진) 무릎·고관절 각도의 오차 한계가 보이는 쪽의 약 2배였다[24].',
            '2D 마커리스 보행 검증에서는 카메라 반대쪽(가려진) 무릎·고관절 각도의 오차 한계가 보이는 쪽의 약 2배였다[24]. '
            '킥복싱 2TRAX3 연구는 혼자 차는 킥에서 3D 모션캡처 대비 넙다리 각도 오차 중앙값이 ViTPose-L 6.95°였고 다리가 교차할 때 좌우 뒤바뀜을 보정해야 했다고 보고했으나, 상대 선수에 의한 오류는 평가하지 않았다[35]. '
            '격투 종목 영상에서 검출·추적(YOLOv8+DeepSORT)과 포즈(MediaPipe)를 결합한 시도도 있다[36].')

    # ---------- 6.5 knee angle reference ----------
    s = rep(s, '투영각이므로 굴곡각·부하로 해석하지 않는다.',
            '투영각이므로 굴곡각·부하로 해석하지 않는다. 참고로 혼자 움직이는 킥복싱 킥에서는 넙다리 각도 오차 중앙값 6.95°가 보고되었다[35]. '
            '이는 3D 모션캡처 기준의 다른 각도이므로 본 결과(무릎 투영각 9.7°, 상대 관절 사용 시 41.9°)와 직접 비교할 수 없지만, 상대 선수가 없는 조건의 오차 규모를 보여 준다.')

    # ---------- 8.3 future work ----------
    s = rep(s, '따라서 다음 과제는 포즈 모델 교체보다 **두 선수의 정체성 유지**(방해물 인식 기억[33], 포즈 기반 재지정, 소수 클릭 보정[31])이다.',
            '따라서 다음 과제는 포즈 모델 교체보다 **두 선수의 정체성 유지**(방해물 인식 기억[33], 포즈 기반 재지정, 소수 클릭 보정[31])이다. '
            '최근 추적 연구도 같은 지점을 문제로 삼는다. SAM2MOT는 가림 중 SAM2의 신원이 맞바뀌는 문제를 명시했고[26], '
            'DAM4SAM은 비슷한 방해물을 따로 기억해 대상이 옮겨 가는 것을 줄였으며[33], LiAM-SAM은 밀착 중 기억이 표류하는 문제와 재식별을 다뤄 신원 뒤바뀜을 크게 줄였다고 보고했다[37]. '
            '펜싱 연구는 두 선수와 심판·관중을 구분하는 전용 검출기가 아직 없다고 지적했다[38]. 본 연구의 독립 실전 시험에서 가장 큰 실패가 "제3의 인물로 넘어간 추적"이었으므로, '
            '이 기억 관리 방식들이 바로 시험할 후보다.' + (('\n' + v102) if v102 else ''))

    # ---------- references ----------
    s = rep(s, 'Sports Health. 2026;18(4):890–897. doi:10.1177/19417381251400303.',
            'Sports Health. 2026;18(4):890–897. doi:10.1177/19417381251400303. PMID 41549501, PMCID PMC12815628. [부상률 수치는 2차 출처 요약으로 확인, 원문 초록 미확인]')
    s = rep(s, 'Proceedings of the 5th International ACM Workshop on Multimedia Content Analysis in Sports (MMSports \'22), 2022. [확인 필요]',
            'Proceedings of the 5th International ACM Workshop on Multimedia Content Analysis in Sports (MMSports \'22), 2022.')
    s = rep(s, '[33] Videnovic J, Lukežič A, Kristan M. A Distractor-Aware Memory for Visual Object Tracking with SAM2. CVPR 2025. [확인 필요]',
            '[33] Videnovic J, Lukežič A, Kristan M. A Distractor-Aware Memory for Visual Object Tracking with SAM2. CVPR 2025:24255–24264. 확장판 arXiv:2509.13864.\n'
            '[34] Cuevas-Velasquez H, et al. MAMMA: Markerless & Automatic Multi-Person Motion Action Capture. arXiv:2506.13040, 2025. [제목·저자 확인 필요]\n'
            '[35] Duvelek 외. 2TRAX3: markerless kickboxing kinematics against 3D motion capture. Sensors. 2026;26(19):5997. [제목·저자 확인 필요]\n'
            '[36] Das 외. Combat-sports athlete tracking and pose estimation with YOLOv8, DeepSORT and MediaPipe. ISICVA 2025, Springer LNNS, 2026. [본문 미확인, 제목 확인 필요]\n'
            '[37] Francisco G, D\'Amico A, Costantini S, Francesca G, Garattoni L. LiAM-SAM: Lifecycle-Aware Memory for Robust SAM2-Based MOT. arXiv:2609.28078, 2026.\n'
            '[38] FERA: fencing referee assistance (two-fencer pose and action analysis). arXiv:2509.18527, 2025. [제목·저자 확인 필요]')
    DST.write_text(s, encoding='utf-8'); print('written', len(s.splitlines()), 'v102 line' if v102 else 'no v102 line')


if __name__ == '__main__':
    main()
