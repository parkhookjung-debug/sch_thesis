"""v97b: docs/paper_draft_v97b.md from a COPY of docs/paper_draft_v97.md (v97 untouched). Main results unchanged.
Bibliography/body numbers aligned with the source-checked table (docs/references_verified_v97b.md), 3.1 ethics placeholder resolved,
run environment filled (revision hash left [미기입] until submission), annotator experience filled (no names)."""
import re
from pathlib import Path

ROOT = Path('D:/Assign/JIUJITSU')
SRC = ROOT/'docs/paper_draft_v97.md'
DST = ROOT/'docs/paper_draft_v97b.md'
FIXES = []


def rep(s, a, b, note=None):
    assert a in s, 'ANCHOR MISSING: ' + a[:90]
    if note: FIXES.append(note)
    return s.replace(a, b, 1)


def main():
    s = SRC.read_text(encoding='utf-8')
    s = rep(s, '**논문 초안 v97 — 2026-10-17', '**논문 초안 v97b — 2026-10-17')
    s = rep(s, '## v97에서 바뀐 점\n', """## v97b에서 바뀐 점

| 위치 | 바뀐 내용 |
| --- | --- |
| 1·2·4·5·6·7장 | 원문 확인표(`docs/references_verified_v97b.md`)에 맞춰 인용 문장의 숫자·표현을 고침(목록은 표 아래) |
| 3.1절 | 원 게시자 권리·연구윤리 확인 표시를 지도교수 확인 내용으로 바꿈 |
| 4장 | 주석자 경력 기입(실명 없음) |
| 재현성 | 실행 환경 기입, 최종 주석 revision 해시는 제출 직전 기입 |
| 참고문헌 | [24]·[48]–[70] 서지를 원문 확인값으로 바꾸고, 확인된 항목의 [확인 필요] 표시를 지움 |
| 숫자 | **본 결과 숫자는 v97과 같다.** |

### v97에서 바뀐 점(이전 판)
""")

    # ---- body numbers / wording (table values) ----
    s = rep(s, '2009년 노기 세계선수권 분석에서 부상은 1,000노출당 38.6건이었고 무릎이 가장 흔한 부위 중 하나였으며[48]',
            '2009년 노기 세계선수권 분석에서 부상은 1,606 노출 중 62건(1,000노출당 38.6건)이었고 무릎(1,000노출당 7.5건)이 팔꿈치와 함께 가장 많았으며[48]',
            '1장 Kreiswirth: "무릎이 가장 흔한 부위 중 하나" → "무릎 7.5/1,000 노출, 팔꿈치와 공동 최다", 1,606 노출 중 62건 추가')
    s = rep(s, '프로 선수 부상 215건 중 무릎이 32.6%였다는 보고도 있다[50]',
            '프로 선수 115명 중 85.2%가 부상을 경험했고 부상 215건 중 무릎이 70건(32.6%)이었다는 보고도 있다[50]', '1장 Nery: 115명·85.2%·70건 추가')
    s = rep(s, 'IBJJF는 2021년 1월부터 갈색·검은띠 성인 노기 경기에서 힐훅과 니 리핑을 허용했다[51][52](수치·조항은 원문 대조 전).',
            'IBJJF는 2021년 1월 1일부터 갈색·검은띠 성인 노기 경기에서 힐훅과 니 리핑을 허용했다[51]. 노기 경기 26경기(52명)를 분석한 연구에서는 하체 서브미션 시도가 포지션 우위와 관련이 없었다(r = −0.21)[52].',
            '1장 IBJJF·Spanias: [52]를 규정 근거에서 빼고 Spanias의 실제 내용(26경기 52명, 하체 서브미션과 포지션 우위 r = −0.21)으로 고침, "원문 대조 전" 문구 삭제')
    s = rep(s, '레슬링 결승 영상 1,763장에서 MediaPipe는 하지 관절의 10–12%를 검출하지 못하거나 실제 선수 위치와 어긋났고[53]',
            '올림픽 레슬링 결승 영상 1,763장에서는 하지 관절의 10–12%가 식별되지 않았고 일부 랜드마크가 실제 선수 위치와 맞지 않았다고 보고되었으며[53]',
            '1장 Latyshev: "MediaPipe가 10–12%를 검출하지 못하거나 어긋남" → "하지 미식별 10–12%, 일부 랜드마크 위치 불일치(서술)", 올림픽 결승 명시')
    s = rep(s, 'OpenPose가 두 사람에 걸쳐 한 선수의 관절을 만드는 실패가 109건 중 45건 관찰되었다[54]',
            '럭비 태클 분석에서는 OpenPose가 한 선수의 키포인트를 두 사람에 걸쳐 만드는 문제가 서술되었고 109건 중 45건에서 분석이 실패했다[54]',
            '1장 Martin: "두 사람 걸침 실패가 109건 중 45건" → 두 사람 걸침은 서술, 109건 중 45건은 실행 실패로 분리(럭비 태클 명시)')
    s = rep(s, '스키 낙상 장면에서는 PCK가 0.91에서 0.51로 떨어졌다[56]',
            '균형을 잃거나 넘어지는 장면에서는 PCK@0.2가 0.91에서 0.51로 떨어졌다(DCPose)[56]', '1장 Zwölfer: "스키 낙상 PCK" → "넘어짐 장면 PCK@0.2(DCPose)"')
    s = rep(s, 'OKS-net은 예측 OKS를 학습하며 Swap(1.1%)·Inversion(2.3%) 오류를 분석했고[57]',
            '포즈 품질을 예측하는 연구는 HRNet-W32 예측에서 Swap 1.1%·Inversion 2.3% 오류를 보고하고, 이런 포즈도 예측 OKS가 높게 나온다고 지적했으며[57]',
            '2.3 Zhao: "OKS-net" 명칭 → 원 제목 기준 서술, "예측 OKS가 높음" 추가')
    s = rep(s, 'PoseTrack21은 관절별 가림 표시와 관절 단위 추적 지표를 제공해 본 연구와 가장 가까운 선례다[58].',
            'PoseTrack21은 관절별 가림 표시와 관절 단위 추적 지표를 제공해 본 연구와 가장 가까운 선례이지만, 한 프레임 안의 소유권 오류는 따로 세지 않는다[58].',
            '2.3 Döring: "프레임 안 소유권 오류는 따로 세지 않음" 추가')
    s = rep(s, '같은 그룹 안 관절은 서로 독립이 아니어서 독립 가정의 표준오차가 크게 과소평가될 수 있고[60], \n            '.replace('\n            ', ''), '같은 그룹 안 관절은 서로 독립이 아니어서 군집 표준오차가 단순 표준오차의 3배를 넘을 수 있고[60], ',
            '5장 Miller: "크게 과소평가" → "군집 표준오차가 단순 표준오차의 3배 넘게"') if False else s
    s = rep(s, '독립 가정의 표준오차가 크게 과소평가될 수 있고[60]', '군집 표준오차가 단순 표준오차의 3배를 넘을 수 있고[60]',
            '5장 Miller: "크게 과소평가" → "군집 표준오차가 단순 표준오차의 3배 넘게"')
    s = rep(s, '모델 순위도 표본에 따라 쉽게 바뀌므로[61]', '모델 순위도 표본에 따라 쉽게 바뀌므로(재표집에서 1위가 유지된 비율 21% 사례)[61]', '5장 Maier-Hein: 1위 유지 21% 추가')
    s = rep(s, '동물 포즈 연구에서도 발이 좌우로 뒤바뀐 예측의 신뢰도가 0.98–1.00으로 높게 나왔고[64]',
            '동물 포즈 연구에서도 발이 뒤바뀐 5프레임에서 신뢰도가 0.98–1.00으로 높게 나왔고(신뢰도–오차 상관 r = −0.47)[64]',
            '6.6 Biderman: "좌우로 뒤바뀐" → "발이 뒤바뀐 5프레임", r = −0.47 추가')
    s = rep(s, '가림의 영향이 가려진 관절에만 머물지 않고 주변 관절로 퍼진다는 보고[66]',
            '허벅지를 가리면 발목 오차가 커지는 등 가림의 영향이 가려진 관절에만 머물지 않고 주변 관절로 퍼진다는 보고[66]', '7장 Kocabas: 허벅지 가림 → 발목 오차 예시 추가')
    s = rep(s, '다중 작업자 낙상 탐지 연구가 OpenPose가 신체 부위를 다른 사람에게 붙이는 문제를 서술했다[67]',
            '지하공동구 다중 작업자 낙상 검출 연구가 OpenPose가 신체 부위를 다른 작업자에게 할당하는 문제를 서술했다(낙상 F1 YOLOv8-pose 0.71 대 OpenPose 0.23)[67]',
            '2.1 김정수: 지하공동구·F1 0.71 대 0.23 추가')
    s = rep(s, '주짓수 띠별 부상 조사(n=104)[68], 유도 185경기 영상 분석[69]',
            '주짓수 수련자의 띠별 부상 조사(성인 남성 104명, 퍼플·블랙에서 무릎 염좌가 더 많음)[68], 국제유도대회 185경기 영상 수동 분석[69]', '2.1 박재용·김태완: 표 내용으로 구체화')
    s = rep(s, '스쿼트 무릎각의 MediaPipe·Kinovea 비교(ICC > 0.89)[70]', '딥 스쿼트 자세의 MediaPipe·Kinovea 비교(13명, 모든 ICC(3,1) > 0.89)[70]', '2.1 Qiu: 13명·ICC(3,1) 명시')

    # ---- 3.1 ethics placeholder ----
    s = rep(s, '[확인 예정: 원 게시자 권리·출처 표기, 연구윤리 검토 필요 여부].',
            '지도교수 확인 결과, CC 영상과 ViCoS 그림은 출처를 표기하면 사용할 수 있고 별도 연구윤리 심의는 필요하지 않다(연구윤리 절).')
    # ---- 4: annotators ----
    s = rep(s, '주석자: 1차 1명, 2차 1명(확보, 2026-10-08) [입력 예정: 경력].',
            '주석자: 1차 1명(저자 본인, 주짓수 수련 4년, 블루벨트), 2차 1명(주짓수 경력 6년 선수; 확보 2026-10-08).')
    # ---- reproducibility ----
    s = rep(s, '[입력 예정: 최종 주석 revision 해시, 실행 환경].',
            '실행 환경: Windows 11 Home(빌드 26300), Intel Core Ultra 9 275HX, RAM 32GB, NVIDIA GeForce RTX 5070 Laptop GPU 8GB(드라이버 610.74). '
            'Python 3.11.9. 주 추론(RTMO·RTMW): onnxruntime 1.30.0(CPU), OpenCV 5.0.0, NumPy 2.4.6. ViTPose: PyTorch 2.11.0+cu128, transformers 4.57.6. '
            'PMPose·BBoxMaskPose: PyTorch 2.1.2(CPU), mmpose(BBoxMaskPose 저장소 내장본). 후속 탐색의 SAM 2: ultralytics 8.4.147. 최종 주석 revision 해시: [미기입: 제출 직전 기입].')

    # ---- references ----
    refs = {
        '[24]': '[24] Wade L, Needham L, Evans M, McGuigan P, Colyer S, Cosker D, Bilzon J. Examination of 2D frontal and sagittal markerless motion capture: Implications for markerless applications. PLoS ONE. 2023;18(11):e0293917.',
        '[40]': '[40] Khirodkar R, Chari V, Agrawal A, Tyagi A. Multi-Instance Pose Networks: Rethinking Top-Down Pose Estimation. ICCV 2021. arXiv:2101.11223. [겹침 67%·0.8% 원문 쪽 확인 필요]',
        '[44]': '[44] Gomez LF, Fierrez J, Daza R, Tolosana R, Morales A, Garrido G, Rueda J, Navarro E. VideoRun2D Demo: Markerless Body Tracking for Biomechanical Analysis of Running. arXiv:2608.19480, 2026. [좌우 혼동 서술 원문 쪽 확인 필요]',
        '[45]': '[45] Liu W, Tan J, Lan G, Li A, Li D, Zhao L, Yuan X, Dong N. Benchmarking Fish Dataset and Evaluation Metric in Keypoint Detection. arXiv:2405.12476, 2024.',
        '[48]': '[48] Kreiswirth EM, Myer GD, Rauh MJ. Incidence of Injury Among Male Brazilian Jiujitsu Fighters at the World Jiu-Jitsu No-Gi Championship 2009. J Athl Train. 2014;49(1):89–94. doi:10.4085/1062-6050-49.1.11.',
        '[49]': '[49] Moriarty C, Charnoff J, Felix ER. Injury rate and pattern among Brazilian jiu-jitsu practitioners: A survey study. Phys Ther Sport. 2019;39. doi:10.1016/j.ptsp.2019.06.012. [쪽수 확인 필요]',
        '[50]': '[50] Nery, Pelegrina Junior, Saragiotto, Scoz, Marson, Mendes, Ferreira, Amorim. Prevalence and Profile of Musculoskeletal Injuries in High-Performance Professional Brazilian Jiu-Jitsu Athletes. Open Sports Sci J. 2023;16. doi:10.2174/1875399X-v15-e221226-2022-23.',
        '[51]': '[51] International Brazilian Jiu-Jitsu Federation (IBJJF). New rules updates. https://ibjjf.com/news/new-rules-updates (2021-01-01 시행).',
        '[52]': '[52] Spanias C, Kirk C, Øvretveit K. Position before submission? Techniques and tactics in competitive no-gi Brazilian jiu-jitsu. Rev Artes Marciales Asiáticas. 2022;17(2):130–139. doi:10.18002/rama.v17i2.7410.',
        '[53]': '[53] Latyshev MV, Rybak LO, Shtanahei DV, Volskyi DS, Omelchuk MK. Modern technologies for determining body links of wrestlers. Martial Arts (Єдиноборства). 2023;4(30):49–58.',
        '[54]': '[54] Martin Z, Hendricks S, Patel A. Automated Tackle Injury Risk Assessment in Contact-Based Sports – A Rugby Union Example. CVPR Workshops 2021:4594–4603. doi:10.1109/CVPRW53098.2021.00517.',
        '[55]': '[55] Aulton C, Wakili L, Strafford BW, Davids K, Chiu C-Y, et al. The Application of Deep Learning Human Pose Estimation in Sport: A Systematic Review. Sports Med Open. 2025;11:155. doi:10.1186/s40798-025-00953-3.',
        '[56]': '[56] Zwölfer M, Heinrich D, Schindelwig K, Wandt B, Rhodin H, Spörri J, Nachbauer W. Improved 2D Keypoint Detection in Out-of-Balance and Fall Situations. arXiv:2112.12193, 2021.',
        '[57]': '[57] Zhao L, Xu J, Gong C, Yang J, Zuo W, Gao X. Learning to Acquire the Quality of Human Pose Estimation. IEEE Trans Circuits Syst Video Technol. 2020. doi:10.1109/TCSVT.2020.3005522.',
        '[58]': '[58] Döring A, Chen D, Zhang S, Schiele B, Gall J. PoseTrack21: A Dataset for Person Search, Multi-Object Tracking and Multi-Person Pose Tracking. CVPR 2022:20963–20972.',
        '[60]': '[60] Miller E. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. arXiv:2411.00640, 2024.',
        '[61]': '[61] Maier-Hein L, Eisenmann M, Reinke A, et al. Why rankings of biomedical image analysis competitions should be interpreted with care. Nat Commun. 2018;9:5217.',
        '[62]': '[62] Tschirschwitz D, Rodehorst V. KαLOS finds Consensus: A Meta-Algorithm for Evaluating Inter-Annotator Agreement in Complex Vision Tasks. arXiv:2603.27197, 2026. [저자 머리글자 확인 필요]',
        '[63]': '[63] Gebru T, Morgenstern J, Vecchione B, Vaughan JW, Wallach H, Daumé III H, Crawford K. Datasheets for Datasets. Commun ACM. 2021;64(12):86–92.',
        '[64]': '[64] Biderman D, Whiteway MR, Hurwitz C, et al. Lightning Pose: improved animal pose estimation via semi-supervised learning, Bayesian ensembling and cloud-native open-source tools. Nat Methods. 2024;21(7):1316–1328. doi:10.1038/s41592-024-02319-1.',
        '[65]': '[65] Dai Y, Wang X, Gao L, Song J, Shen HT. RSGNet: Relation based Skeleton Graph Network for Crowded Scenes Pose Estimation. AAAI 2021. [쪽수 확인 필요]',
        '[66]': '[66] Kocabas M, Huang C-HP, Hilliges O, Black MJ. PARE: Part Attention Regressor for 3D Human Body Estimation. ICCV 2021. [쪽수 확인 필요]',
        '[67]': '[67] 김정수. 딥러닝 자세 추정 모델을 이용한 지하공동구 다중 작업자 낙상 검출 모델 비교. 한국재난정보학회 논문집. 2024;20(2):302–314. doi:10.15683/kosdi.2024.6.30.302.',
        '[68]': '[68] 박재용, 이정우, 송영주. 브라질리언 주짓수 수련자의 벨트 레벨에 따른 상해, 회복 및 예방 행동 분석. Journal of Sport and Dance Science. 2025;5(2):103–111. doi:10.54109/jsds.2025.5.2.9.',
        '[69]': '[69] 김태완, 배상일, 이태현, 김영훈, 김성연. 2017-2019 국제유도대회 영상분석을 통한 국내 유도선수의 경기력 향상방안연구. 한국스포츠학회지. 2020;18(4):1009–1016. doi:10.46669/kss.2020.18.4.091.',
        '[70]': '[70] Qiu X, Liu Y, Park D-S. A Direct Comparison Between Kinovea and a MediaPipe-Based Markerless Pose Estimation System for Deep Squat Posture Analysis. Phys Ther Rehabil Sci. 2026;15(1):46–56. doi:10.14474/ptrs.2026.15.1.46.',
    }
    lines = s.split('\n')
    for i, ln in enumerate(lines):
        for k, v in refs.items():
            if ln.startswith(k + ' '): lines[i] = v
    s = '\n'.join(lines)
    s = s.replace('Fabbri M, Lanzi F, Calderara S, Palazzi A, Vezzani R, Cucchiara R. Learning to Detect and Track Visible and Occluded Body Joints in a Virtual World (JTA). ECCV 2018.',
                  'Fabbri M, Lanzi F, Calderara S, Palazzi A, Vezzani R, Cucchiara R. Learning to Detect and Track Visible and Occluded Body Joints in a Virtual World (JTA). ECCV 2018.')
    # change-list of corrected numbers into the v97b table
    s = s.replace('### v97에서 바뀐 점(이전 판)\n', '고친 인용 문장:\n' + '\n'.join(f'- {x}' for x in FIXES) + '\n\n### v97에서 바뀐 점(이전 판)\n', 1)
    DST.write_text(s, encoding='utf-8')
    rest = re.findall(r'\[[^\[\]]*(?:확인 필요|원문 대조 필요)[^\[\]]*\]', s)
    print('written', len(s.splitlines()), 'remaining checks', len(rest)); print('\n'.join(FIXES))


if __name__ == '__main__':
    main()
