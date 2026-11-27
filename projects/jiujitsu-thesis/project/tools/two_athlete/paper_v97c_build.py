"""v97c: docs/paper_draft_v97c.md from a COPY of docs/paper_draft_v97b.md (v97b untouched). Main results unchanged.
Remaining references checked against original pages (cloud; docs/references_verified_v97c.md): bibliographies replaced,
body wording aligned with the sources, 2.4 dataset scene composition corrected. ViTPose split: [18] ViTPose (NeurIPS 2022) and new
[71] ViTPose++ (TPAMI 2024) appended at the end so no other reference number shifts."""
import re
from pathlib import Path

ROOT = Path('D:/Assign/JIUJITSU')
SRC = ROOT/'docs/paper_draft_v97b.md'
DST = ROOT/'docs/paper_draft_v97c.md'
CHANGED = []


def rep(s, a, b, note):
    assert a in s, 'ANCHOR MISSING: ' + a[:90]
    CHANGED.append(note)
    return s.replace(a, b, 1)


REFS = {
    '[5]': 'Lu P, Jiang T, Li Y, Li X, Chen K, Yang W. RTMO: Towards High-Performance One-Stage Real-Time Multi-Person Pose Estimation. CVPR 2024:1491–1500. arXiv:2312.07526.',
    '[6]': 'Jiang T, Xie X, Li Y. RTMW: Real-Time Multi-Person 2D and 3D Whole-body Pose Estimation. arXiv:2407.08634, 2024.',
    '[7]': 'Yang Z, Zeng A, Yuan C, Li Y. Effective Whole-body Pose Estimation with Two-stages Distillation. ICCV Workshops 2023:4212–4222. doi:10.1109/ICCVW60793.2023.00455. arXiv:2307.15880.',
    '[8]': 'Li J, Wang C, Zhu H, Mao Y, Fang H-S, Lu C. CrowdPose: Efficient Crowded Scenes Pose Estimation and a New Benchmark. CVPR 2019:10863–10872. arXiv:1812.00324.',
    '[9]': 'Zhang S-H, Li R, Dong X, et al. Pose2Seg: Detection Free Human Instance Segmentation. CVPR 2019:889–898. arXiv:1803.10683. (OCHuman 자료 공개)',
    '[13]': 'Jocher G, Qiu J. Ultralytics YOLO11 [software]. Version 11.0.0. 2024. https://github.com/ultralytics/ultralytics (AGPL-3.0).',
    '[15]': 'Fieraru M, Zanfir M, Oneata E, Popa A-I, Olaru V, Sminchisescu C. Three-Dimensional Reconstruction of Human Interactions. CVPR 2020:7214–7223.',
    '[16]': 'Yin Y, Guo C, Kaufmann M, Zarate JJ, Song J, Hilliges O. Hi4D: 4D Instance Segmentation of Close Human Interaction. CVPR 2023:17016–17027.',
    '[17]': 'Khirodkar R, Song J-T, Cao J, Luo Z, Kitani K. Harmony4D: A Video Dataset for In-The-Wild Close Human Interactions. NeurIPS 2024 Datasets and Benchmarks Track:107270–107285. doi:10.52202/079017-3407. arXiv:2410.20294.',
    '[18]': 'Xu Y, Zhang J, Zhang Q, Tao D. ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation. NeurIPS 2022:38571–38584. arXiv:2204.12484.',
    '[20]': 'Purkrabek M, Kolomiiets C, Matas J. BBoxMaskPose v2: Expanding Mutual Conditioning to 3D. arXiv:2601.15200, 2026.',
    '[21]': 'Khoiee HFZ, Labbé D, Romeas T, Faubert J, Andrews S. Multi-person Physics-based Pose Estimation for Combat Sports. CVPR Workshops 2025:5832–5841. arXiv:2504.08175.',
    '[22]': 'Miyaguchi A, Moutahir J, Sutar T. Annotation Techniques for Judo Combat Phase Classification from Tournament Footage. arXiv:2412.07155, 2024.',
    '[23]': 'Yeung C, Suzuki T, Tanaka R, Yin Z, Fujii K. AthletePose3D: A Benchmark Dataset for 3D Human Pose Estimation and Kinematic Validation in Athletic Movements. CVPR Workshops 2025:5945–5956. arXiv:2503.07499.',
    '[25]': 'Fan C, Chowdhury T. When Pose Estimation Fails: Measuring Occlusion for Reliable Multimodal Interaction. ICMI Companion \'25, ACM 2025:58–64. doi:10.1145/3747327.3763043.',
    '[26]': 'Jiang J, Wang Z, Zhao M, Li Y, Jiang D. SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation. AAAI 2026;40(7):5388–5396. doi:10.1609/aaai.v40i7.37455. arXiv:2504.04519.',
    '[29]': 'Yoma M, Llurda-Almuzara L, Herrington L, Jones R. Reliability and validity of lower extremity and trunk kinematics measured with markerless motion capture during sports-related and functional tasks: A systematic review. J Sports Sci. 2025;43(17):1703–1730. doi:10.1080/02640414.2025.2518359.',
    '[32]': 'Ravi N, Gabeur V, Hu Y-T, et al. SAM 2: Segment Anything in Images and Videos. ICLR 2025:28085–28128. arXiv:2408.00714.',
    '[34]': 'Cuevas Velasquez H, Yiannakidis A, Shin S, Becherini G, Höschle M, Tesch J, Obersat T, Alexiadis T, Halilaj E, Black MJ. MAMMA: Markerless Accurate Multi-person Motion Acquisition. CVPR 2026:7175–7186. arXiv:2506.13040v4.',
    '[35]': 'Duvelek S, Hoelbling DP, Breiteneder R, Mitter B, Baranyi R, Grechenig T. Validation of Pose Estimation Models for Automated Kickboxing Technique Analysis Using 2TRAX3. Sensors. 2026;26(19):5997. doi:10.3390/s26195997.',
    '[36]': 'Das S, Gogi VJ, Shah A. Validity of a Computer Vision-Based Framework for the Detection, Tracking, and Scoring of Fighters in Combat Sports. ISICVA 2025, LNNS, Springer 2026:190–201. doi:10.1007/978-3-032-28206-4_16.',
    '[38]': 'Chen Z, Wang Z. FERA: Foil Fencing Referee Assistant Using Pose-Based Multi-Label Move Recognition and Rule Reasoning. arXiv:2509.18527v1, 2025.',
    '[40]': 'Khirodkar R, Chari V, Agrawal A, Tyagi A. Multi-Instance Pose Networks: Rethinking Top-Down Pose Estimation. ICCV 2021:3122–3131. arXiv:2101.11223.',
    '[41]': 'Tassybayev D, Dadabayev O, Savitskii V. Development of a Real-Time Automated Wrestling Match Analysis System Based on YOLO26x-Pose and Athlete Re-Identification. Sport Science Research. 2026;6(1). doi:10.62931/2959-6335_2026_1_60.',
    '[42]': 'Utsuro Y, Shishido H, Kameda Y. Sumo Action Classification Using Mawashi Keypoints. VISAPP 2024 (VISIGRAPP), SciTePress:401–408. doi:10.5220/0012337000003660.',
    '[44]': 'Gomez LF, Fierrez J, Daza R, Tolosana R, Morales A, Garrido G, Rueda J, Navarro E. VideoRun2D Demo: Markerless Body Tracking for Biomechanical Analysis of Running. arXiv:2608.19480, 2026.',
    '[47]': 'Legewie N, Nassauer A. YouTube, Google, Facebook: 21st Century Online Video Research and Research Ethics. Forum Qualitative Sozialforschung / Forum: Qualitative Social Research. 2018;19(3):Art. 32. doi:10.17169/fqs-19.3.3130.',
    '[49]': 'Moriarty C, Charnoff J, Felix ER. Injury rate and pattern among Brazilian jiu-jitsu practitioners: A survey study. Phys Ther Sport. 2019;39:107–113. doi:10.1016/j.ptsp.2019.06.012.',
    '[62]': 'Tschirschwitz D, Rodehorst V. KαLOS finds Consensus: A Meta-Algorithm for Evaluating Inter-Annotator Agreement in Complex Vision Tasks. CVPR 2026:38554–38563. arXiv:2603.27197.',
    '[65]': 'Dai Y, Wang X, Gao L, Song J, Shen HT. RSGNet: Relation based Skeleton Graph Network for Crowded Scenes Pose Estimation. AAAI 2021;35(2):1193–1200. doi:10.1609/aaai.v35i2.16206.',
    '[66]': 'Kocabas M, Huang C-HP, Hilliges O, Black MJ. PARE: Part Attention Regressor for 3D Human Body Estimation. ICCV 2021:11127–11137. arXiv:2104.08527.',
}
NEW71 = '[71] Xu Y, Zhang J, Zhang Q, Tao D. ViTPose++: Vision Transformer for Generic Body Pose Estimation. IEEE Trans Pattern Anal Mach Intell. 2024;46:1212–1230. doi:10.1109/TPAMI.2023.3330016. arXiv:2212.04246.'


def main():
    s = SRC.read_text(encoding='utf-8')
    s = s.replace('**논문 초안 v97b — 2026-10-17', '**논문 초안 v97c — 2026-10-17', 1)
    # ---- body ----
    s = rep(s, 'RTMW는 전신 133점 하향식 추정[6]', 'RTMW는 RTMPose 계열의 전신 133점 추정[6]', '2.2 RTMW: "하향식" 삭제 → "RTMPose 계열 전신 133점 추정"')
    s = rep(s, 'MIPNet은 OCHuman 사람 박스의 약 67%가 다른 사람 박스와 겹친다고 보고했다(COCO는 0.8%)[40].',
            'MIPNet에 따르면 OCHuman 인스턴스의 68%(COCO는 1%)가 다른 사람과 IoU 0.5를 넘게 겹친다[40].', '2.2 MIPNet: 67%·0.8% → IoU>0.5 기준 68%·1%')
    s = rep(s, '겹침 정도는 CrowdIndex처럼 박스 안 타인 관절 수로 층화된다[8].',
            '겹침 정도는 박스 안 타인 관절 수를 자기 관절 수로 나눈 비율(CrowdPose의 crowd ratio)을 인스턴스 단위로 적용해 층화된다[8].', '2.3 CrowdPose: crowd ratio 정의로 정확히')
    s = rep(s, '최근 자기·대인·환경 가림을 함께 다루는 가림 지수가 제안되었으나 가시성 라벨에 의존하고, 대표적 대인 가림 자료 OCHuman은 가장 많이 겹친 한 쌍만 표시한다는 한계가 지적되었다[25].',
            '최근 자기·대인·환경·경계 가림을 나눈 가림 지수가 제안되었다[25].', '2.3 [25]: 원문에서 확인 못 한 두 서술 삭제')
    s = rep(s, 'Harmony4D는 레슬링·그래플링 등 실제 접촉 상호작용을 포함하지만, 본 연구 이전 단계의 표본 확인(Range 접근으로 일부 프레임만 확인)에서는\n바닥 다리 얽힘 장면을 찾지 못했다. 따라서 바닥 다리 얽힘에서의 2D 하체 관절 소유권 평가는 기존 자료로 대체하기 어렵다.\n[확인 필요: 각 자료의 장면 구성 서술을 원문으로 재확인]',
            'CHI3D의 상호작용은 잡기·악수·치기·손잡기·포옹·발차기·포즈·밀기의 8종이고, Hi4D는 포옹·포즈·춤·스포츠 등을, Harmony4D는 레슬링·춤·가라테·MMA·펜싱·포옹을 담았다. '
            '세 자료 모두 원문에 바닥 그래플링이나 다리 얽힘 장면은 언급되지 않으며, 본 연구 이전 단계의 Harmony4D 표본 확인(일부 프레임)에서도 바닥 다리 얽힘 장면을 찾지 못했다. '
            '따라서 바닥 다리 얽힘에서의 2D 하체 관절 소유권 평가는 기존 자료로 대체하기 어렵다.', '2.4 세 자료 장면 구성 사실로 고침, 표시 삭제')
    s = rep(s, '레슬링·MMA 등 밀착 상호작용을 20대 이상 다시점 카메라로 촬영(약 166만 장, 208시퀀스, 24명)',
            '레슬링·MMA 등 밀착 상호작용을 GoPro 20대로 촬영(약 166만 이미지, 208시퀀스, 24명)', '표 0 Harmony4D: "약 166만 장" → "약 166만 이미지", "GoPro 20대"')
    s = rep(s, '격투기에서는 복싱 경기에 다시점 입력과 물리 기반 궤적 최적화로', '격투기에서는 복싱 스파링에 다시점 입력과 물리 기반 궤적 최적화로', '2.5 [21]: 복싱 경기 → 복싱 스파링')
    s = rep(s, '유도 대회 영상에서 굳히기(바닥)\n장면의 검출이 가림에 약하고 미세조정으로 개선된 보고[22]가 있다.',
            '유도 대회 영상에서는 미세조정 전의 사전학습 YOLOv8과 색 규칙이 바닥 기술(newaza) 장면에서 가림에 약했고, 미세조정 뒤 나아졌다는 서술[22]이 있다.', '2.5 [22]: 굳히기 → 바닥 기술(newaza), 가림에 약했던 주체 명시')
    s = rep(s, '2025년 체계적 리뷰는 마커리스 무릎 굴곡 측정이 대체로 타당하다고 보았으나 가림은 거의 다루지 않았다[29].',
            '2025년 체계적 리뷰에 따르면 마커리스 하지 운동학의 신뢰도는 대체로 양호하나, 마커 기반과의 일치는 변수·과제별 편차가 크고(0.2°–28.6°) 가림은 거의 다루지 않았다[29].', '2.5 [29]: "무릎 굴곡 대체로 타당" → 원문 결론대로')
    s = rep(s, '운동 동작 3D 벤치마크 AthletePose3D는 도메인 미세조정으로 관절 오차가\n크게 줄어듦을 보였다[23].',
            '운동 동작 3D 벤치마크 AthletePose3D는 도메인 미세조정으로 3D 관절 오차(MPJPE)가 214 mm에서 65 mm로 줄어듦을 보였다[23].', '2.5 [23]: 3D MPJPE 214 → 65 mm 명시')
    s = rep(s, '다리가 교차할 때 좌우 뒤바뀜을 보정해야 했다고 보고했으나, 상대 선수에 의한 오류는 평가하지 않았다[35].',
            '다리가 교차할 때 좌우 뒤바뀜을 보정해야 했다고 보고했으나, 상대가 없는 단독 동작만 다뤘다[35].', '2.5 [35]: "상대 오류 미평가" → "상대가 없는 단독 동작만 다룸"')
    s = rep(s, '격투 종목 영상에서 검출·추적(YOLOv8+DeepSORT)과 포즈(MediaPipe)를 결합한 시도도 있다[36].',
            '격투 종목 영상에서 선수 검출·추적·채점 프레임워크의 타당도를 보고한 연구도 있다[36].', '2.5 [36]: 제목 수준 서술로')
    s = rep(s, '혼자 달리는 영상에서도 무릎·발목의 좌우 혼동과 오배정이 보고되었으므로[44]',
            '한 주자를 추적하는 달리기 영상에서도 가림과 시상면 모호성 때문에 무릎·발목의 좌우 혼동과 오배정이 보고되었으므로[44]', '6.5 [44]: "혼자" → "한 주자를 추적하는", 원인(가림·시상면 모호성) 명시')
    s = rep(s, '허벅지를 가리면 발목 오차가 커지는 등 가림의 영향이 가려진 관절에만 머물지 않고 주변 관절로 퍼진다는 보고[66]',
            '3D 인체 회귀 모델(SPIN)에서 허벅지를 가리면 발목 오차가 커지는 등 가림의 영향이 가려진 관절에만 머물지 않고 주변 관절로 퍼진다는 관찰[66]', '7장 [66]: 분석 대상 SPIN 명시')
    s = rep(s, '펜싱 연구는 두 선수와 심판·관중을 구분하는 전용 검출기가 아직 없다고 지적했다[38].',
            '펜싱 연구(arXiv v1)는 두 선수와 심판·관중을 구분하는 전용 검출기가 아직 없다고 지적했다[38].', '8.3 [38]: arXiv v1 명시')
    s = rep(s, 'ViTPose-B(COCO-17)[18]', 'ViTPose-B(COCO-17)[18][71]', '3.5 ViTPose 인용에 ViTPose++[71] 추가')
    s = rep(s, '후속 탐색의 SAM 2: ultralytics 8.4.147.',
            'YOLO11x-pose 가중치 SHA-256 013c4354…(추론 당시 ultralytics 패키지 버전은 기록되지 않음), 후속 탐색의 SAM 2: ultralytics 8.4.147.', '재현성: YOLO11 가중치 해시·패키지 버전 기록 상태 명시')
    # ---- references ----
    lines = s.split('\n')
    for i, ln in enumerate(lines):
        for k, v in REFS.items():
            if ln.startswith(k + ' '): lines[i] = k + ' ' + v
    s = '\n'.join(lines)
    i = s.index('[70] Qiu X'); j = s.index('\n', i); s = s[:j] + '\n' + NEW71 + s[j:]
    # ---- change table ----
    s = s.replace('## v97b에서 바뀐 점\n', '## v97c에서 바뀐 점\n\n| 위치 | 바뀐 내용 |\n| --- | --- |\n'
                  '| 참고문헌 | 남은 31개 문헌을 원문 페이지로 확인(`docs/references_verified_v97c.md`), 서지 교체, ViTPose++를 [71]로 분리 |\n'
                  '| 2.2–2.5·6.5·7·8장 | 원문과 다른 인용 표현을 고침(목록 아래) |\n| 2.4절 | CHI3D·Hi4D·Harmony4D 장면 구성을 원문 사실로 고침 |\n'
                  '| 숫자 | **본 결과 숫자는 v97b와 같다.** |\n\n고친 문장:\n' + '\n'.join(f'- {c}' for c in CHANGED) + '\n\n### v97b에서 바뀐 점(이전 판)\n', 1)
    DST.write_text(s, encoding='utf-8')
    left = re.findall(r'\[[^\[\]]*(?:확인 필요|원문 대조 필요)[^\[\]]*\]', s.split('## 참고문헌')[0].split('### v97b에서 바뀐 점')[-1]) + \
        re.findall(r'\[[^\[\]]*(?:확인 필요|원문 대조 필요)[^\[\]]*\]', s.split('## 참고문헌', 1)[1])
    print('written', len(s.splitlines()), 'remaining', len(left), left)


if __name__ == '__main__':
    main()
