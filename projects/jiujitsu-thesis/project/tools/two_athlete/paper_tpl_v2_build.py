"""Template-format paper (.venv-docs): docs/paper_template_v2_src.md ({n} = numbered source of the v1 reference list) ->
docs/paper_template_v2.md (author-year citations, reference list sorted Korean then English, cited works only)."""
from pathlib import Path
import re

D = Path('D:/Assign/JIUJITSU/docs')
# n: (authors for citing, year, full entry in the template style, korean?)  - entries keep the content of the v1 list
R = {
 1: (['Hinz'], 1, '2021', 'Hinz, M.; Kleim, B.D.; Berthold, D.P.; Geyer, S.; Lambert, C.; Imhoff, A.B.; Mehl, J. (2021) Injury patterns, risk factors, and return to sport in Brazilian jiu jitsu: a cross-sectional survey of 1140 athletes, Orthop. J. Sports Med., 9(12), doi:10.1177/23259671211062568.'),
 2: (['Piekarski'], 1, '2026', 'Piekarski, M.; Kreiswirth, E.; Barber Foss, K.; Jimenez, M.L.; Myer, G.D.; Montalvo, A.M. (2026) Knee injury in competitive Brazilian jiu jitsu athletes: implications for training, Sports Health, 18(4), 890-897, doi:10.1177/19417381251400303.'),
 3: (['Ronchi', 'Perona'], 0, '2017', 'Ronchi, M.R.; Perona, P. (2017) Benchmarking and error diagnosis in multi-instance pose estimation, Proc. ICCV, 369-378.'),
 4: (['Zhou', 'Stoffl', 'Mathis', 'Mathis'], 0, '2023', 'Zhou, M.; Stoffl, L.; Mathis, M.W.; Mathis, A. (2023) Rethinking pose estimation in crowds: overcoming the detection information bottleneck and ambiguity, Proc. ICCV.'),
 5: (['Lu', 'Jiang', 'Li', 'Li', 'Chen', 'Yang'], 0, '2024', 'Lu, P.; Jiang, T.; Li, Y.; Li, X.; Chen, K.; Yang, W. (2024) RTMO: towards high-performance one-stage real-time multi-person pose estimation, Proc. CVPR, 1491-1500.'),
 6: (['Jiang', 'Xie', 'Li'], 0, '2024', 'Jiang, T.; Xie, X.; Li, Y. (2024) RTMW: real-time multi-person 2D and 3D whole-body pose estimation, arXiv:2407.08634.'),
 7: (['Yang', 'Zeng', 'Yuan', 'Li'], 0, '2023', 'Yang, Z.; Zeng, A.; Yuan, C.; Li, Y. (2023) Effective whole-body pose estimation with two-stages distillation, Proc. ICCV Workshops, 4212-4222.'),
 8: (['Li', 'Wang', 'Zhu', 'Mao', 'Fang', 'Lu'], 0, '2019', 'Li, J.; Wang, C.; Zhu, H.; Mao, Y.; Fang, H.-S.; Lu, C. (2019) CrowdPose: efficient crowded scenes pose estimation and a new benchmark, Proc. CVPR, 10863-10872.'),
 9: (['Zhang'], 1, '2019', 'Zhang, S.-H.; Li, R.; Dong, X.; Rosin, P.L.; Cai, Z.; Han, X.; Yang, D.; Huang, H.-Z.; Hu, S.-M. (2019) Pose2Seg: detection free human instance segmentation, Proc. CVPR, 889-898.'),
 13: (['Jocher', 'Qiu'], 0, '2024', 'Jocher, G.; Qiu, J. (2024) Ultralytics YOLO11 [software], version 11.0.0, https://github.com/ultralytics/ultralytics.'),
 14: (['Hudovernik', 'Skočaj'], 0, '2022', "Hudovernik, V.; Skočaj, D. (2022) Video-based detection of combat positions and automatic scoring in jiu-jitsu, Proc. 5th Int. ACM Workshop on Multimedia Content Analysis in Sports (MMSports '22)."),
 15: (['Fieraru', 'Zanfir', 'Oneata', 'Popa', 'Olaru', 'Sminchisescu'], 0, '2020', 'Fieraru, M.; Zanfir, M.; Oneata, E.; Popa, A.-I.; Olaru, V.; Sminchisescu, C. (2020) Three-dimensional reconstruction of human interactions, Proc. CVPR, 7214-7223.'),
 16: (['Yin', 'Guo', 'Kaufmann', 'Zarate', 'Song', 'Hilliges'], 0, '2023', 'Yin, Y.; Guo, C.; Kaufmann, M.; Zarate, J.J.; Song, J.; Hilliges, O. (2023) Hi4D: 4D instance segmentation of close human interaction, Proc. CVPR, 17016-17027.'),
 17: (['Khirodkar', 'Song', 'Cao', 'Luo', 'Kitani'], 0, '2024', 'Khirodkar, R.; Song, J.-T.; Cao, J.; Luo, Z.; Kitani, K. (2024) Harmony4D: a video dataset for in-the-wild close human interactions, NeurIPS Datasets and Benchmarks Track, 107270-107285.'),
 18: (['Xu', 'Zhang', 'Zhang', 'Tao'], 0, '2022', 'Xu, Y.; Zhang, J.; Zhang, Q.; Tao, D. (2022) ViTPose: simple vision transformer baselines for human pose estimation, Proc. NeurIPS, 38571-38584.'),
 19: (['Purkrabek', 'Matas'], 0, '2025', 'Purkrabek, M.; Matas, J. (2025) ProbPose: a probabilistic approach to 2D human pose estimation, Proc. CVPR, 27124-27133.'),
 20: (['Purkrabek', 'Kolomiiets', 'Matas'], 0, '2026', 'Purkrabek, M.; Kolomiiets, C.; Matas, J. (2026) BBoxMaskPose v2: expanding mutual conditioning to 3D, arXiv:2601.15200.'),
 24: (['Wade', 'Needham', 'Evans', 'McGuigan', 'Colyer', 'Cosker', 'Bilzon'], 0, '2023', 'Wade, L.; Needham, L.; Evans, M.; McGuigan, P.; Colyer, S.; Cosker, D.; Bilzon, J. (2023) Examination of 2D frontal and sagittal markerless motion capture: implications for markerless applications, PLoS ONE, 18(11), e0293917.'),
 34: (['Cuevas Velasquez'], 1, '2026', 'Cuevas Velasquez, H.; Yiannakidis, A.; Shin, S.; Becherini, G.; Höschle, M.; Tesch, J.; Obersat, T.; Alexiadis, T.; Halilaj, E.; Black, M.J. (2026) MAMMA: markerless accurate multi-person motion acquisition, Proc. CVPR, 7175-7186.'),
 36: (['Das', 'Gogi', 'Shah'], 0, '2026', 'Das, S.; Gogi, V.J.; Shah, A. (2026) Validity of a computer vision-based framework for the detection, tracking, and scoring of fighters in combat sports, ISICVA 2025, LNNS, Springer, 190-201.'),
 39: (['Gu', 'Chen', 'Yu', 'Yao'], 0, '2024', 'Gu, K.; Chen, R.; Yu, X.; Yao, A. (2024) On the calibration of human pose estimation, Proc. ICML, PMLR 235.'),
 40: (['Khirodkar', 'Chari', 'Agrawal', 'Tyagi'], 0, '2021', 'Khirodkar, R.; Chari, V.; Agrawal, A.; Tyagi, A. (2021) Multi-instance pose networks: rethinking top-down pose estimation, Proc. ICCV, 3122-3131.'),
 41: (['Tassybayev', 'Dadabayev', 'Savitskii'], 0, '2026', 'Tassybayev, D.; Dadabayev, O.; Savitskii, V. (2026) Development of a real-time automated wrestling match analysis system based on YOLO26x-pose and athlete re-identification, Sport Science Research, 6(1), doi:10.62931/2959-6335_2026_1_60.'),
 42: (['Utsuro', 'Shishido', 'Kameda'], 0, '2024', 'Utsuro, Y.; Shishido, H.; Kameda, Y. (2024) Sumo action classification using mawashi keypoints, Proc. VISAPP, 401-408.'),
 45: (['Liu'], 1, '2024', 'Liu, W.; Tan, J.; Lan, G.; Li, A.; Li, D.; Zhao, L.; Yuan, X.; Dong, N. (2024) Benchmarking fish dataset and evaluation metric in keypoint detection, arXiv:2405.12476.'),
 47: (['Legewie', 'Nassauer'], 0, '2018', 'Legewie, N.; Nassauer, A. (2018) YouTube, Google, Facebook: 21st century online video research and research ethics, Forum Qualitative Social Research, 19(3), Art. 32.'),
 48: (['Kreiswirth', 'Myer', 'Rauh'], 0, '2014', 'Kreiswirth, E.M.; Myer, G.D.; Rauh, M.J. (2014) Incidence of injury among male Brazilian jiujitsu fighters at the World Jiu-Jitsu No-Gi Championship 2009, J. Athl. Train., 49(1), 89-94.'),
 49: (['Moriarty', 'Charnoff', 'Felix'], 0, '2019', 'Moriarty, C.; Charnoff, J.; Felix, E.R. (2019) Injury rate and pattern among Brazilian jiu-jitsu practitioners: a survey study, Phys. Ther. Sport, 39, 107-113.'),
 53: (['Latyshev'], 1, '2023', 'Latyshev, M.V.; Rybak, L.O.; Shtanahei, D.V.; Volskyi, D.S.; Omelchuk, M.K. (2023) Modern technologies for determining body links of wrestlers, Martial Arts, 4(30), 49-58.'),
 54: (['Martin', 'Hendricks', 'Patel'], 0, '2021', 'Martin, Z.; Hendricks, S.; Patel, A. (2021) Automated tackle injury risk assessment in contact-based sports: a rugby union example, Proc. CVPR Workshops, 4594-4603.'),
 55: (['Aulton'], 1, '2025', 'Aulton, C.; Wakili, L.; Strafford, B.W.; Davids, K.; Chiu, C.-Y. (2025) The application of deep learning human pose estimation in sport: a systematic review, Sports Med. Open, 11, 155.'),
 57: (['Zhao'], 1, '2020', 'Zhao, L.; Xu, J.; Gong, C.; Yang, J.; Zuo, W.; Gao, X. (2020) Learning to acquire the quality of human pose estimation, IEEE Trans. Circuits Syst. Video Technol., doi:10.1109/TCSVT.2020.3005522.'),
 58: (['Döring'], 1, '2022', 'Döring, A.; Chen, D.; Zhang, S.; Schiele, B.; Gall, J. (2022) PoseTrack21: a dataset for person search, multi-object tracking and multi-person pose tracking, Proc. CVPR, 20963-20972.'),
 59: (['Fabbri'], 1, '2018', 'Fabbri, M.; Lanzi, F.; Calderara, S.; Palazzi, A.; Vezzani, R.; Cucchiara, R. (2018) Learning to detect and track visible and occluded body joints in a virtual world, Proc. ECCV.'),
 60: (['Miller'], 0, '2024', 'Miller, E. (2024) Adding error bars to evals: a statistical approach to language model evaluations, arXiv:2411.00640.'),
 61: (['Maier-Hein'], 1, '2018', 'Maier-Hein, L.; Eisenmann, M.; Reinke, A.; Onogur, S.; Stankovic, M.; Scholz, P.; Arbel, T.; Bogunovic, H.; Bradley, A.P.; Carass, A.; Feldmann, C.; Frangi, A.F.; Full, P.M.; van Ginneken, B.; Hanbury, A.; Honauer, K.; Kozubek, M.; Landman, B.A.; März, K.; Maier, O.; Maier-Hein, K.; Menze, B.H.; Müller, H.; Neher, P.F.; Niessen, W.; Rajpoot, N.; Sharp, G.C.; Sirinukunwattana, K.; Speidel, S.; Stock, C.; Stoyanov, D.; Taha, A.A.; van der Sommen, F.; Wang, C.-W.; Weber, M.-A.; Zheng, G.; Jannin, P.; Kopp-Schneider, A. (2018) Why rankings of biomedical image analysis competitions should be interpreted with care, Nat. Commun., 9, 5217.'),
 67: (['김정수'], 0, '2024', '김정수(2024) 딥러닝 자세 추정 모델을 이용한 지하공동구 다중 작업자 낙상 검출 모델 비교, 한국재난정보학회 논문집, 20(2), 302-314.'),
 68: (['박재용', '이정우', '송영주'], 0, '2025', '박재용, 이정우, 송영주(2025) 브라질리언 주짓수 수련자의 벨트 레벨에 따른 상해, 회복 및 예방 행동 분석, Journal of Sport and Dance Science, 5(2), 103-111.'),
 69: (['김태완', '배상일', '이태현', '김영훈', '김성연'], 0, '2020', '김태완, 배상일, 이태현, 김영훈, 김성연(2020) 2017-2019 국제유도대회 영상분석을 통한 국내 유도선수의 경기력 향상방안연구, 한국스포츠학회지, 18(4), 1009-1016.'),
 71: (['Xu', 'Zhang', 'Zhang', 'Tao'], 0, '2024', 'Xu, Y.; Zhang, J.; Zhang, Q.; Tao, D. (2024) ViTPose++: vision transformer for generic body pose estimation, IEEE Trans. Pattern Anal. Mach. Intell., 46, 1212-1230.'),
}
KO = lambda n: bool(re.match('[가-힣]', R[n][3]))


def names(n):
    a, etal, _, _ = R[n]; ko = KO(n)
    if len(a) == 1 and not etal: return a[0]
    if len(a) == 2 and not etal: return f'{a[0]}과 {a[1]}' if ko else f'{a[0]}와 {a[1]}'
    return f'{a[0]} 등' if ko else f'{a[0]} et al.'


# year suffixes for identical author labels in the same year
lab = {}; seen = {}
for n in sorted(R, key=lambda n: (names(n), R[n][2], R[n][3])):
    k = (names(n), R[n][2]); seen.setdefault(k, []).append(n)
for k, ns in seen.items():
    for i, n in enumerate(ns): lab[n] = R[n][2] + ('abcdefgh'[i] if len(ns) > 1 else '')
paren = lambda n: f"{names(n).replace('와 ', ' and ').replace('과 ', ' and ') if not KO(n) else names(n)}, {lab[n]}"


def cite(m):
    body = m.group(1)
    if body.endswith(':t'):
        n = int(body[:-2]); return f'{names(n)}({lab[n]})'
    ns = sorted({int(x) for x in body.split(',')}, key=lambda n: (lab[n], names(n)))
    return '(' + '; '.join(paren(n) for n in ns) + ')'


src = (D/'paper_template_v2_src.md').read_text(encoding='utf-8')
used = sorted({int(x) for g in re.findall(r'\{([0-9,:t]+)\}', src) for x in re.findall(r'\d+', g)})
missing = [n for n in used if n not in R]; assert not missing, missing
txt = re.sub(r'\{([0-9,:t]+)\}', cite, src)
ko = sorted([n for n in used if KO(n)], key=lambda n: R[n][3]); en = sorted([n for n in used if not KO(n)], key=lambda n: (R[n][3].lower(), R[n][2]))
txt = txt.rstrip() + '\n\n## 7. 참고문헌\n\n' + '\n'.join(f'<p class="ref">{R[n][3]}</p>' for n in ko + en) + '\n'
(D/'paper_template_v2.md').write_text(txt, encoding='utf-8')
print('cited', len(used), 'korean', len(ko), 'english', len(en))
print({n: f'{names(n)}({lab[n]})' for n in used if lab[n][-1].isalpha()})
