# 문헌 수집 v104 (2026-10-16) — 주제별 정리와 논문·후속 연구 활용 위치

- 웹 검색 결과와 초록·요약만으로 정리했다.
- **[본문 미확인]** 표시는 원문을 열어 숫자를 확인하지 못한 것이다. 논문에 인용하기 전에 원문으로 확인해야 한다.
- 이미 초안 v96에 있는 문헌은 "(v96 수록)"으로 표시했다.
- 논문 초안과 발표 자료는 고치지 않았다.

## A. 주짓수 부상 역학 (서론 동기)

| 문헌 | 내용 | 활용 |
| --- | --- | --- |
| Piekarski 외 2026, Sports Health (v96 수록) | 힐훅 허용 경기 무릎 부상 26.5 vs 금지 2.2 /1,000경기 | 서론. 2차 출처 기준 표시 유지 |
| Hinz 외, OJSM 2021 (v96 수록) | 1,140명 설문, 부상 부위·기전 | 서론 |
| 무릎 부상 유병률 연구, Acta Ortopédica Brasileira 2021 (scielo) | 198명 중 약 30%가 무릎 부상, 내측측부인대가 가장 많음. 관절기·메치기의 무릎 부하를 원인으로 제시 | 서론 보강 후보 [본문 미확인] |
| BJJ 수련자 6개월 설문(1,287명, Weill Cornell 목록) | 약 59%가 6개월 안에 부상 1회 이상, 무릎이 가장 흔함 | 서론 보강 후보 [연도·서지 확인 필요] |

- **공백**: 힐훅만 따로 다룬 1차 자료는 Piekarski 외에 찾지 못했다.

## B. 주짓수·그래플링·격투기 영상 분석 (관련 연구 2.4–2.5)

| 문헌 | 내용 | 활용 |
| --- | --- | --- |
| Hudovernik·Skočaj, MMSports'22 (v96 수록) | 주짓수 포즈 추적·자동 채점 | 2.4 |
| ViCoS BJJ Positions Dataset | 12만 장 포지션 분류 자료. 포즈는 자동 검출 후 확인, 정답 보장 안 함, CC BY-NC-SA | 2.4. "그래플링 2D 포즈 정답 자료 없음"의 근거 |
| Tassybayev 외 2026, 레슬링 실시간 분석(YOLO26x-Pose + 재식별 + 상태 기계), DOI 10.62931/2959-6335_2026_1_60 | 신원 유지율 90.1%, 상태 분류 85.0%, 27.7 FPS 보고 | 2.5. 레슬링에서도 신원 유지가 핵심 지표로 쓰임 [본문 미확인] |
| Karthikeyan 외, 복서 다수 자동 추적 (arXiv 2311.11471) | 위에서 본 고정 카메라, 경기 전환 감지 90%, ID 전환 0 보고 | 2.5. 입식이라 우리보다 쉬운 조건 |
| 스모 기술 분류(SciTePress 2024) | 밀착으로 인한 심한 가림이 어렵다고 명시. 포즈 시계열 + LSTM, 정확도 0.77 | 2.5. 밀착 가림 문제가 다른 격투기에도 있음 |
| 유도 메치기 분류 석사논문(ISCTE) | 포즈 + LSTM 79.17%. 복잡한 동작 중 가림을 과제로 제시 | 2.5 (학위논문이라 보조) |
| Khoiee 외, CVPRW 2025 (arXiv 2504.08175; v96의 [21]) | 복싱 두 사람 물리 기반 3D, 자체 근접 상호작용 자료 | 2.5 |
| 유도 굳히기 검출(arXiv 2412.07155; v96의 [22]) | 바닥 장면에서 검출이 약함 | 2.5 |
| 다시점 격투기 다인 추적(Eurographics SCA 2024) | 다시점 마커리스 추적 | 2.5 [본문 미확인] |

## C. 밀착 상호작용 사람 자료·복원 (2.4, 6.8)

| 문헌 | 내용 | 활용 |
| --- | --- | --- |
| Harmony4D, NeurIPS 2024 D&B (v96 수록) | 166만 장, 208시퀀스, 24명, 20대+ 카메라. HMR2.0 미세조정으로 심한 가림에서 PVE 54.8% 개선 | 6.8 외부 벤치마크 |
| Huang 외, CVPR 2025 (arXiv 2507.02565) "Reconstructing Close Human Interaction with Appearance and Proxemics Reasoning" | 가까이 붙은 사람의 포즈 추정이 시각적 모호성과 가림 때문에 어렵다고 명시. 근접 행동 확산 사전지식 + 외형·물리 제약, 의사 정답 자료 공개 | v96의 [28] 서지 보완: 저자 Buzhen Huang 외, pp.17475–17485 |
| Huang 외, CVPR 2024 "Closely Interactive Human Reconstruction with Proxemics and Physics-Guided Adaption" | 단안 영상, 사람 간 가림 대응 | 2.5 보조 |
| SocialMirror (arXiv 2604.13581, 2026) | 밀착 상호작용 단안 영상 복원, 심한 상호 가림을 과제로 명시 | 2.5 보조 |
| CHI3D·FlickrCI3D, Fieraru 외 CVPR 2020 | 접촉 서명 주석(75 영역), FlickrCI3D 분류 9만 쌍 | 2.4. 접촉 라벨 사례 |
| MAMMA (arXiv 2506.13040; v96 수록) | 밀착 시 관절 주인 혼동 명시 | 2.3 |

## D. 겹친 사람 포즈 추정·관절 배정 (2.2–2.3)

| 문헌 | 내용 | 활용 |
| --- | --- | --- |
| BUCTD, Zhou 외 ICCV 2023 (v96의 [4]) | 검출 박스 정보 병목과 모호성 | 2.2 |
| MIPNet (arXiv 2101.11223) | OCHuman 박스의 약 67%가 다른 박스와 겹침(COCO 0.8%). 한 박스에 여러 사람 예측 | 2.2. "겹침 정도" 비교 숫자로 쓸 만함 |
| 다인 단안 포즈 서베이(FAU, 2021) | 사람 간 가림과 이중 계수가 핵심 난제, 관절을 사람에게 배정하는 단계가 어렵다고 정리 | 2.3 |
| SimpleCID, EURASIP J. 2026 | 상향식 골격 유도 보정, OCHuman 41.4 → 43.3 | 2.2 / 후속(계획 외) |
| Limb Joint Augmentation (2024) | 팔다리 관절 가리기 증강 + 인접 관절 손실, OCHuman·CrowdPose 개선 | 2.6 보조 |
| PINet | 보이는 부위로 전체 포즈를 추론해 배정 단계를 피함 | 2.2 보조 |

## E. 마스크·분할과 포즈를 함께 쓰는 연구 (후속 v103의 핵심)

| 문헌 | 내용 | 활용 |
| --- | --- | --- |
| BBox-Mask-Pose, Purkrabek·Matas ICCV 2025 (arXiv 2412.01562) | 박스–마스크–포즈 순환. MaskPose. 겹침 큰 장면에서 검출 39% 개선 | 8장. v103 계획 A의 근거 |
| BBoxMaskPose v2 (arXiv 2601.15200; v96의 [20]) | PMPose 도입, OCHuman AP 50 첫 돌파, 다인 성능은 포즈 예측이 좌우 | 8장 |
| SAM-pose2seg, CVWW 2026 (arXiv 2601.08982; v96의 [12]) | 관절 프롬프트로 SAM 2.1 분할 특화 | 8장. 계획 B |
| SAM 3 (Meta, arXiv 2511.16719, 2025-11) | 텍스트·예시 프롬프트로 같은 개념의 모든 인스턴스를 분할·추적, 안정적 ID. 추적 대상 수에 비례해 비용 증가 | 후속 후보: "person" 프롬프트로 두 선수와 제3자를 한꺼번에 추적 |
| SAM 3D Body (Meta, arXiv 2602.15989) | 단일 영상 전신 메시 복원, 2D 관절·마스크 프롬프트 | 장기 후속(3D) [본문 미확인] |

## F. 추적·신원 유지 (8.3)

| 문헌 | 내용 | 활용 |
| --- | --- | --- |
| DAM4SAM, CVPR 2025 (v96 수록) | 방해물 기억 | v102에서 시험: 기억 효과는 없었음 |
| SAM2MOT (arXiv 2504.04519; v96 수록) | 가림 시 SAM2가 가려진 대상을 가린 대상에 잇는 문제 | 8.3 |
| SAMURAI (arXiv 2411.11922) | 움직임 인식 기억. 비슷한 물체가 많을 때 SAM2가 움직임 단서를 무시한다고 명시. 학습 불필요 | 후속 후보(단일 대상 추적기 교체) |
| SAM2Long | 기억 트리, 가림이 많은 장면에서 정확도 상승 보고 | 후속 후보 [1차 출처 미확인] |
| HiM2SAM | SAMURAI·SAM2Long이 부분만 고친다고 지적, 움직임 추정 강화 | 참고 [본문 미확인] |
| LiAM-SAM (arXiv 2609.28078; v96 수록) | 밀착 중 기억 표류, ID 뒤바뀜 96% 감소 | 코드 미공개 |
| MOTIP (arXiv 2403.16848) | 연결을 ID 예측으로. DanceTrack·SportsMOT에서 강함 | 8.3 보조 |
| SportsMOT (arXiv 2304.05170)·DanceTrack (arXiv 2111.14690) | 비슷한 외형의 선수·무용수 추적 자료 | 2.3 / 8.3. "외형이 비슷하면 움직임 단서가 중요" |
| CAMELTrack (arXiv 2505.01257) | 같은 유니폼이어도 외형 단서가 여전히 강하다고 보고 | 8.3. 옷 색 단서(v100–v101)의 근거 |
| Multi-HMR 2 (arXiv 2606.14841) | SAM2 기억 특징을 증류한 신원 특징 | 계획 C |
| IMPose (arXiv 2606.04480; v96의 [31]) | 클릭 수정 전파, 3DPW 1,050프레임 27클릭 | 계획 D |

## G. 영상 포즈·시간 정보 (8장)

| 문헌 | 내용 | 활용 |
| --- | --- | --- |
| NCSTR (arXiv 2603.20323, 2026) | PoseTrack21 85.1 mAP(DSTA 83.5), 가시성 명시 모델링 | 8장 보조 |
| OTPose (arXiv 2207.09725) | 가림 관절 주의 마스크 + 시간 변환기 | 보조 |
| DCPose | 여러 프레임으로 관절 보정 | 보조 |
| TAR-ViTPose, CVPR 2026 (v96의 [27]) | 이웃 프레임 집계 | 2.3 |

## H. 좌우 뒤바뀜과 마커리스 운동학 (6.5, 2.5)

| 문헌 | 내용 | 활용 |
| --- | --- | --- |
| VideoRun2D (arXiv 2608.19480, 2026) | 달리기 영상의 무릎·발목에서 좌우 혼동·누락·오배정 3유형, 평활화 이상치를 좌우 교환으로 보정 | 6.5. 혼자 달리는 조건에서도 좌우 혼동이 있음 → 우리는 상대 혼입까지 |
| Zecha 외, CVPRW 2018 운동학 포즈 보정 | 수영 영상에서 좌우 관절 뒤바뀜이 흔함 | 6.5 보조 |
| 2D 마커리스 정면·시상면 검증, PLoS ONE 2023 (v96의 [24]) | 가려진 쪽 무릎·고관절 오차 한계가 보이는 쪽의 약 2배 | 6.5 (수록) |
| Yoma 외 2025 체계적 리뷰 (v96의 [29]) | 마커리스 하지 운동학 신뢰도·타당도 | 2.5 (수록) |
| Edriss 외, Frontiers in Physiology 2025 미니 리뷰 | 2D 시스템은 평면 밖 움직임과 환경 요인에 한계 | 2.5 보조 |
| 2TRAX3 킥복싱 (v96 수록) | 넙다리 각도 6.95° | 6.5 (수록) |
| AthleticsPose (arXiv 2507.12905) | 육상 자료, ViTPose-B COCO 사전학습 후 미세조정, 사람 단위 분할 | 6.8 보조(미세조정 관행) |
| 트램펄린 극단 자세 (arXiv 2604.01322, 2026) | ViTPose-S 미세조정, 정답 박스로 검출 영향 분리 | 6.4의 "정답 박스 진단"과 같은 설계 |

## I. 신뢰도·평가 지표·주석 (6.6, 6.7, 6.9)

| 문헌 | 내용 | 활용 |
| --- | --- | --- |
| Gu 외, ICML 2024 "On the Calibration of Human Pose Estimation" (arXiv 2311.17105) | 관절 신뢰도는 히트맵 최댓값 같은 임시 방편이고 정확도와 잘 맞지 않는다(보정 안 됨). CCNet으로 보정 | **6.6(신뢰도로 거르기) 강화 근거**: "점수가 높은 상대 관절이 남는다"와 같은 방향 |
| Ronchi·Perona ICCV 2017 (v96의 [3]) | OKS 정의, 오류 분해 | 6.9 |
| KAPAO 관련 분석 | 혼잡 장면에서 상위 검출 포함 여부에 따라 지표가 우연에 좌우 | 6.9 보조 |
| 물고기 관절 벤치마크 (arXiv 2405.12476) | OKS는 사람 단위 평균이라 관절 단위가 아님. 관절 단위 지표 제안 | **6.9 근거**: 관절 단위 지표가 따로 필요하다는 주장과 같은 방향(다른 분야) |
| KαLOS, CVPR 2026 | 포즈 포함 비전 과제의 주석자 일치도 메타 알고리즘 | 6.7(일치도) 방법 보강 후보 |
| Leeds Sports Pose 3D 상대 깊이 연구 (arXiv 1805.06880) | 두 저자가 500쌍을 독립 주석해 84% 일치 | 6.7 비교 사례 |
| Click-Pose, ICCV 2023 (arXiv 2308.10174) | 상호작용 관절 주석으로 수작업 대비 10배 이상 비용 절감, COCO NoC@95 1.97 | 계획 D, 9장(주석 부담) |

## J. 기성 모델 (3.5 모델 선택)

| 문헌 | 내용 | 활용 |
| --- | --- | --- |
| YOLO26-pose (Ultralytics, 2026) | 가림·작은 대상 개선을 주장(제조사 주장). RTMPose와 직접 비교 수치는 못 찾음 | 3.5에서 "최신 모델 미포함"의 한계로만 언급 |
| Sapiens (Meta 2024) | 사람 중심 기반 모델, 308점 전신 | 3.5 한계/후속(대형 모델) [1차 출처 미확인] |
| ViTPose+ | 사람·동물 관절 | 보조 |

## K. 자료 이용 윤리 (연구윤리 절)
- **GAViD** (arXiv 2604.16214): CC BY 4.0 YouTube 영상만 쓰고 개인 정보를 제거했다. 윤리 심의를 받았고 연구 목적으로만 쓴다.
  - 우리 절차(CC만 사용, 미성년자 제외, 원본 미배포)와 같은 방향의 사례다.
- **Legewie·Nassauer (FQS 2018)**: 온라인 영상 연구 윤리를 정리했다(동의·사생활·투명성·피해 최소화). 연구윤리 절의 점검표 근거다.
- **공개 영상 연구의 동의 논쟁**(New America 등): 공개 영상이어도 동의는 별개라는 지적이 있다. 한계 절에 한 줄 넣을 수 있다.

## 논문(최종본 12/4)에 넣을 후보 우선순위
1. **6.6절**: Gu 외 ICML 2024. 신뢰도가 정확도와 보정되지 않는다는 선행 결과를 우리 결과(점수 상위만 남겨도 상대 혼입 약 11%)와 연결한다.
2. **6.9절**: 관절 단위 지표의 필요성(물고기 벤치마크, KAPAO 분석). 다른 분야지만 같은 주장이다.
3. **2.2절**: MIPNet의 겹침 통계(OCHuman 67% 대 COCO 0.8%). 우리 자료의 겹침 정도와 비교할 수 있다.
4. **2.4–2.5절**: ViCoS(정답 보장 없음), 레슬링·스모·복싱 사례. "밀착 가림·신원 유지가 격투기 전반의 문제인데, 관절 소유권을 사람 정답으로 잰 연구는 없다"는 위치를 강화한다.
5. **6.5절**: VideoRun2D 좌우 혼동. 혼자 달릴 때도 좌우 혼동이 있으므로, 상대 혼입은 그 위의 추가 문제라는 설명이 된다.
6. **8장**: BMP·SAM 3·SAMURAI는 v103 결과와 함께 넣는다.
7. **연구윤리**: GAViD·Legewie·Nassauer.

## 후속 연구에 새로 추가할 후보 (v103 계획 보완)
- **SAM 3로 "사람" 개념 추적**: 두 선수와 제3자를 모두 ID와 함께 추적한 뒤, 선수 지정 ID만 따라간다. 제3자로 넘어감을 구조적으로 막는다. 코드는 공개되어 있다.
- **SAMURAI 움직임 기억**: DAM4SAM 대신 단일 대상 추적기로 쓴다. 학습이 필요 없다.
- **신뢰도 보정(CCNet 방식)**: 상대 혼입 경고의 기준선을 보정된 신뢰도로 바꿔 다시 비교한다.
- **Click-Pose / IMPose**: 계획 D의 기준 방법이다.

## 출처 (검색 결과 URL)
- https://www.scielo.br/j/aob/a/TPKYZwcs7J7jMhvzRPFmhKk/?lang=en
- https://vivo.weill.cornell.edu/display/pubid31288212
- https://vicos.si/resources/jiujitsu/
- https://sci.journal.knus.edu.kz/index.php/journal/en/article/view/72
- https://arxiv.org/abs/2311.11471
- https://scitepress.org/PublishedPapers/2024/123370
- https://repositorio.iscte-iul.pt/bitstream/10071/34176/1/master_andre_pereira_almeida.pdf
- https://arxiv.org/abs/2504.08175
- https://diglib.eg.org/handle/10.2312/sca20241162
- https://arxiv.org/abs/2410.20294
- https://openaccess.thecvf.com/content/CVPR2025/html/Huang_Reconstructing_Close_Human_Interaction_with_Appearance_and_Proxemics_Reasoning_CVPR_2025_paper.html
- https://mlanthology.org/cvpr/2024/huang2024cvpr-closely
- https://www.alphaxiv.org/abs/2604.13581
- https://ci3d.imar.ro/flickrci3d
- https://arxiv.org/pdf/2101.11223
- https://cris.fau.de/publications/260668090
- https://link.springer.com/article/10.1186/s13634-026-01347-7
- https://www.researchgate.net/publication/384930046_Occluded_Human_Pose_Estimation_based_on_Limb_Joint_Augmentation
- https://arxiv.org/abs/2412.01562
- https://arxiv.org/abs/2601.15200
- https://arxiv.org/abs/2601.08982
- https://arxiv.org/abs/2511.16719
- https://arxiv.org/abs/2602.15989
- https://arxiv.org/abs/2411.11922
- https://datature.io/blog/beyond-sam-2-exploring-derivatives-for-better-performance
- https://arxiv.org/pdf/2507.07603v3.pdf
- https://alphaxiv.org/overview/2403.16848v2
- https://arxiv.org/abs/2304.05170
- https://arxiv.org/abs/2111.14690
- https://arxiv.org/abs/2505.01257
- https://arxiv.org/abs/2606.14841
- https://arxiv.org/abs/2606.04480
- https://arxiv.org/abs/2603.20323
- https://arxiv.org/abs/2207.09725
- https://arxiv.org/abs/2608.19480
- https://openaccess.thecvf.com/content_cvpr_2018_workshops/w34/html/Zecha_Kinematic_Pose_Rectification_CVPR_2018_paper.html
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10635560/
- https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2025.1649330/pdf
- https://arxiv.org/abs/2507.12905
- https://arxiv.org/abs/2604.01322
- https://arxiv.org/abs/2311.17105
- https://arxiv.org/abs/1707.05388
- https://arxiv.org/abs/2405.12476
- https://arxiv.org/abs/2111.08557
- https://openaccess.thecvf.com/content/CVPR2026/html/Tschirschwitz_KaLOS_finds_Consensus_A_Meta-Algorithm_for_Evaluating_Inter-Annotator_Agreement_in_CVPR_2026_paper.html
- https://arxiv.org/abs/1805.06880
- https://arxiv.org/abs/2308.10174
- https://www.ultralytics.com/blog/ultralytics-yolo26-vs-other-ultralytics-yolo-models-for-pose-estimation
- https://learnopencv.com/sapiens-human-vision-models/
- https://arxiv.org/abs/2604.16214
- https://qualitative-research.net/index.php/fqs/article/download/3130/4296?inline=1
- https://www.newamerica.org/insights/researchers-youtube-videos-tweets/
