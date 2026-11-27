# 모델 탐색 v108 — 국내외 최신 문헌에서 찾은 후보 모델과 다음 할 일 (2026-10-23)

- **목적**: 본 평가(38그룹 234장)의 7개 동결 모델보다 나을 수 있는 최신 모델을 찾는다.
- **아직 받거나 돌린 것은 없다.** 가중치 내려받기와 실행은 사용자 승인 후에 한다.
- **판단 기준**: 우리 결과에서 상대 혼입의 약 2/3는 선수 연결 단계에서 생겼다(정답 연결 시 369 → 134). 그래서 후보를 두 종류로 나눠 본다.
  - **(가) 박스 안 포즈가 더 정확한 모델**: 위치 이탈과 박스 안 혼입(나머지 1/3)을 줄일 수 있다.
  - **(나) 박스 없이 사람 단위로 바로 내는 모델**: 연결 단계의 혼입 자체를 바꿀 수 있다.

## 1. 후보 모델

| 순위 | 모델 | 종류 | 근거(저자 보고) | 공개·라이선스 | 이 PC(RTX 5070 8GB)에서 |
| ---: | --- | --- | --- | --- | --- |
| 1 | **Sapiens2** (Meta, ICLR 2026, arXiv 2604.21681) | (가) 하향식, 308점 전신, 입력 1024×768 | 자체 실전 시험(정답 박스, 308점): RTMW-X 70.2 / DWPose-L 66.5 / ViTPose+-H 48.3 대비 Sapiens2-0.4B 76.9, 0.8B 79.4, 1B 80.4, 5B 82.3 mAP | 코드·포즈 가중치 공개(Hugging Face, 로그인 요구 표시 없음). Sapiens2 License: 비상업 제한은 없으나 감시·생체인식·개인 식별 금지, 논문에 사용 사실 명시 | 0.4B·0.8B는 무난할 것으로 본다. 1B는 반정밀도로 가능성 있음. 5B는 불가. Python ≥3.12, PyTorch ≥2.7 새 가상환경 필요 |
| 2 | **DETRPose** (ECCV 2026, arXiv 2506.13027) | (나) 검출기 없는 종단간, COCO 17점 | CrowdPose 시험 AP: X 75.1, L 73.3. COCO val: X 73.3 | Apache-2.0. COCO·CrowdPose 가중치 모두 공개 | 가능(X 73M 매개변수) |
| 3 | **CIGPose** (CVPR 2026, arXiv 2603.09418) | (가) 하향식, 133점 전신(RTMW와 같은 형식) | COCO-WholeBody AP 67.0(UBody 추가 시 67.5). 불확실한 관절을 문맥 불변 임베딩으로 바꾸고 골격 그래프로 보정 | 코드·모델 공개(github.com/53mins/CIGPose). 라이선스 확인 필요 | 가능할 것으로 본다 |
| 4 | **ED-Pose** (ICLR 2023) | (나) 종단간 | CrowdPose AP 76.6(Swin-L). DETRPose 논문의 비교 기준 | 공개 | Swin-L은 무거움 |
| 참고 | Sapiens v1 (ECCV 2024) | (가) | Sapiens2 표에서 1B 76.8, 2B 78.3 | 공개 | Sapiens2가 같은 크기에서 더 낫다 |
| 참고 | YOLO26-pose (Ultralytics) | 단일 단계 | 가림 개선은 제조사 주장뿐이고 독립 비교를 찾지 못함 | AGPL | 이미 YOLO11x 결과가 최하위(0.349) |

- **추천**: Sapiens2(0.4B·0.8B, 가능하면 1B)와 DETRPose-X(CrowdPose 가중치) 두 계열이다.
  - Sapiens2는 "박스 안 포즈를 최대한 좋게 하면 혼입이 얼마나 줄어드는가"를 본다.
  - DETRPose는 "박스 연결을 없애면 혼입이 줄어드는가"를 본다.
  - 둘을 같이 보면 "좋은 모델로 바꾸면 해결되는가"라는 질문에 답할 수 있다.
- **주의할 점**:
  - Sapiens2 숫자는 저자 자체 시험(정답 박스)이며 밀착·두 선수 장면이 아니다.
  - Sapiens2는 다른 모델과 점 정의(308점)가 다르다. 고관절·무릎·발목만 뽑아 COCO 정의에 맞춰야 한다.
  - 본 평가 자료는 이미 여러 번 본 자료다. 새 모델 결과는 본 결과(표 2)를 바꾸지 않는 **사후 추가 비교**로만 적는다. 채점 전에 규칙을 고정한다.

## 2. 국내 문헌

- KCI·DBpia·koreascience를 웹 검색으로 찾았다. 격투기·주짓수·레슬링 영상의 다인 포즈나 가림을 다룬 국내 논문은 찾지 못했다.
- 나온 것은 일반 자세 추정 방법 소개나 오래된 논문(2007–2022)이었다.
- RISS·DBpia 안쪽 검색은 웹 검색으로는 닿지 않는다. 학교 계정으로 직접 "자세 추정 가림", "다중 인물 포즈", "격투 스포츠 영상"을 검색해 주면 확인하겠다.
- **결론**: 국내에 같은 주제의 선행 연구가 거의 없다. 이 점은 서론에서 연구의 새로움으로 쓸 수 있다. 단, 학교 DB로 한 번 더 확인한 뒤에 쓴다.

## 3. 다음에 해볼 만한 것 (우선순위)

1. **사용자 쪽 남은 작업**(논문 완성에 직접 필요): v101 소유권 판정(약 30분)과 G71–G80 15장 2차 검토. 끝나면 부록 E와 6.7절 일치도를 채운다.
2. **새 모델 추가 비교(v108, 탐색적)**: Sapiens2와 DETRPose를 같은 38그룹에 돌린다.
   - 같은 채점과 오라클 진단(정답 연결 시 혼입)을 적용한다.
   - 이렇게 하면 혼입이 "모델 문제"인지 "연결 문제"인지 다시 확인할 수 있다.
   - 예상 시간: 설치·내려받기 1–2시간, 추론과 채점 반나절 이내. GPU 온도 규칙은 그대로 지킨다.
3. **주석자 내 일치도**: 부록 B에 계획만 있고 하지 않았다. 1차 주석자가 2그룹을 다시 주석하면 9장의 한계 하나가 줄어든다.
4. **논문 마무리**: [미기입] 수정 해시, "제출본 아님" 문구, 12/4 최종본 형식 정리.

## 출처
- Sapiens2: https://arxiv.org/abs/2604.21681 , https://arxiv.org/html/2604.21681v1 , https://github.com/facebookresearch/sapiens2 , https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md , https://huggingface.co/facebook/sapiens2-pose-1b , https://www.marktechpost.com/2026/04/27/meta-ai-releases-sapiens2-a-high-resolution-human-centric-vision-model-for-pose-segmentation-normals-pointmap-and-albedo/
- DETRPose: https://arxiv.org/abs/2506.13027 , https://github.com/SebastianJanampa/DETRPose
- CIGPose: https://arxiv.org/abs/2603.09418
- ED-Pose: https://arxiv.org/pdf/2302.01593 · Group Pose: https://arxiv.org/pdf/2308.07313
- BBoxMaskPose v2 / OCHuman-Pose: https://arxiv.org/abs/2601.15200v1 · BMP v1: https://openaccess.thecvf.com/content/ICCV2025/html/Purkrabek_Detection_Pose_Estimation_and_Segmentation_for_Multiple_Bodies_Closing_the_ICCV_2025_paper.html
- OCHuman 순위표(2차 집계): https://hyper.ai/de/sota/tasks/pose-estimation/benchmark/pose-estimation-on-ochuman
- 밀착 상호작용 자료: https://arxiv.org/pdf/2410.20294 (Harmony4D), https://arxiv.org/html/2602.03064 (JRDB-Pose3D), https://arxiv.org/abs/2606.04480 (IMPose)
- 국내 검색 결과 예: https://koreascience.or.kr/article/JAKO202209464463632.pdf , https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12564130
