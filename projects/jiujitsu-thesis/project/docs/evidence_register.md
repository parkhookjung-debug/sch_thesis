# Evidence Register

확인일: 2026-09-10. 이번 작업은 연구 설계에 필요한 제한적 근거 확인이다. 체계적 문헌고찰, 전체 선행연구 검색 또는 모든 원문 검토를 완료한 상태가 아니다. 아래 자료 외의 기획 수치와 분류 체계는 본 프로젝트 제안이다.

## E1. BJJ 부상 설문

Hinz et al. (2021). *Injury Patterns, Risk Factors, and Return to Sport in Brazilian Jiu Jitsu: A Cross-sectional Survey of 1140 Athletes*.

- [출판사 원문](https://journals.sagepub.com/doi/10.1177/23259671211062568)
- DOI: 10.1177/23259671211062568
- 확인: 출판사 논문 페이지 및 공개 검색 결과.
- 용도: BJJ 부상 부위와 관절기 관련 연구 배경.
- 한계: 후향적 자기보고 설문이며 영상 기반 위험 threshold의 검증 자료로 사용할 수 없다.

## E2. Heel Hook 허용 조건의 경기 부상 비교

Piekarski et al. (2026). *Knee Injury in Competitive Brazilian Jiu Jitsu Athletes: Implications for Training*. Sports Health, 18(4), 890-897.

- [PubMed 서지 및 초록](https://pubmed.ncbi.nlm.nih.gov/41549501/)
- DOI: 10.1177/19417381251400303
- 확인: PubMed 초록 및 서지. PMC 직접 열람은 제한되어 원문 전체 검토로 간주하지 않음.
- 관찰 결과: 2021년 Heel Hook 허용군과 비허용군에서 무릎 부상 발생률 차이가 보고되었다. 발목 비교와 연도 간 비교는 같은 결과가 아니었다.
- 해석: 노출군의 연령/부문과 경기 맥락 차이, 넓은 불확실성을 고려해야 한다. 영상 특징의 인과적 위험도나 개인 부상 확률을 제공하지 않는다.

## E3. 2D markerless 측정 검증

*Examination of 2D frontal and sagittal markerless motion capture: Implications for markerless applications* (2023). PLOS ONE.

- [출판사 원문](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0293917)
- DOI: 10.1371/journal.pone.0293917
- 확인: 출판사 원문 페이지 및 검색 초록.
- 용도: 2D 측정은 과제 및 관측 평면별 검증이 필요하다는 근거.
- 해석: 이 자료의 결과를 Heel Hook의 무릎 축회전 또는 가림 상태에 대한 검증으로 전용하지 않는다.

## E4. 발 keypoint가 있는 공개 데이터 정의

Jin et al. (2020). *Whole-Body Human Pose Estimation in the Wild*. ECCV.

- [논문](https://arxiv.org/abs/2007.11858)
- [저자 공식 저장소](https://github.com/jin-s13/COCO-WholeBody)
- 확인: 공식 저장소 README.
- 내용: body 17점, feet 6점, face 68점, hands 42점으로 총 133점.
- 설계 반영: 발 방향에는 heel/toe 출력이 필요하므로 body 17점 모델만으로 목표를 충족한다고 가정하지 않는다. BJJ에서의 정확도는 별도 검증해야 한다.

## E5. 추적 지표 구현

Luiten et al. *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking* 및 TrackEval.

- [논문](https://arxiv.org/abs/2009.07736)
- [공식 구현](https://github.com/JonathonLuiten/TrackEval)
- 확인: 공식 저장소 설명 및 지표 제공 범위.
- 설계 반영: 표준 지표는 공식 구현으로 계산하고 설정을 기록한다. box 추적 외에 관절 소유권 오류는 프로젝트에서 별도로 측정한다.

## 아직 검증되지 않은 사항

- Heel Hook 영상에 특화된 유사 연구의 전체 범위와 본 연구의 독창성.
- 본 프로젝트 phase/concern 분류의 전문가 재현성 및 임상적 의미.
- 위험을 뜻하는 각도/속도 수치. 현재 확정된 임상 threshold 없음.
- 모델의 BJJ 성능, 단안 3D 타당도, 본 실험 표본 수 및 검정력.
- 실시간 조기 경고의 유용성, 실제 부상 예방 효과.
