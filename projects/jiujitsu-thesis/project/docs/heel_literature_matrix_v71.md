# v71: 핵심 문헌과 우리 연구에 적용할 부분

검토일: 2026-10-08. 전체 문헌을 망라한 체계적 문헌고찰이 아니라,
현재 실패 원인과 다음 비교실험을 정하기 위한 목적형 1차 문헌 검토다.
논문의 보고 성능을 주짓수에서 재현한 성능으로 옮기지 않는다.

## 1. 오류 진단

Ronchi, M. R., & Perona, P. (2017).
*Benchmarking and Error Diagnosis in Multi-Instance Pose Estimation*. ICCV, 369–378.
[공식 학회 페이지](https://openaccess.thecvf.com/content_iccv_2017/html/Ronchi_Benchmarking_and_Error_ICCV_2017_paper.html)

확인 범위: 공식 초록과 색인된 공식 PDF 구절. 직접 페이지 조회 일부는 403이었다.
위치·점수·배경 오류를 구분하고 가시 관절 수와 사람 겹침의 영향을 분석한다.
적용: 단순 일치 개수 외에 위치와 선수 소유권 오류를 분리해 기록한다.
제한: 현재 좌우 없는 답지로는 해부학적 좌우 오류를 검증할 수 없다.

## 2. 실제 보정 후보 생성

Moon, G., Chang, J. Y., & Lee, K. M. (2019).
*PoseFix: Model-agnostic General Human Pose Refinement Network*. CVPR.
[저자 공개 전문 HTML](https://arxiv.org/html/1812.03595v2)

확인 범위: 전문 HTML의 방법·학습·평가 부분.
입력 영상과 기존 포즈를 함께 사용하고, 사람 정답에서 여러 오류를 합성해 보정기를 학습한다.
적용: 위치 보정 후보를 새로 만들고 두 선수 문맥·소유권을 추가하는 파일럿.
제한: 오류 합성에도 실제 정답이 필요하다. 원 논문은 두 선수 지속 ID나 BJJ를 검증하지 않았다.
공식 원형 학습을 그대로 재현하는 일정이 아닌, 원리를 참고한 별도 보정기 설계다.

## 3. 선택과 불확실성

Geifman, Y., & El-Yaniv, R. (2019).
*SelectiveNet: A Deep Neural Network with an Integrated Reject Option*.
ICML, PMLR 97, 2151–2159.
[공식 학회 페이지](https://proceedings.mlr.press/v97/geifman19a.html)
[공식 전문 PDF](https://proceedings.mlr.press/v97/geifman19a/geifman19a.pdf)

확인 범위: 전문 PDF의 선택 예측·커버리지 정의·실험.
출력 여부를 학습하고 오류와 출력 범위의 균형을 평가한다.
적용: 보류 대조군과 커버리지 평가. 보정 적용 이득 선택은 우리의 확장 가설이다.
제한: 예측 거부는 좌표 복원이 아니다. 여기서 risk는 예측 손실이지 의료 부상 위험이 아니다.

## 4. 겹치는 사람의 조건부 포즈

Zhou, M., Stoffl, L., Mathis, M. W., & Mathis, A. (2023).
*Rethinking Pose Estimation in Crowds: Overcoming the Detection Information Bottleneck and Ambiguity*. ICCV.
[저자 공개 초록·논문](https://arxiv.org/abs/2306.07879)

확인 범위: 저자 공개 초록과 기존 프로젝트 구성요소 결과.
BUCTD는 bottom-up 포즈 제안을 조건으로 top-down 추정을 수행한다.
적용: 사람 박스만이 아닌 전신 포즈 문맥을 사용해야 한다는 설계 근거.
제한: 기존 동결 구성요소 실험의 부진은 공식 전체 학습 방법의 실패를 뜻하지 않는다.
공식 CrowdPose/OCHuman 수치를 BJJ 기대 성능으로 사용하지 않는다.

## 5. 포즈 유도 분할

Kolomiiets, C., Purkrabek, M., & Matas, J. (2026).
*SAM-pose2seg: Pose-Guided Human Instance Segmentation in Crowds*. CVWW.
[학회 전문 PDF](https://cmp.felk.cvut.cz/cvww2026/assets/pdfs/CVWW2026-29-final.pdf)
[저자 공개 기록](https://arxiv.org/abs/2601.08982)

확인 범위: 전문 PDF의 프롬프트·가시성·제외 점·한계.
포즈와 가시성 기반 점 선택으로 사람 분할을 유도한다. 제외 점의 이득은 일관되지 않는다.
적용: 이미 실행한 v70의 보조 후보와 실패 진단에 활용한다.
제한: 고품질 경계와 정확한 관절 소유권은 다른 문제다. 잘못된 포즈를 정답 프롬프트로 간주하지 않는다.

## 6. 시간 정보와 답지 부담

Bertasius, G., Feichtenhofer, C., Tran, D., Shi, J., & Torresani, L. (2019).
*Learning Temporal Pose Estimation from Sparsely-Labeled Videos*. NeurIPS.
[저자 공개 초록·논문](https://arxiv.org/abs/1906.04016)

확인 범위: 저자 공개 초록과 공개 코드 설명.
PoseWarper는 희소 라벨 영상에서 프레임 사이 특징 전파를 학습한다.
적용: 검증된 키프레임으로 학습 답지 전파를 보조하고, 시간 확장은 별도 평가한다.
제한: 단순 좌표 평활화와 다르다. 초기 관절 소유권 오류나 선수 ID를 자동 해결한다고 볼 수 없다.

## 7. 추적 평가

Luiten, J., et al. *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking*. IJCV.
[저자 공개 초록·논문](https://arxiv.org/abs/2009.07736)
[출판 DOI](https://doi.org/10.1007/s11263-020-01375-2)

확인 범위: 저자 공개 초록과 평가 목적.
검출·위치·연결을 균형 있게 다루는 다중 객체 추적 평가를 제안한다.
적용: 연속 ID 정답이 갖춰진 다음에 표준 추적 평가를 추가한다.
제한: 현재 프레임별 사람 대응표와 관절 정답 10개로 표준 HOTA를 계산하지 않는다.

## 8. 부상 연구 동기와 주장 제한

Hinz, M., et al. (2021). *Injury Patterns, Risk Factors, and Return to Sport in Brazilian Jiu Jitsu:
A Cross-sectional Survey of 1140 Athletes*. Orthopaedic Journal of Sports Medicine, 9(12).
[PubMed 공식 초록](https://pubmed.ncbi.nlm.nih.gov/34988235/)

확인 범위: 공식 초록과 연구 설계. 무릎 등 하체 부상은 중요한 분석 대상이다.
적용: 하체 관절 추적의 스포츠과학적 필요성을 설명한다.
제한: 설문 역학 결과는 영상 기반 개인별 부상 예측의 검증 자료가 아니다.

Piekarski, M., et al. (2026). *Knee Injury in Competitive Brazilian Jiu Jitsu Athletes:
Implications for Training*. Sports Health, 18(4), 890–897.
[PubMed 공식 초록](https://pubmed.ncbi.nlm.nih.gov/41549501/)
[출판 DOI](https://doi.org/10.1177/19417381251400303)

확인 범위: 공식 초록의 방법·결과·불확실성. 힐훅 허용/노출과 무릎 손상을 비교한다.
적용: 힐훅과 무릎 연구의 동기를 보완한다.
제한: 관찰 연구의 집단 차이와 넓은 신뢰구간을 고려해야 한다.
영상 각도에서 개인의 토크·부상 확률을 추론할 근거는 아니다. 발목 결과까지 동일하게 일반화하지 않는다.

## 채택 순서

**지금 채택:** 오류 유형 분리, RGB+포즈 보정 후보, 보정 회복/훼손 평가, 독립 원본 분리.
**다음 검증:** 전신·상대 문맥의 기여, 같은 보정기의 선택 적용.
**조건부 확장:** 지속 ID와 시간 문맥, 관측 가능한 운동학적 대리 지표.
**당장 보류:** 3D 토크 추정, 임상 위험 임계값, 실시간 부상 예방 효과 주장.

이 조합이 전 세계 최선이라는 결론은 아니다. 현재 자료·실패 진단·계산 자원·
10월 논문 일정에 맞춰 우선 검증할 연구 방향을 선택한 것이다.
