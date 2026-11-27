# BJJ 도메인 학습 1차: 상체 조건 기반 약한 관절·소유권 학습

## 결론

**실제 BJJ 이미지로 가중치를 업데이트한 학습 모델 2개를 만들었다. 다만 소량의 자동 관절 지도와 작은 보정층으로는 겹친 하체의 소유권 오류를 해결하지 못했고, 독립적인 인식률 개선도 아직 입증하지 못했다.**

이번 단계는 준비만 한 것이 아니라 실제 optimizer 업데이트를 수행했다. 학습 모델을 원래 preNet에 조립한 뒤 새로운 RGB 추론도 실행했고, 캐시 기반 학습 후 출력과 일치함을 확인했다. 운영 모델·위험 경고는 변경하지 않았다.

## 데이터 구분

기존 로컬 ViCoS BJJ 자료 중 앞 단계에서 의심 소유권을 제외한 16개 이미지를 사용했다. 원본 16개를 이번에 다시 모아 시각 검토했고 두 사람만 있으며 심판은 보이지 않았다. 이미지마다 2명, 총 **32개 person instance**이며 32명의 독립 피험자가 아니다. 원본은 다양한 크기로 잘려 있으므로 비율을 유지하는 리사이즈·여백과 pixel-center 좌표 변환을 적용했다. 첫 v1 시도는 16:9 제한에 걸려 forward/optimizer 0회로 종료했고, 실패를 C output에 보존한 뒤 새 v2에서 진행했다.

출판자가 자동 검출하고 수동 선택한 COCO17 관절을 사용하지만, 출판자도 관절 정확도를 보장하지 않는다. 원본 좌표는 수정하지 않았고 개발자 제외 목록·신뢰 점수 .7·기존 관절 유지 목록을 적용했다. 이 점수는 정답 확률 또는 가시성이 아니다. **전문가 GT, 실제 관절 가시성, 정확한 소유권은 미확인**이다. 전문가 검토 파일은 현재 미작성 상태이며 변경하지 않았다.

16개 전부를 하나의 `unresolved_subject_pool` 약한 학습 집합으로 둔다. 동일 선수·다중 촬영 시점이 포함될 수 있으므로 임의 이미지 분할을 독립 validation/test로 부르지 않는다. 매 입력은 한 RGB 시점뿐이고 다중 카메라 융합·삼각측량·동기화 영상은 사용하지 않는다. 자료가 원래 여러 카메라로 촬영됐다는 점은 별도로 기록한다.

평가용 기존 gym_seated / gym_inverted는 42개 표본 중 현재 pair가 있는 38개를 사용한다. **이번 optimizer에는 이 영상의 이미지·관절을 넣지 않았다.** 하지만 여러 개발 단계에서 이미 사용한 구간이므로 신규 blind test 또는 독립 정확도 검증이 아니다. 영상/파일 출처는 분리했으나 실제 선수의 전역 ID 분리는 검증하지 않았다. 새 영상 다운로드는 없었다.

## 모델과 손실

| 구성 | 설정 |
|---|---|
| 원본 | 공식 COCO-BUCTD-preNet-W48, 기존 strict 검증 가중치 |
| 고정 부분 | RGB/condition preNet, HRNet 특징 추출부, 모든 기존 BN 통계 |
| 학습 부분 | 원래 48→17 1×1 final conv의 복사본 + 48→32 3×3/ReLU/32→17 1×1 residual |
| 학습 파라미터 | 15,250개 |
| 초기화 | residual 마지막 conv 0, 시작 출력은 원본 head와 동일 |
| 학습 RGB 영역 | 두 선수 bbox 합집합을 같은 영역으로 사용 |
| 선수 구분 조건 | 각 선수의 관절 0~10만 색상 조건으로 제공; 골반/다리는 입력 조건에서 제외 |
| 평가 RGB 영역 | 이전 비교와 동일한 현재 검출 bbox, RTMO upper 조건 |
| 목표 heatmap | 원저자 generate_target, 72×96, sigma 3; 약한 loss mask 사용 |
| 증강 | 원본 + 수평 반전; 좌우 관절 의미와 bbox·좌표 동시 반전 |

두 조건은 같은 특징 캐시, 초기 가중치, sample order, 120회 업데이트를 사용한다.

- `weak_pose`: retained 자동 관절 heatmap MSE + 고정 teacher 보존 손실.
- `weak_ownership`: 같은 손실에 상대 선수 동일 하체 관절보다 자기 관절 점수가 높도록 하는 margin 손실을 추가한다.

소유권 손실은 양 선수의 해당 골반-무릎-발목 약한 체인이 모두 retained이고, 동일 관절 후보가 heatmap에서 6px 이상 떨어질 때만 적용한다. 접촉으로 가까운 관절을 강제 음성점으로 사용하지 않는다. margin .05 / weight .05, lower supervision weight 2, teacher anchor weight .1이다. 일반 조건은 ranking weight만 0이므로 동등 예산 대조다.

이것은 자동 좌표를 expert GT로 승격하는 방식이 아니다. 잘못된 좌우·소유권 weak target은 그대로 잘못된 지도 신호가 될 수 있다. 가려진 자연 관절의 실제 좌표·힘·축 회전을 학습했다고 주장하지 않는다. 학습 영역은 합집합, 평가 영역은 개별 검출 박스이므로 이 차이 역시 제한이다.

## 실행량과 재현성

- 16개 이미지 × 2 증강 = 32 paired 학습 입력. 특징 추출 시 32 base model forwards.
- 평가 38 paired 입력 × flip test 2 = 76 base forwards. 캐시 전체 108회이며 각 batch는 사람 2명이다.
- 두 학습 조건 × 120 = **본 실험 optimizer 업데이트 240회**. 기존 공식 가중치·원본 모델은 덮어쓰지 않았다.
- 감사에서 step20→40을 임시 모델에 추가 재실행해 파라미터 차이 0을 확인했다. 감사 1회당 별도 검증용 optimizer 업데이트 20회이며 본 학습 파일을 수정하지 않는다.
- 70개 캐시의 RGB/상체 조건 SHA·공식 target/mask를 재계산했다. cached features에 원본 head를 적용한 teacher 차이 0, 평가 38개 전체의 학습 head 출력 재현, optimizer 학습 ID/순서·counter 및 가중치 변경을 확인했다. 감사 head forward는 344회, 감사의 새 base forward는 0회다.
- 학습한 head를 실제 full preNet에 조립해 f1205에서 추가 RGB/flip 2회 추론했다. 캐시 기반 평가와 좌표·peak 차이 0이다. 이 검사는 실제 모델 연결/재현성 확인이지 인식 정답 검증이 아니다.
- CUDA RTX5070 Laptop, 기존 torch2.11cu128, float32·TF32 off·deterministic. 새 패키지/모델 다운로드는 없었다. 학습 가중치는 original model이 아니라 별도 checkpoint로 저장한다.
- 새 domain tests 25 + 앞 단계 CTD tests 41 + 기존 관련 tests 497 = C/D 각각563 통과. D GPU tests skip0, 설치 D 코드·원자료·캐시로 재감사한 결과의 SHA가 C 결과와 동일했다. C/D 감사에서 임시 모델의20회 재실행을 각각 수행했으므로 본 학습240회 외 검증용 총40회가 별도 실행됐다. 완료 D 학습 재개 명령은 추가 모델 생성·optimizer 업데이트 없이 종료했다. `configs/buctd_domain_install_verify_v2.json`과 설치 영수증 참조.

## 결과

| 약한 학습 집합 지표 | 원본 | 일반 학습 | 소유권 추가 학습 |
|---|---:|---:|---:|
| retained heatmap MSE | .00130493 | .00126166 | .00127561 |
| weak ownership margin loss | .02341738 | .02357860 | .02294152 |

일반 조건의 weak MSE는 약3.32%, 소유권 조건의 weak margin loss는 약2.03% 감소했다. 이는 같은 학습 자료에 대한 fitting 수치로, **인식률·소유권 정확도·PCK 개선률이 아니다**. 원본 teacher 보존 손실은 0에서 약.000024로 증가했다. 자동 관절의 오류를 함께 학습했을 가능성을 배제할 수 없다.

| 개발 구간 진단 | 학습 전 | 일반 학습 | 소유권 추가 |
|---|---:|---:|---:|
| 앉은 구간 knee/head 근접 flag /76 | 14 | 13 | 13 |
| 뒤집힌 구간 flag /76 | 2 | 2 | 2 |
| 앉은 구간 하체 좌표 평균 변화 px | 0 | 2.80 | .19 |
| 뒤집힌 구간 평균 변화 px | 0 | 2.52 | .12 |

flag는 예측 무릎과 코의 20px 근접이며 실제 동작에서도 근접할 수 있다. RTMO 상체 거리·좌표 변화량·영상 안 좌표 수·같은 관절의 6px 근접도 GT 지표가 아니다. 모든 조건의 하체 영상 안 좌표는 구간별152개이고, 동일 관절 근접은 앉은0/뒤집힌5로 동일했다.

f1205와 f11945 비교를 직접 시각 검토했다. f1205 target2의 얼굴 근처 무릎과 겹친 다리 연결 오류가 남으며, 학습 전후 차이는 작다. 시각 검토는 두 표본만이며 전문가 판정·38개 관절 전수 검토가 아니다. 전체 결과 6개 복합 그림과42개 JSON을 보존했다. 전후 그림을 보기 좋게 만들기 위해 좌표를 교정하거나 원본 RGB를 변형하지 않았다.

**개발 판단:** 이 소량 weak data + frozen features + 작은 head 학습은 기술적으로 동작하지만, 목표인 하체 소유권 개선의 효과는 아직 부족하다. 운영 채택하지 않는다. 더 오래 같은 자동 좌표에 맞추기만 하는 대신, 어려운 접촉 장면의 최소 도메인 소유권/가시성 교정이 다음 우선순위다. 훈련 자료의 open/closed/half/50-50 guard를 Heel Hook 위험 라벨로 해석하지 않는다.

## 다음 연구 단계

자동 후보를 먼저 제시하고 사람·좌우·무릎·발목·가시성만 수정하는 최소 주석 방식으로 어려운 장면을 보강한다. 보이지 않는 관절은 좌표 null을 유지한다. 이미지 분할 대신 선수/원본 시퀀스/카메라 그룹을 묶어 누수를 제거한다. 독립 확인한 평가 자료는 pseudo-label 학습이나 hyperparameter 선택에 사용하지 않는다.

그 다음 가시 하체 PCK·소유권 오류·coverage/보류율·ID switch·전체 처리 지연을 기존 모델과 비교한다. 실제 정확도 개선과 동등 예산 결과가 확인되기 전에는 학습 loss 감소를 논문 성과로 바꾸지 않는다. 위험 동작 평가와 임상적 부상 예측은 별도 문제로 남는다. 이번에는 실시간 경고/논문/PPT를 만들지 않았다.

## 출처와 범위

- [ViCoS 공식 BJJ 데이터](https://www2.vicos.si/resources/jiujitsu/): 자동 pose의 수동 선택과 정확도 비보장, 촬영 구조와 CC BY-NC-SA4.0 표기 확인. 로컬 비상업적 연구 실험만 하며 재배포하지 않았다. 자료/모델의 배포 조건은 별도 확인한다.
- [BUCTD 공식 코드](https://github.com/amathislab/BUCTD): 공개 preNet W48에 상체 색상 조건을 적용하고 공식 crop/target/flip/decoder를 재사용. 원저자 학습 benchmark 또는 새로운 SOTA 수치 재현이 아니다.
- [POST ICCV2023](https://arxiv.org/abs/2308.13954): source-free pose adaptation의 pseudo-label/consistency/prior 개념 참고. 초록·공식 소개를 확인했으나 CVF 본문 접근403으로 전체 논문 재현을 주장하지 않는다. 우리 방식은 EMA Mean Teacher/학습된 human pose prior가 아니라 고정 teacher 보존을 넣은 weak residual adaptation이다.

## 파일과 재개

프로젝트 `D:\Assign\JIUJITSU`에 설치한다.

- 코드: `tools/two_athlete/buctd_domain*.py`, `test_buctd_domain.py`.
- 본 실험: `data/derived/two_athlete/buctd_domain_v2`.
- 각 학습 모델: `weak_pose/state_120.pt`, `weak_ownership/state_120.pt`. 원래 preNet과 함께 사용해야 하는 head/optimizer checkpoint이며 독립 full-body 모델 파일이 아니다.
- 감사/전후/실모델 조립: `buctd_domain_audit_v1`, `buctd_domain_preview_v1`, `buctd_domain_live_probe_v1`.
- scope: `configs/buctd_domain_scope_v1.json`.

루트 PowerShell 재개 예시:

```powershell
& .\.venv-tracking\Scripts\python.exe -B .\tools\two_athlete\buctd_domain.py --stage train --arm weak_ownership --output .\data\derived\two_athlete\buctd_domain_v2
```

완료 명령은 체크섬/provenance만 확인하고 모델 생성·optimizer 업데이트 없이 종료한다. 새 코드·설정·자료는 새 output에서 실험한다. 이번 코드의 기본 output은 초기 v1이므로 **항상 위처럼 실제 v2 경로를 명시**한다. 단계 중단 시 마지막 optimizer checkpoint부터 재개할 수 있다. 실행 중 `.running.lock`을 임의 삭제하지 않는다.
