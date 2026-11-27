# 단일 카메라 BJJ: 공식 조건부 자세 모델 실험

## 이번 단계의 결론

**심판 없는 두 영상의 시험 구간에서, 공개 BUCTD 모델·상체 조건·반복 추론·자세 회전만으로 선수별 하체 소유권 문제가 해결되지는 않았다. 기존 PMPose 대비 정확도 향상도 아직 입증하지 못했다.**

이는 모든 BUCTD 모델 또는 논문 기법이 BJJ에 무효라는 결론이 아니다. 이번에 사용한 공개 COCO 가중치와 구현 설정, 두 짧은 개발 구간에 한정한 결과다. 최고 인식률이나 임상적 부상 예방 성공으로 쓰지 않는다. 기존 운영 모델과 위험 경고 설정은 바꾸지 않았다.

## 실제로 실행한 것

- 공식 BUCTD 저장소 commit `dc635742f8fd7a44d9639f2d925e03559cbc3c70`과 저자 공개 COCO-CoAM W48 / COCO-preNet W48 가중치를 새로 확보했다. 공식 MD5·크기 확인 후 SHA256을 기록하고, tensor-only 로드 및 strict state dict 매칭을 적용했다. 새 신경망 학습은 하지 않았다.
- CoAM: RTMO 전신 조건, RTMO 상체 조건, 기존 PMPose 조건, 현재 프레임 내 3회 반복, 전신 조건 회전, 상체 조건 회전. preNet: 반복 조건을 제외한 5가지. **2개 새 아키텍처·11개 새 설정**이다. 기존 PMPose의 no_mask/upper_mask/visibility_mask 3개는 이전 결과를 재사용한 문맥 비교다. 14개 모델을 새로 학습한 것이 아니다.
- 현재 RGB·검출 영역·선수 슬롯을 공유했다. 상체 조건은 0~10 관절만 조건 이미지에 넣는다. 출력은 모든 COCO17 관절이므로 하체를 추론하는 과제 자체는 유지된다.
- CoAM 반복은 첫 RTMO 조건 추론 결과를 재사용하고, 같은 현재 프레임에서 두 번 추가 추론한다. 미래 프레임·수동 정답은 사용하지 않는다. 초기 관절 오류를 강화할 수 있다.
- 어깨 중점에서 골반 중점으로 이어지는 현재 RTMO 축을 이용해 선수 영역을 회전하고 원본 좌표로 역변환했다. 신뢰할 축이 없으면 회전 0으로 돌아간다. 상체-only 회전 조건도 축 결정에는 골반을 사용한다. 회전과 동시에 포함 영역/축척도 바뀌므로 순수한 회전 하나만의 효과로 해석하지 않는다.

## 중요 호환성 기록

공식 OCHuman 실행 스크립트의 17채널 stacked condition 설정을 공개 COCO-CoAM 파일에 적용하자, attention 입력 채널이 달라 strict load가 실패했다. 이 실패는 `output/buctd_compare_v1`에 남겼으며 모델 forward는 0회다.

실제 공개 COCO 파일은 관절별 색을 사용하는 **3채널 조건 + 3채널 RGB = 6채널 입력**이다. 원저자 조건 생성 코드, 색 배열, 좌표 변환, flip test, decoder를 재사용한 compatible 설정으로 별도 v2 결과를 만들었다. 이것을 OCHuman 원 논문 benchmark의 완전한 재현이라고 부르지 않는다. modern torchvision resize antialias 사용과 패키지 버전 차이도 provenance에 기록했다. strict load는 가중치 구조 호환성 검사이지 성능 보증이 아니다.

## 데이터와 범위

| 구간 | 원본 video ID | 선택 프레임 | 표본 |
|---|---|---|---:|
| gym_seated | w-W0ug7Edag | 1199~1259, stride 3 | 21 |
| gym_inverted | 7k9gz9O2CWE | 11939~11999, stride 3 | 21 |

원본은 단일 카메라 RGB다. 선택한 42개 원본 표본은 앞 단계에서 두 사람만 있고 심판이 없음을 시각 검토했다. **전체 영상이 심판 없는지 검증한 것은 아니다.** 기존 자동 슬롯의 초기 2개 표본씩은 현재 pair가 없어 보류했다. 실제 추론 대상은 38 pair frame·76 슬롯이다. 슬롯 개수는 정확한 선수 인식 개수가 아니다. 같은 구간의 인접 프레임이므로 42개의 독립 실험 또는 독립 피험자가 아니다. 이번에는 새 영상을 추가하지 않았다.

## 기술적 결과

전체 14설정 상세표: `data/derived/two_athlete/buctd_audit_v1/comparison.md`.

| 설정 | 앉은 구간 knee/head 근접 flag /76 | 뒤집힌 구간 flag /76 |
|---|---:|---:|
| 기존 PMPose no_mask | 0 | 0 |
| CoAM RTMO full | 29 | 6 |
| CoAM RTMO upper | 16 | 5 |
| CoAM 3-pass | 20 | 8 |
| preNet RTMO full | 12 | 1 |
| preNet PMPose condition | 1 | 1 |
| preNet RTMO full upright | 7 | 3 |

이 flag는 예측 무릎과 예측 코가 20px 이내인 횟수다. 실제 주짓수에서 무릎이 얼굴 가까이에 올 수도 있으므로 **오류율 또는 정확도가 아니다**. 상대 선수 동일 관절의 6px 근접, 영상 안 좌표 수, RTMO 상체와의 거리 역시 정답 지표가 아니다. 특히 상체 일치는 RTMO를 조건으로 사용한 설정에 편향될 수 있다.

preNet/PMPose 조건은 새 CTD 후보 중 일부 진단이 상대적으로 덜 불안정했다. 하지만 기존 no-mask PMPose가 해당 flag에서 더 적었고, 상체 거리도 기존보다 전반적으로 좋아지지 않았다. 회전은 앉은 구간의 일부 flag를 줄이는 대신 뒤집힌 구간에서 증가시켰다. 따라서 자동 전면 적용이나 최선 모델 확정의 근거가 없다.

현재 6개 비교 표본(f1205/1229/1253/11945/11969/11993)의 PMPose·preNet/PMPose·preNet/upright 출력을 직접 시각 검토했다. 원소유권과 다른 다리 연결, 뒤집힌 자세의 팔다리 혼동, 회전 후 얼굴 근처 무릎 후보가 남았다. 이 시각 검토는 관절 GT, 전수 판정, 전문가 합의가 아니다. 원본 출력과 비교 그림을 모두 보존했다.

## 속도와 검증

- 실제 비교: CoAM original 380 + preNet original 228 + CoAM upright 152 + preNet upright 152 = **912 batch forwards**. 각 batch는 선수 2명이며 flip test를 포함한다. 추가 고정 1프레임 preNet replay 2회로 좌표·heatmap peak 차이 0을 확인했다. 이번 추가 모델 실행 총 914회이고 정답 검증은 아니다.
- RTX5070 Laptop 8GB, torch2.11.0+cu128 / torchvision0.26.0+cu128, float32·TF32 off·cuDNN deterministic. preNet 1-pass 두 사람 flip 경로 중앙값 약 0.385초, CoAM 1-pass 약 0.40초, 3-pass 약 1.21초. 검출·추적·전처리·I/O는 제외한다. 현재 구성으로 실시간이나 기존 CPU PMPose보다 빠름을 주장하지 않는다.
- 모든 실제 입력 RGB/condition SHA를 재생성했고 현재 조건 출처·회전/역변환·반복 예산·42 prefix·912회 영수증·출력 진단을 검증했다. 감사 중에는 모델을 생성/로드/실행하지 않았다. 새 41 tests(설치 D skip 0)와 기존 관련 497 tests가 C/D 각각 통과했다. 설치 D 코드·모델·원자료로 재감사한 결과의 SHA가 C 결과와 동일했다. `configs/buctd_install_verify_v1.json`과 설치 영수증을 확인한다.
- 가중치: CoAM SHA256 `522e8cf5b45b8f1a5afea3530e6bba15bbbba7da9ba3a8492d32e11c14f15b75`; preNet `951016c40de7a7e888d432034285eb511a556d4fdaeda270f46f9d8ae2bd76aa`.
- 원본 MaskPose 모델·전문가2명 head·identity feedback head는 기존 보호 SHA 검사를 유지한다. 자동 결과를 새 정답으로 넣지 않는다. 위험 경고·운영 UI·기존 결과는 변경하지 않았다.

## 논문을 향한 다음 선택

단순히 공개 모델을 더 큰 모델로 바꾸거나 같은 자동 관절을 반복 입력하는 것만으로 하체 소유권을 증명할 수 없다는 개발 판단을 내린다. 다음 우선순위는 **상체 선수 ID와 골반-무릎-발목 소유권을 함께 학습/평가하는 최소 도메인 데이터**다. 두 선수의 좌우 다리 후보를 공동 배정하고, 불확실한 관절은 보류하며, 확인된 연결만 시간적으로 유지하는 방법을 동등 예산으로 비교한다. 아직 구현/검증한 개선 성능으로 쓰지 않는다.

답지 부담을 줄이기 위해 자동 후보를 먼저 제시하고, 소수의 독립 표본에서 사람/좌우/가시성/무릎·발목 위치만 빠르게 확인하도록 설계한다. 검증용 표본은 pseudo-label 학습에 넣지 않는다. 보이지 않는 관절에는 강제 좌표를 만들지 않는다. 영상/선수/촬영 환경 단위로 train/dev/test를 나누고 같은 원본 재업로드·인접 프레임 누수를 제거한다. 새 자료는 심판 없는 두 사람 구간과 이용 권한을 확인한 뒤 포함한다.

최종 논문에서 필요한 독립 지표는 visible joint PCK·가시 관절 coverage·선수 소유권 오류·ID switch·결측/보류율·전체 지연이다. 위험 구간은 전문가 합의로 별도 정의하고 event sensitivity/false alarms per minute/선행 시간을 함께 평가한다. 현재 이 값들은 모두 미측정이다. 단일 RGB의 2D 투영각은 실제 무릎 축 회전·인대 변형·관절 하중이 아니며, 위험 동작 proxy 탐지와 임상적 부상 예측을 구분한다. 실제 부상을 유도해 데이터 수집하지 않는다.

## 문헌과 재현 범위

- [BUCTD ICCV2023](https://arxiv.org/abs/2306.07879): crowded pose의 검출 정보 병목과 조건부 추론. 초록·공식 저장소·설정·실제 코드/가중치를 검토/실행했다. CVF 본문403 및 arXiv 대용량 제한 때문에 논문 PDF 전체를 읽었다고 주장하지 않는다.
- [공식 BUCTD 코드](https://github.com/amathislab/BUCTD), [저자 연결 Zenodo 파일](https://zenodo.org/records/10039883): 공개 COCO 가중치 2종을 이번 영상에 적용했다. 원저자 COCO/OCHuman 전체 benchmark와 domain fine-tuning은 하지 않았다. 배포/재배포 전 모델·영상별 이용 조건을 별도로 확인한다.
- [BBoxMaskPose v2](https://arxiv.org/html/2601.15200v1): 방법 부분에서 잘못된 joint prompt가 mask 오류를 전파할 수 있는 점과 반복 구조를 확인했다. 전체 BMPv2를 재현하거나 해당 논문의 개선률을 우리 영상 결과로 인용하지 않는다.

## 설치 경로와 재개

`D:\Assign\JIUJITSU\tools\two_athlete\buctd_*.py`, `tests`는 동일 tools 폴더의 `test_buctd_*.py`다. 공식 소스는 `data/derived/two_athlete/vendor/BUCTD`, yacs 격리는 `runtime/buctd_v1`, 새 모델은 `models/buctd_v1`에 둔다. 비교/회전/감사/replay는 각 `buctd_compare_v2`, `buctd_upright_v1`, `buctd_audit_v1`, `buctd_replay_v1`에 둔다. 기존 모델과 설치 환경을 덮어쓰지 않는다.

예시 감사 명령(프로젝트 루트 PowerShell):

```powershell
& .\.venv-tracking\Scripts\python.exe -B .\tools\two_athlete\buctd_audit.py --compare .\data\derived\two_athlete\buctd_compare_v2 --upright .\data\derived\two_athlete\buctd_upright_v1 --vendor .\data\derived\two_athlete\vendor\BUCTD --runtime .\data\derived\two_athlete\runtime\buctd_v1 --models .\data\derived\two_athlete\models\buctd_v1 --output .\data\derived\two_athlete\buctd_audit_v1
```

새 환경/코드/설정은 새 output 폴더에서 실험한다. 기존 완료 checkpoint는 SHA/provenance가 달라지면 재개를 거부한다. 중단 시 마지막 완료 프레임부터 재개할 수 있으며, 실행 중 lock을 임의 삭제하지 않는다.
