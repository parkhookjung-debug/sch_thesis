# 단일 카메라 BJJ: 다리 가설, 영상 대응, 신체 부위 검사의 비교

작업일: 2026-10-03. 프로젝트: `D:\Assign\JIUJITSU`.

## 이번 단계의 결론

연구 목표는 선수별 무릎·발목 추적과 위험 동작 검토이다. **이번 단계에서 두 선수의 하체 소유권이나 부상 전 경고 성능을 입증하지 못했다.** 구현은 진전했지만 새로운 방법을 운영 기본값으로 승격하지 않는다.

독립적인 픽셀 신체 부위 분할을 추가해 관절 후보와 화면의 팔/다리 영역 사이의 충돌을 검사했다. 일부 교육 장면에서 시간 연결이 달라졌으나, 역자세의 잘못된 관절·골반 위치와 경기의 심판/선수 혼합 골격은 남았다. 후보를 늘리거나 보류하는 것과 실제 정확도를 높이는 것은 다르다.

## 문헌에서 가져온 것과 실행 여부

| 근거 | 적용 판단 | 이번 실행 |
|---|---|---|
| Sun et al., WACV 2024, Rethinking Visibility | 검출 점수를 가시성으로 간주하지 않고 관측/추정/보류를 구분 | 개념 반영; 논문 네트워크 재현 아님 |
| HUPOR, ECCV 2022 | 보이는 관절 검출과 가려진 관절 추론을 구분 | 검토만; 모델 실행하지 않음 |
| Xiao et al., ECCV 2018, Simple Baselines | 과거 이미지 대응을 포즈 연결의 근거로 활용 | 우리 인과적 연결 구현; 전체 공식 추적기 재현 아님 |
| Teed & Deng, ECCV 2020, RAFT | 기존 LK 대응의 취약성을 학습된 밀집 영상 대응으로 대조 | Torchvision 공식 RAFT-Small C_T_V2 CUDA 실행 |
| Li et al., Self-Correction for Human Parsing, TPAMI DOI 2020 | 관절 검출과 별도로 신체 부위 픽셀 범주를 검사 | 저자 제공 SCHP Pascal-Person-Part 가중치 + 공식 구조; 추론 호환 계층 적용 |
| Sapiens2, arXiv:2604.21681 | 29부위 분할 대안 | 소스/환경 검토만; 라이선스 용도 확인 필요로 모델 다운로드·추론 보류 |

SCHP의 자기교정 학습을 우리 BJJ 자료에 재현한 것은 아니다. 공개 사전학습 모델을 **보조 관측기**로 사용했고, 출력은 정답 또는 전문가 주석으로 저장하지 않았다. Sapiens2를 실행했다고 서술하면 안 된다. 최신이거나 파라미터가 큰 모델이 BJJ에서 최선이라는 결론도 없다.

## 실험 계약

- 기존 3영상 4구간, 각 21관측, 총 84관측을 고정했다. 모두 개발용이며 독립 시험셋이 아니다. 640x360, 원본 프레임 3장 간격, 네 구간 합 약 8.8초. 84장의 실제 연속 카메라 30fps 처리가 아니다.
- 기존 RTMO 원시 후보, 상체 그룹, 임시 ID, 이미지/PTS/샷 경계를 그대로 사용했다. 프레임 3762 앞의 수동 확인된 컷을 넘는 흐름 연결을 금지했다. 새 포즈 모델 추론/새 영상/학습/인간 주석은 0이다.
- 기준선은 기존 상체 그룹 추적기의 하체 출력이다. 동일 84관측에서 과거 출력과 정확히 일치함을 확인했다. 심판·관중도 포함된 임시 **all-person ID**이며 선수 A/B로 검증된 것이 아니다.
- 미래 프레임 또는 실제 카메라의 두 번째 시점을 사용하지 않는다. RAFT의 역방향 흐름은 현재/과거 두 프레임 사이의 일관성 검사이며 미래 프레임 접근이 아니다.

## 새로운 구성

1. 상체 그룹 안의 여러 원시 포즈에서 다리 가설을 따로 보존한다. 한 다리의 무릎·발목, 가능한 골반은 **같은 현재 프레임의 같은 원시 후보**에서 가져온다. 서로 다른 선수/원시 후보의 점을 평균하거나 재조립하지 않는다.
2. 무릎·발목이 있는 가설은 골반이 없더라도 부분 가설로 지원한다. 골반이 없으면 무릎각은 산출하지 않는다. 이번 실제 실험에서는 새 방식의 부분 가설 출력이 0이었다. 지원 기능과 관측 성과를 구분한다.
3. 기존 임시 상체 ID와 과거 다리 가설을 시간적으로 연결한다. 선택 대안 간 여유, 최대 시간 공백, 3관측 확인, 샷 초기화, 전체 하퇴 중복 보류를 적용한다. 동일 발목 하나의 중복·접촉을 전부 해결하는 알고리즘은 아니다.
4. LK 또는 RAFT는 이전 가설의 이동 근거로만 사용한다. 흐름으로 예측한 점을 새 관측 관절로 출력하지 않는다. 현재 검출에 무릎·발목이 없으면 관절을 생성하지 않는다.
5. 독립 SCHP 표면 신호를 추가한다. 하퇴 선분 내부 5위치의 팔/다리 softmax 질량을 표본화한다. 팔 질량>=0.6, 다리<0.25이면 후보를 보류한다. 다리>=0.5는 `leg_surface_supported_unverified`; 그 외는 미확인이다. 임계는 사전에 고정한 탐색값이며 보정된 확률/의학 기준이 아니다.
6. 가려진 정상 다리 위의 팔도 같은 충돌을 만들 수 있다. 따라서 `incompatible_arm_surface`는 **오검출 정답**이 아니라 해당 표면으로 현재 관절을 검증할 수 없다는 신호다. 다리 표면이 맞아도 다른 선수의 다리일 수 있다.

새 기능은 `candidate_filter`로 연결하며 기본값은 기존 동작이다. 현재 측정 적격성, 선수 소유권, 실제 가시성은 모두 미검증 상태로 유지한다. 특히 보조 검사는 하퇴 표면에 한정되어 잘못된 골반을 직접 교정하지 않는다.

## 같은 입력 비교 결과

아래는 **프레임-다리 가설 수**다. 사람 수, 실제 다리 수, 정확한 관절 수, PCK, IDF1, 임상 위험 사건 수가 아니다. 한 다리의 여러 시간 관측이 반복 집계되며 심판 가설도 포함한다.

| 개발 구간 | 기존 기준선 완전 가설 | 시간만 | LK | RAFT | RAFT+부위 보류 |
|---|---:|---:|---:|---:|---:|
| 앉은 교육 | 35 | 33 | 36 | 36 | 43 |
| 역자세 교육 | 60 | 51 | 20 | 35 | 31 |
| 심판 포함 경기 | 21 | 9 | 6 | 10 | 10 |
| 두 선수 밀착 경기 | 13 | 1 | 0 | 0 | 0 |
| 합계 | 129 | 94 | 62 | 81 | 84 |

기준선에는 별도로 부분 가설 2개가 있고, 새 방식에는 없다. 총 비교 기회는 404 group-leg 슬롯이다. `84/404`를 실제 선수 추적 성공률로 해석하면 안 된다. RAFT는 LK보다 후보 유지가 늘었지만 같은 게이트가 아니다: RAFT는 FB<=1.5px, LK는 FB/광도 게이트를 함께 쓴다. 코어 모델만의 정확한 인과 효과로 분리할 수 없다.

SCHP는 84관측의 492개 원시 하퇴 가설에 부위 증거를 부여했다. 다리 표면 지지336, 미확인106, 팔 표면 충돌50. 상체 사용 가능한 후보의 연결 단계에서는 479개 중50개를 보류했다. 이50개가 실제 오검출50개라는 뜻은 아니다. 전체 신체부위 가설492와 연결에서 평가된479의 차이는 상체 사용 불가능한 후보다.

추적 결과는 교육의 후보 증가7, 역자세의 순감소4, 경기 변화0이다. 총합+3을 정확도 상승이라고 부르지 않는다. 개발자가 12개 접촉 시트/84관측을 시각 확인했다. 추가된 교육 골격 중에는 골반 연결이 의심스러운 가설도 있으며, 역자세에는 팔 주변을 다리로 잡는 오류와 부위 분할 자체 오류가 남는다. 밀착 경기0은 안전한 경고0 또는 성공이 아니라 추적 실패다.

## 계산 비용과 재현성

- 실제 장치: NVIDIA GeForce RTX 5070 Laptop GPU. CUDA Torch2.11.0+cu128, Torchvision0.26.0+cu128. RAFT-Small 원본 RGB640x360,12업데이트, FP32, 양방향 batch2.
- RAFT 79인접쌍/158방향, 모델 호출79+warmup3=82회. batch2 중앙50.50ms,p95 53.64ms. 전처리/전송/CPU복사 포함, 포즈/추적/저장/표시/카메라 제외. 학습0. GPU peak allocated 약376MB는 전체 GPU 사용량이 아니다.
- SCHP Pascal-Part 입력512x512, 공식 BGR 정규화와 affine/역변환, FP32,7부위. 12파일럿 후 동일12캐시 재사용+72추론으로84확장. 총 실제 신규모델84회+각 실행 warmup3회씩=90회. 전체 관측 timing 중앙69.65ms,p95 73.92ms; 새72회 중앙69.96ms,p95 74.02ms. 포즈/추적/표시/저장/카메라 제외. peak allocated 약494MB.
- 이번 단계 총 신규 GPU 모델 호출172회=RAFT82+SCHP90. 새 포즈 forward0, 학습0, 새 영상0, 새 주석0. Transformers5.18.0 격리 환경의 Sapiens2 클래스 import만 성공했으며 그 모델 forward0.
- CUDA 런타임에는 SciPy가 없어 기존 C `output/ort_directml_runtime_v1` 격리 SciPy 경로만 참조했다. 기존 패키지를 바꾸지 않았다. SCHP는 원본 InPlaceABN C++를 빌드하지 않고 평가 전용 `abs(weight)+eps`와 running-stat 계산식을 이식했다. 모든66,717,246파라미터를 strict state_dict로 로드했다. 공식 커널과 bitwise/벤치마크 mIoU 동등성은 미검증이다.
- 원본 SCHP MIT 라이선스·코드·저자 제공 가중치를 함께 보관했다. commit `eb84c432cc697f494d99662a05f2335eb2f26095`. 가중치267,422,621bytes, SHA256 `3b03d343c39fb0696f75d45c44c67b2fc23f5d0bf0925a82c0465e415799fa85`. 저자가 게시한 외부 전체해시는 없으므로 다운로드 후 고정한 해시다.
- RAFT SHA256 `01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27`, 공식 URL/해시 prefix 확인 후 고정했다.
- 캐시 후처리1~수ms를 실시간 전체 처리속도라고 쓰지 않는다. RAFT 약50ms와 분할 약70ms 비용이 추가되므로 현재 구성은 **오프라인 분석/보조 관측 실험**이며 실시간 개선 성과가 아니다. 이전 전체 재생약134~158ms도 여전히 별도 조건이다.

## 파일과 검증

- `data/derived/two_athlete/limb_hypothesis_v1`: 시간만/LK.
- `.../raft_flow_v1`: 고정한79쌍의 양방향 흐름.
- `.../limb_hypothesis_raft_v1`: 동일 기준선/시간만/RAFT.
- `.../schp_parts_v1`: 사전 지정12프레임 파일럿.
- `.../schp_parts_sequence_v1`: 84프레임,12캐시 재사용.
- `.../limb_parts_ablation_v1`: RAFT와 RAFT+부위 보류 비교 JSON/GIF/12접촉 시트.
- `.../limb_motion_audit_v2/audit.json`: 496등록 artifact SHA,84기준선 일치,496출력 가설의1488같은 현재 원좌표,79샷내인접쌍,479부위판정/50보류,12캐시 완전일치 확인. 카운트는 여러 대조 조건의 중복 확인을 포함한다.
- `.../limb_motion_evidence_v1`: 후보가 늘어난 두 프레임, 줄어든 프레임, 미해결 경기 프레임과 개발자 관찰 기록. 전문가 정답이 아니다.
- 관련 회귀 테스트141개 통과: 기존101+가설20+RAFT7+부위9+부위필터4.

실험 출력에는 각 당시 코드 snapshot이 있다. 현재 코드로 과거 실험을 재실행하면 코드해시 계약이 달라질 수 있으므로 **당시 폴더의 snapshot**을 사용한다. 완료 상태에서 재실행은 해시 확인만 하며 추론을 반복하지 않는다. 중단한 폴더는 checkpoint로 이어간다. 운영 UI/기본 모델/기존 전문가·사용자 head는 수정하지 않았다.

재개 예시, PowerShell:

```powershell
Set-Location 'D:\Assign\JIUJITSU\tools\two_athlete'
& 'D:\Assign\JIUJITSU\.venv-maskpose\Scripts\python.exe' limb_motion_audit.py --root 'D:\Assign\JIUJITSU' --output 'D:\Assign\JIUJITSU\data\derived\two_athlete\limb_motion_audit_v2'
```

새 분할 실행은 추적 CUDA Python에 격리 SciPy를 추가한다. 아래 경로는 이 작업 환경에 고정되어 있다. 과거 완료 실험은 당시 snapshot 파일을 지정한다.

```powershell
& 'D:\Assign\JIUJITSU\.venv-tracking\Scripts\python.exe' -c "import sys,runpy; sys.path.insert(0,r'C:\Users\parkh\Documents\ChatGPT\주짓수 논문\output\ort_directml_runtime_v1'); sys.argv=['schp_parts_probe.py','--root',r'D:\Assign\JIUJITSU','--output',r'D:\Assign\JIUJITSU\data\derived\two_athlete\schp_parts_sequence_v1','--all-frames','--reuse-pilot',r'D:\Assign\JIUJITSU\data\derived\two_athlete\schp_parts_v1']; runpy.run_path(r'D:\Assign\JIUJITSU\data\derived\two_athlete\schp_parts_sequence_v1\schp_parts_probe.py',run_name='__main__')"
```

## 연구 목표로 되돌아온 판단

현재 실패는 시간 연결만의 문제가 아니다. 같은 원시 후보에 실제 선수 하체가 없거나 팔/골반이 잘못 검출되고, 두 선수의 몸통이 하나로 검출된다. **잘못된 관측을 더 오래 유지하는 것으로 위험 경고의 타당성을 얻을 수 없다.** 다음 성능 단계는 같은 상체 추적 파라미터의 반복 조정이 아니라 BJJ 밀착 장면의 검출/부위/소유권을 함께 개선하는 별도 학습·평가여야 한다.

권장 설계는 상체·골반의 선수별 소유권, 관절의 실제 관측 가능성, 상충하는 하체 가설, 시간 대응을 각각 명시적으로 유지하는 구조다. 이미지에서 확인한 관측으로 재진입할 수 있어야 하고 가림 중 좌표 추정은 관측과 별도 표시한다. 단안3D를 쓰더라도 보이지 않는 실제 인대 부하·축회전을 측정했다고 말하지 않는다. SCHP는 가벼운 모델의 학습용 후보 신호로 검토할 수 있지만 자동 정답으로 사용하거나 그대로 고비용 실시간 경고에 넣지 않는다.

발목 점 하나로는 배측굴곡/저측굴곡이나 발 방향을 측정할 수 없다. 발뒤꿈치·앞발/발가락 관측, 하퇴 대비 발의 방향, 기술 단계와 대상 선수/다리 소유권이 추가로 필요하다. Heel Hook의 회전성 위험과 Knee Bar 등의 신전 접근 신호는 분리한다. 실제 부상 전 경고 성과에는 동작 사건·주의 시점에 대한 독립 전문가 기준과 실제 출력 지연이 필요하다. 임의2D각170도를 부상 임계로 쓰지 않는다.

전 프레임 답지를 요구하지 않는 최소 검증: 서로 다른 출처/선수/촬영 환경의 정상 및 밀착 구간에서 소수 핵심 프레임의 선수-하지 소유권/가시성, 사건 시작·종료·대상 다리만 독립적으로 확인한다. 사건은 전문가2명 원본 blind 검토, 모델-assisted 수정은 개발 주석으로 분리한다. 프레임이 아닌 출처·선수·세션별 분할로 PCK/IDSW/가시성별 coverage와 사건 recall/분당오경보/유효선행시간을 함께 보고한다. 경고 보류도 확인 가능한 정답 사건에서는 누락으로 세고, 완전히 가려져 판단 불가능한 구간을 따로 보고한다. 의도적 위험 동작이나 부상을 유도하지 않는다.

## 원문 링크

- [Rethinking Visibility, WACV2024](https://openaccess.thecvf.com/content/WACV2024/papers/Sun_Rethinking_Visibility_in_Human_Pose_Estimation_Occluded_Pose_Reasoning_via_WACV_2024_paper.pdf)
- [HUPOR 공식 코드](https://github.com/qihao067/HUPOR)
- [Simple Baselines, ECCV2018](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Bin_Xiao_Simple_Baselines_for_ECCV_2018_paper.pdf)
- [RAFT, ECCV2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123470392.pdf), [Torchvision RAFT-Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_small.html)
- [SCHP 논문](https://arxiv.org/abs/1910.09777), [저자 코드/모델](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing)
- [Sapiens2 공식 모델 카드](https://huggingface.co/facebook/sapiens2-seg-0.4b), [공식 라이선스](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md)
- [BJJ 부상 조사, 1140명](https://pubmed.ncbi.nlm.nih.gov/34988235/): 위험 맥락의 근거이지 단안영상 경고기의 검증 또는 각도 임계의 근거가 아니다.
