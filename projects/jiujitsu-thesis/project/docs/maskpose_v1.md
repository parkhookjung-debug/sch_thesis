# MaskPose 선수 영역 조건 비교 v1

2026-09-15. 프로젝트 `D:\Assign\JIUJITSU`.

## 결과 요약

**공식 MaskPose-s를 설치하고 세 장면에 실제 실행했다. 마스크에 따라 출력 대상이 달라지는 효과는 관찰했지만, 올바른 선수의 무릎·발목 인식 개선은 입증하지 못했다.** 팔/다리 혼동과 심한 가림 문제가 남는다. 자동 두 선수 추적 또는 관절 측정으로 연결하지 않았다.

이번에는 같은 모델·박스·이미지를 유지하고 영역 입력만 바꾸었다. 단순 모델 교체보다 입력 영역의 영향을 구분할 수 있지만, 수동 영역은 거친 개발용 입력이므로 이상적인 정답 마스크의 효과를 측정한 실험은 아니다.

## 실행 모델

- 근거: [BBox-Mask-Pose / MaskPose 논문](https://arxiv.org/abs/2412.01562)의 마스크 조건부 포즈 접근.
- [공식 코드](https://github.com/MiraPurkrabek/BBoxMaskPose/tree/49a070a6f8396147323b1c4959474077dbe2ce8e)를 고정하고 `MaskPose-s-1.1.0.pth` 실행. 최신 PMPose나 전체 BMP 검출-분할 반복 시스템을 실행한 것은 아니다.
- [고정 모델 설정](https://github.com/MiraPurkrabek/BBoxMaskPose/blob/49a070a6f8396147323b1c4959474077dbe2ce8e/mmpose/configs/MaskPose/MaskPose-s-1.1.0.py): ViT small, 입력 width=192/height=256, UDP heatmap, flip test 켜짐, MaskBackground alpha=0.25.
- 출력은 merged-body **23점**. 처음 17개는 COCO body이며 나머지는 thorax/pelvis/neck/head 계열이다. **23점이라는 이유로 17~22를 RTMW의 발가락·뒤꿈치로 해석하면 안 된다.** 이름 대응을 코드에서 검사했다. 하지 분석은 hip/knee/ankle 6점만 저장하고 foot 후보는 null이다.
- 모델 SHA256 검증 후 로딩했으며 `strict=True`로 모든 state_dict 키가 일치했다. 공식 API의 모델 생성/추론/전처리를 사용하고 별도 모델 구조를 재구현하지 않았다.
- checkpoint에 NumPy 및 MMEngine metadata가 있어 가중치 전용 로더는 실패했다. 고정 출처·해시를 검증한 공식 checkpoint만 PyTorch 표준 로더로 읽는다. 임의 사용자 pickle을 로딩하는 도구가 아니다.
- vendor의 LICENSE는 GPL-3.0. 모델/데이터/영상의 배포·연구 이용 조건은 별도 확인하며 일괄 사용 허가를 주장하지 않는다.

## 비교 조건

원본과 표본은 이전 실험과 같다. 1280x720, 30/120/180프레임(1.001/4.004/6.006초), 기존 개발 박스 A/B 6개. 이 영상은 이미 개발에 사용했으므로 독립 평가 자료가 아니다.

| 조건 | 입력 | 해석 |
| --- | --- | --- |
| no_mask | 같은 설정에서 MaskBackground만 제외 | 마스크 조건부로 학습된 모델의 무마스크 대조군. 별도 일반 ViTPose 모델이 아님 |
| sam2_unverified | 기존 sam2_nonoverlap_only 마스크 | 첫 프레임 사람 지정 후 자동 전파된 미검증 영역. 실패한 마스크를 그대로 비교에 사용 |
| developer_coarse | 원본을 보고 만든 거친 선수별 다각형 | 개발자 보조 입력. 전문가 정답/정밀 segmentation/자동 인식 결과가 아님 |

총 3프레임 x 2대상 x 3조건 = **18포즈**. 모든 조건에 같은 개발 박스를 사용하므로 SAM 조건도 전체 자동 검출 파이프라인은 아니다. 개발 마스크는 모델 결과를 본 뒤 수정하지 않았고, 120프레임은 심한 가림 때문에 특히 불완전하다. 겹침을 강제로 지워 정답 소유권을 만든 것처럼 처리하지 않았다.

공식 alpha=0.25는 마스크 밖 밝기를 75% 남긴다. foreground 유지, background 100→75, 누락 마스크 오류를 공식 transform으로 확인했다. API는 raster mask를 외부 contour polygon으로 바꾸므로 작은 경계 변화나 내부 구멍 소실이 가능하다. 저장한 raw mask를 실제로 적용된 완벽한 pixel mask라고 해석하지 않는다. 별도로 모델 data_preprocessor 출력 tensor를 캡처해 실제 affine RGB 입력을 저장했다.

## 관찰 결과

다음은 개발자 시각 검토이며 독립 전문가 정답이 아니다.

- **30프레임:** 세 조건의 포즈가 비슷하다. 몸이 비교적 분리되어 있을 때 마스크 추가의 큰 변화는 보이지 않는다. 정확도 향상 여부는 미측정.
- **120프레임:** 두 몸이 겹친 상태에서 hip/knee/ankle 후보가 몸통에 몰리거나 다른 위치로 바뀐다. 개발 마스크에서도 올바른 다리 연결이 확인되지 않는다. 가린 관절을 관측한 것처럼 사용하면 안 된다.
- **180프레임 A:** 무마스크 조건에서 배경 관중 쪽에 놓이던 골격이 SAM/개발 영역 조건에서는 앞쪽 선수로 옮겨지는 양상이다. 하지만 바닥을 짚은 팔에 무릎·발목 후보가 붙는 오류가 남는다. 대상 선택 변화와 해부학적 정확성은 별개다.
- **180프레임 SAM A:** 실제 입력 마스크는 대체로 머리만 잡고 있다. 그 조건에서 전신 모양이 출력된다고 전신 segmentation이나 관절 소유권을 인정할 수 없다.

동일 모델의 무마스크 출력과 비교한 하지 12후보(A/B 각 6점)의 원본 좌표 변화:

| 프레임 | SAM 조건 중앙값 / 최대 | 개발 영역 조건 중앙값 / 최대 |
| --- | --- | --- |
| 30 | 1.94 / 4.30 px | 2.36 / 6.15 px |
| 120 | 14.35 / 30.26 px | 26.34 / 147.59 px |
| 180 | 117.00 / 304.78 px | 112.77 / 318.88 px |

**위 수치는 조건 민감도이지 정답 대비 오차, 정확도 향상 또는 시간 추적 안정성이 아니다.** 보이는 점을 전문가가 확정하지 않아 정확도/소유권 오류율은 계산하지 않았다. 다른 모델의 raw score와 직접 비교하지 않는다. 렌더링은 score>0인 화면 내 후보를 보여줄 뿐, 가시성 승인이 아니다.

18포즈 추론 호출 시간 합계 약 1.45초(CPU 4 threads, 모델 로딩/그림 저장 제외). 전체 처리 속도나 실시간 추적 성능이 아니다.

## 파일과 검증

- 실행 도구: `tools/two_athlete/maskpose_probe.py`
- 개발 영역: `tools/two_athlete/maskpose_regions_v1.json`
- 진단 도구: `tools/two_athlete/maskpose_audit.py`
- 결과: `data/derived/two_athlete/maskpose_v1`
- 진단 결과: `data/derived/two_athlete/maskpose_audit_v1/audit.json`
- 모델 출처: `data/derived/two_athlete/maskpose_setup.json`

`frame_*.jpg`는 위에서부터 무마스크/SAM/개발 영역, 왼쪽은 입력 A/오른쪽 입력 B다. 이는 출력 신원 확인을 뜻하지 않는다. `pose_*.jpg`는 조건별 그림, `inputs_*.jpg`는 raw 영역과 실제 모델 입력이다. `input_*.png`는 실제 RGB crop, `mask_*.png`는 raw 조건 마스크다. `frame_*.npz`의 xy=(3,2,23,2), scores=(3,2,23), 조건 순서는 no_mask/sam2_unverified/developer_coarse다.

프레임 JSON, 모델/입력/코드/결과 해시, 환경 패키지 버전, 실행 스냅샷과 helper를 보존했다. 1+1+1 분할 실행 및 완료 스냅샷 무추론 재검증을 통과했다. 기존 CUDA/RTMW 환경과 결과, 독립 전문가 작업은 변경하지 않았다.

테스트: 전체 **138개**(추적/주석 85, 데이터 53) 통과. 추가된 MaskPose 계약 테스트는 9개이며 공식 masking transform 검증은 별도다. 전용 환경 `pip check`도 통과했다. 테스트 개수는 모델 인식 정확도가 아니다.

## 재실행

전용 `.venv-maskpose`: torch 2.1.2+cpu, torchvision 0.16.2+cpu, numpy 1.26.4, opencv-python 4.9.0.80, mmcv 2.1.0 Windows CPU wheel, mmengine 0.10.7, mmpretrain 1.2.0, mmdet 3.3.0. 전체 패키지는 checkpoint provenance에 기록했다. 기존 환경에 이 버전을 덮어 설치하지 않는다.

```powershell
Set-Location D:\Assign\JIUJITSU
& .\.venv-maskpose\Scripts\python.exe -B data\derived\two_athlete\maskpose_v1\runner_snapshot.py `
  --source data\derived\youtube_smoke\hC6CdluNUy8\source.mp4 `
  --packet data\derived\two_athlete\pose_reacquisition_v1\raw_review `
  --boxes tools\two_athlete\topdown_boxes_v1.json `
  --regions tools\two_athlete\maskpose_regions_v1.json `
  --model data\derived\two_athlete\models\MaskPose-s-1.1.0.pth `
  --vendor data\derived\two_athlete\vendor\BBoxMaskPose `
  --sam data\derived\two_athlete\sam2_nonoverlap_only `
  --output data\derived\two_athlete\maskpose_v1 --max-samples 1
```

완료 폴더는 재추론하지 않는다. 설정/마스크/모델/코드를 바꾸면 새 결과 폴더를 사용한다. 전체 BMP나 PMPose용 패키지까지 설치한 환경이 아니며 이번 MaskPose 실행 범위만 확인했다.

## 다음 판단

무마스크 대비 영역 조건의 반응은 있지만 거친 영역만으로 해부학적 혼동이 해결되지 않았다. 이 작은 실험만으로 MaskPose 접근 자체가 실패했다고 일반화하지 않는다. 지금 바로 관절각 또는 위험 분류로 넘어가지 않는다.

다음 우선순위는 **소수 BJJ 정답을 확보한 뒤 현재 모델을 기준으로 도메인 적응과 조건 비교를 평가하는 것**이다. 기존 원본 검토 UI에서 우선 30/120/180프레임의 선수 소유권·좌우·보이는 관절을 독립 검토한다. 12점 기준 검토자당 72항목이며 가린 점은 추측 좌표 대신 가림/판단 불가로 남긴다. 세 프레임 자체로 학습/성능 일반화를 주장하지 않고, 별도 경기/선수의 추가 영상이 필요하다.

추가 개발을 한다면 선수별 마스크 품질과 body pose 정확도를 따로 평가하고, 회전/더 큰 모델/추가 학습은 고정 검증셋에서 비교한다. foot head와 시간 연결은 올바른 선수·부위의 관측점 확보 후 별도 검증한다. 독립 주석이 비어 있는 동안 인식 향상률을 만들거나 AI 후보를 정답으로 되먹이지 않는다.
