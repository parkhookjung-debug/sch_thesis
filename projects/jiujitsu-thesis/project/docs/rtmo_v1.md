# RTMO-L 공동 다인 포즈 비교 v1

실행·검증: 2026-09-18. 결과: `D:\Assign\JIUJITSU\data\derived\two_athlete\rtmo_v1`.

## 실험 목적과 결론

기존 사람별 top-down 포즈와 다른 one-stage 구조를 실제 BJJ 개발 장면에 적용했다. [RTMO 논문, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Lu_RTMO_Towards_High-Performance_One-Stage_Real-Time_Multi-Person_Pose_Estimation_CVPR_2024_paper.html), [공식 배포](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmo)를 사용했다.

3개 영상 9장면, 전체 화면과 두 선수를 함께 담은 개발 ROI로 **18회 실제 추론**을 완료했다. 부분적으로 관중/중복 후보가 줄지만, 심한 밀착에서 두 선수의 하지 분리는 해결되지 않았다. **새 기준 모델 후보를 실행한 결과이며 정확도 향상, 자동 A/B 추적, 관절 측정 성공이 아니다.**

## 고정한 실행 조건

- 모델: 공식 `rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211.zip`, COCO17 body 출력. foot/heel/toe 출력 없음.
- 공식 다운로드: https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211.zip
- ZIP 163,241,029 bytes. HTTP Content-MD5/ETag와 일치한 MD5 `d9bafae7f4efc501790394baa32ff788`.
- ZIP SHA256 `17b361174d759d974879f9fb46d564ae658d004bfa070e6f1c9ad275d3fd6b87`.
- ONNX 175,901,910 bytes, SHA256 `090096ca90f29163cc4f67137dcc0cd4b2ee95ea0af11764fbfda88dd2ae1140`.
- `models/rtmo_l_body7_640/receipt.json`에 4개 추출 파일의 SHA256 저장. 예상 파일 이름과 기존 내용이 다르면 거부.
- rtmlib 공식 vendor commit `03a1693e59e4f7cd84582c0fb30459b3bf18ad42` 고정. preprocessing/inference 및 vendor `multiclass_nms` 재사용.
- 실제 입력 640x640, BGR, mean0/std1, 비율 유지 resize, 우측/하단 padding114. 추론 입력 PNG를 모두 보존.
- 그래프 내부 NMS: score .05, IoU .5, pre_top_k 2000, keep_top_k 50. 바깥 NMS: score .3, IoU .65. SDK 외부 score 기본 .1과 다르며 실험 전 .3으로 고정했다. 외부 threshold를 바꿔도 내부 NMS에서 제거한 후보는 되살릴 수 없다.
- preview 관절 score>=.3만 표시하고 raw17좌표·score는 전부 저장. 표시 여부는 가시성 정답이 아니다.
- 기존 두 개발 박스의 합집합 +30px을 영상 경계에 맞춘 하나의 공동 ROI. 사람별 독립 crop이 아니고, 자동 검출 ROI나 전문가 정답도 아니다.
- 원본/설정/코드/모델/출력 해시, 라이브러리 버전, resize 및 offset, inference_seconds를 저장. CPU ONNXRuntime 기존 `.venv-topdown` 사용. 패키지 추가/변경 및 BJJ optimizer step 없음.
- .venv-topdown: numpy2.4.6, opencv-python5.0.0.93, onnxruntime1.30.0, Pillow12.3.0. 실제 실행 버전의 최종 근거는 checkpoint provenance다.

## 결과와 개발자 시각 관찰

검출 수는 입력 전체에서 남은 모든 사람 후보다. 관중·중복을 포함할 수 있고 두 선수 recall이 아니다. 색/`D0` 등은 프레임마다 다른 후보 번호이며 지속 선수 ID가 아니다. 그림은 세 열 모두 같은 pair 영역을 표시하지만 전체 화면 모델은 관중을 포함한 원본 전체를 입력받았다.

| 영상 / 원본 프레임 | full / ROI 후보 수 | 시각 관찰: 정답 주석 아님 |
| --- | --- | --- |
| hC6CdluNUy8 / 30 | 4 / 4 | 두 선수 몸통 후보가 각각 보이나 배경 후보도 남음. 가려진 하지 정확도 미확정. |
| hC6CdluNUy8 / 120 | 2 / 6 | ROI의 후보 증가에 배경이 포함됨. 누운 선수와 얽힌 하지가 명확히 분리되지 않음. |
| hC6CdluNUy8 / 180 | 7 / 6 | 선수·관중 후보가 섞이고 접촉 중인 하지 배치의 모호함이 지속됨. |
| msa-iDEgKUs / 51 | 6 / 2 | ROI에서 배경 후보 감소, 두 몸통 위치에 대응하는 후보. 깊이 접힌 하지 정확도는 미확정. |
| msa-iDEgKUs / 204 | 5 / 2 | ROI 두 후보이지만 팔·다리 연결을 정확하다고 인증할 수 없음. |
| msa-iDEgKUs / 434 | 8 / 3 | ROI에도 왼쪽 제3자 후보가 남음. 수평으로 얽힌 두 선수 하지 문제 지속. |
| goucySLD3Os / 42 | 3 / 3 | 두 조건 모두 서 있는 선수에 중복으로 보이는 후보. 아래 선수 하지가 얽힌 위치에서 모호함 지속. |
| goucySLD3Os / 169 | 3 / 2 | ROI에서 위 선수의 중복 후보가 줄고 위/아래 몸통 후보가 나뉘는 양상. 하지 소유권 검증과는 다름. |
| goucySLD3Os / 359 | 3 / 1 | ROI가 한 후보만 출력. 두 선수 포즈를 함께 확보한 결과가 아니며 깊은 밀착 해결 실패 사례. |

원본에서 특정 관절이 다른 부위에 가깝다는 이유만으로 해부학적 오류를 확정하지 않는다. 위 기록은 AI 개발자의 비블라인드 관찰이며 전문가 좌표/GT/성능 수치가 아니다. 9개 미리보기 전부 검토했다.

## 보존 및 재개

신규 코드: `tools/two_athlete/rtmo_probe.py`, `test_rtmo_probe.py`. 기존 runner/전문가 UI 변경 없음.

각 장면에 `frame_00000.json/.npz/.jpg` 형식으로 원시 ONNX 결과·좌표 복원·미리보기를 저장하고 `input_00000_full.png`, `input_00000_pair_roi.png`에 실제 입력을 저장했다. `.npz`의 원시 배열은 후처리에서 변형하지 않는다. 빈 검출은 가짜 영점 포즈 대신 빈 목록이다. athlete_id=null, identity_verified=false, joint_measurements=null 유지.

3+3+3 장면으로 나누어 재개했다. 프레임별 atomic checkpoint 및 배타 lock을 사용한다. 완료 후 보존 코드로 아래 명령을 실행해 **추론 없이 무결성 확인**에 성공했다.

```powershell
Set-Location 'D:\Assign\JIUJITSU'
& .\.venv-topdown\Scripts\python.exe -B data\derived\two_athlete\rtmo_v1\rtmo_probe.py --max-samples 3
```

결과는 `Complete RTMO probe verified without inference.`. 완료 결과를 새 실행으로 집계하지 않는다. 모델/설정/코드가 바뀌면 새 폴더를 사용한다.

테스트: 새 decode/ROI 테스트10개, 도구 전체240개 및 프로젝트53개로 **293개 통과**. resize 역변환, ROI offset, 입력 배열 불변, 빈 결과, 잘못된 shape/비유한 값, NMS 원래 row index, 미승인 ID 등을 검증했다. 테스트 통과는 포즈 정확도가 아니다.

## 한계와 다음 판단

시간 정보를 쓰지 않은 9장의 개발 실험이라 ID switch/영상 추적 성능을 평가할 수 없다. 두 입력은 영상 배율과 배경 문맥이 함께 달라 순수 배경 ablation이 아니다. 동일 threshold도 다른 모델과 의미가 같지 않다. 기존 고정 참조 평가 plan에 이 결과를 몰래 추가하지 않았다.

이번 실행은 one-stage 교체만으로 깊은 가림 문제가 없어지지 않음을 보여주는 제한된 개발 관찰이다. 모든 one-stage 모델이 BJJ에서 실패한다는 일반 결론은 아니다. 다음에는 [방법 탐색 기록](method_search_v1.md)의 비디오 다인 포즈/도메인 적응을 검토한다. 정답이 생기기 전까지 accuracy=null, verified_athlete_ids=0, BJJ학습0을 유지한다.
