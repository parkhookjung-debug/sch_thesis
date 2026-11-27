# 논문 기반 포즈-마스크 재분석 v1

완료: 2026-09-17. 프로젝트: `D:\Assign\JIUJITSU`.

## 결론

공식 PMPose-S와 SAM-pose2seg 가중치를 연결하여 두 영상의 고정 6프레임에서 실행했다. PMPose 비교 24포즈, 자동 마스크 12개, 마스크 조건부 재분석 12포즈를 보존했다. 마지막 재분석 4프레임은 이전 체크포인트에서 이어 완료했다.

**인식 정확도 개선은 입증되지 않았다.** 선수별 고정 개발 박스를 사용하는 구성으로, 자동 검출/ID 추적 완료가 아니다. 심한 접촉에서 다른 선수의 관절 후보가 마스크 입력으로 전달되고, 두 사람을 함께 포함하는 영역과 혼합 포즈가 남았다. 관절 측정 승인 0개, 실제 학습 0 step이다.

## 참고한 1차 자료와 적용 범위

| 자료 | 근거 및 실제 적용 |
| --- | --- |
| [ProbPose: A Probabilistic Approach to 2D Human Pose Estimation, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Purkrabek_ProbPose_A_Probabilistic_Approach_to_2D_Human_Pose_Estimation_CVPR_2025_paper.html) | 좌표 외에 activation-window presence, visibility, expected OKS를 구별하는 확률적 표현. PMPose 공식 출력의 서로 다른 필드를 별도로 저장했다. |
| [BBoxMaskPose v2: Expanding Mutual Conditioning to 3D, arXiv:2601.15200v1](https://arxiv.org/abs/2601.15200v1) | 2026년 preprint로 인용하며 학술지 게재로 표기하지 않는다. PMPose의 마스크 조건부 포즈와 마스크 재분석 연결을 참고했다. 본 실험은 2D 구성요소 실험이다. |
| [SAM-pose2seg: Pose-Guided Human Instance Segmentation in Crowds, arXiv:2601.08982v2](https://arxiv.org/abs/2601.08982v2) | 높은 예측 가시성의 관절 3개를 사용하는 사람 분할. 공식 SAM-pose2seg Hiera B+ 가중치로 실제 마스크 생성. [CVWW 2026 proceedings](https://cmp.felk.cvut.cz/cvww2026/assets/pdfs/CVWW26_proceedings.pdf)도 참고. |
| [저자 공식 코드 및 모델 안내](https://github.com/MiraPurkrabek/BBoxMaskPose) | vendor commit과 가중치 해시를 고정했다. vendor 원본 수정 없이 Windows 및 런타임 어댑터를 별도 구현했다. |

논문의 일반 벤치마크 결과를 주짓수 정확도로 옮겨 쓰지 않는다. 이 실험의 관찰은 위 논문의 성능 재현 결과도, 부상 예측 검증도 아니다.

## 실험 설계

- 첫 영상 `msa-iDEgKUs`: 51, 204, 434프레임. A는 빨간 복장, B는 검은 복장.
- 둘째 영상 `goucySLD3Os`: 42, 169, 359프레임. A는 녹색 상의/버건디 하의, B는 검정/흰색 복장.
- A/B는 영상 내부 개발용 대상 이름이다. 영상 간 동일 인물을 의미하지 않는다.
- 기존 `cross_video_pose_v1` 및 `cross_video_mask_v1`과 프레임/박스를 고정했다. 모두 이미 개발에 사용한 표본이며 held-out test가 아니다.
- PMPose 조건은 `no_mask`, `developer_coarse`. 두 조건 각각 12포즈. 이전 MaskPose의 해당 조건과 실제 affine RGB 입력 24개가 픽셀 단위로 일치함을 검사했다.
- 자동 마스크 입력은 PMPose **no_mask**의 23개 body 후보 중 화면 안에 있는 예측 가시성 상위 3점. 양성 점만 사용하고 SAM bbox/음성 점 프롬프트는 사용하지 않았다.
- 생성 마스크를 같은 박스의 PMPose에 한 번 넣어 12포즈를 재분석했다. 개발자 거친 마스크는 이 단계의 추론 입력이 아니라 별도 검토 플래그용 참고 영역이다.

**전체 BMPv2 재현과 다른 점:** PMPose-S 사용, 개발자 고정 박스, 검출기/재검출 반복 없음, 독립 마스크 간 겹침 허용, 한 번의 재분석, 화면 내 프롬프트 제한. 공식 전체 구성의 PMPose-B 및 exclusive mask 처리 등과 다르다. 본 도구 이름의 refine는 추론 재분석이며, 논문의 학습 절차 PoseMaskRefine을 여기서 새로 학습했다는 뜻이 아니다.

## 관찰 결과

아래는 원본과 비교 그림을 본 개발자 관찰이며 전문가 독립 정답이 아니다. 모든 재분석 그림 6장과 마스크 그림 6장을 확인했다.

| 영상/프레임 | 재분석 후 관찰 | A/B 마스크 간 IoU | 검토 플래그가 있는 하지 후보 / 12 |
| --- | --- | ---: | ---: |
| msa / 51 | 전후 큰 배치가 비슷함. 깊게 접힌 다리의 해부학적 좌우/위치 승인 보류 | 0.001734 | 2 |
| msa / 204 | 포즈 변화가 작음. 겹친 손/발 및 접힌 하지의 정확도 미검증 | 0.004047 | 1 |
| msa / 434 | B의 하지 후보가 접촉 부위/상대 상지 부근에 남음. A 발목 가시성도 낮게 예측 | 0.032029 | 5 |
| goucy / 42 | A 하지가 B 쪽으로 뻗는 혼합 후보가 남고 일부 점은 화면 밖 | 0.000023 | 8 |
| goucy / 169 | A용 입력점 18이 B 등 부근에 놓임. A 마스크가 두 선수를 포함하고 A/B 포즈도 중복 | 0.684317 | 11 |
| goucy / 359 | A/B 무릎 후보가 같은 돌출 부위에 모임. B 발목 presence가 낮아도 visibility는 상대적으로 높음 | 0.024292 | 8 |

마스크 간 IoU는 두 **예측 마스크끼리** 겹치는 비율이지 GT 대비 분할 정확도가 아니다. 낮아도 올바른 선수 분할을 보장하지 않는다. 169프레임의 입력점-합쳐진 마스크-혼합 포즈 연결은 오류 전파 가능성을 보여 주지만, 원인 기여도를 확정하려면 프롬프트 대조 실험이 필요하다.

PMPose `no_mask` 35/72, `developer_coarse` 33/72, SAM 마스크 재분석 35/72 후보에 하나 이상의 검토 플래그가 있다. 이 차이는 정확도 향상률이 아니다. 플래그는 presence/visibility <0.5, 화면 밖, 개발 영역 관계, A/B 같은 이름 점의 근접성 등 검증되지 않은 개발 규칙이다. 플래그가 없어도 자동 승인하지 않는다.

**이전 문서 해석 보완:** 무릎 후보가 상체 가까이 있다는 사실만으로 오인식으로 단정할 수 없다. 주짓수의 깊은 굴곡 자세를 고려해야 한다. 기존 문서의 해당 표현은 개발자 의심 사례로 읽고, 해부학적 정답으로 확정하지 않는다.

## 출력의 의미와 제한

- `keypoint_scores == keypoints_oks`: 모델의 expected OKS. 실제 정답 대비 측정한 OKS가 아니다.
- `keypoints_probs`: activation-window presence. `keypoints_visible`: 예측 가시성. 어느 것도 선수 소유권 확률 또는 BJJ에서 보정된 정확도 확률이 아니다.
- 원시 좌표를 보기 좋게 수정하거나 가림 뒤의 정답을 만들어 넣지 않았다. 포즈 확률 지도는 초기 `pmpose_v1`에 보존했다. 재분석 단계에는 원시 좌표/확률 필드/마스크/비교 그림을 보존하며 확률 지도나 실제 affine RGB를 추가 저장하지는 않았다.
- 23개는 body 포인트이며 발가락/뒤꿈치 모델이 아니다. 발목의 배굴/저굴, 실제 축 회전, 토크 또는 부상 확률을 이 결과에서 산출하지 않는다.
- 정지 표본 실험이므로 IDF1/HOTA, 시간적 관절 안정성, 연속 영상 복구는 이번 결과로 평가하지 않았다.
- 영상 사용조건, 원래 재생속도/편집 컷 및 경기 그룹 검증은 별도 과제다. 기존 독립 전문가 주석은 수정하지 않았다.

## 코드와 저장 위치

프로젝트 루트 기준:

- `tools/two_athlete/pmpose_probe.py`, `test_pmpose_probe.py`
- `tools/two_athlete/pose_mask_refine.py`, `test_pose_mask_refine.py`
- `data/derived/two_athlete/pmpose_v1`: 완료 6/6. 비교 24포즈, 확률 지도, 실제 입력, 코드/입력 스냅샷.
- `data/derived/two_athlete/pose_mask_refine_v3/sam`: 완료 6/6, 마스크 12개와 입력점/원시 모델 점수.
- `data/derived/two_athlete/pose_mask_refine_v3/pose`: 완료 6/6, `predicted_unverified` 6프레임/12포즈, 빈 마스크 보류 0프레임.
- `pose_mask_refine_v1`, `v2`: 의존성/Windows 경로 호환 문제로 중단된 초기 실행. 성공 결과로 합산하지 않고 그대로 보존.

대표 검토: `pose_mask_refine_v3/sam/frame_00004.jpg`와 `pose_mask_refine_v3/pose/frame_00004.jpg`. 처음은 입력점/마스크, 두 번째는 위쪽 no_mask와 아래쪽 재분석 포즈다. 좌우는 입력 대상 A/B로 실제 출력 소유권 인증이 아니다.

## 재현 및 무결성

- vendor commit: `49a070a6f8396147323b1c4959474077dbe2ce8e`. 이번 종료 시 `git status --porcelain`은 비어 있음.
- 공식 HF revision: `cfc89052cf16655a52889f1f4e1b866e74a6c19c`.
- PMPose-S SHA256: `7255986ab80a4e2c7b60f135fd4b0ffb9438991f21ac1c23a7c54cd1ecf79bee`.
- SAM-pose2seg SHA256: `c89ee52fdc323f61ec5c52075d49bebb7b4e76f39b4e1e0c87b331bf0dcd3b98`.
- PMPose는 `.venv-maskpose` CPU, SAM은 `.venv-tracking` CUDA. 모델 체크섬 확인 후 strict state loading. 기존 가상환경 패키지는 변경하지 않음.
- SAM 부가 의존성은 `data/derived/two_athlete/runtime/sam_pose2seg_v1`에 분리. hydra-core 1.3.2, omegaconf 2.3.0, antlr4-python3-runtime 4.9.3, tqdm 4.67.1, iopath 0.1.10, portalocker 2.10.1, pywin32 311. 실행 출처/패키지 정보는 각 체크포인트 참고.
- GPU float32/TF32 비활성화. 장비/런타임 변경 시 완전한 수치 동일성을 보장하지 않는다.
- GPL-3.0 공식 코드와 모델/영상별 이용조건을 배포 또는 학습 전에 따로 확인한다. 실행 가능함이 재배포 허가를 뜻하지 않는다.

체크포인트 SHA256:

| 출력 | 해시 |
| --- | --- |
| PMPose | `85353f036a9a0427b9e56f050c0579c35f49d88eec0fff0317aa98cae86022dd` |
| SAM | `39b4303c858ef6171654b550ca8c4b509d578a5b99993771ed7ace50fcc775e7` |
| 재분석 | `455d08c73a6bb77b8c724ed8a62ffe1f7351cee45e0b9e471a7f8a169076e40b` |

프레임별 원자적 저장과 코드/입력/완료 산출물 해시 검증을 사용한다. 다음 명령은 **이미 완료된 결과에서 재추론 없이 검증 종료**하며, 모두 통과했다. PowerShell 프로젝트 루트에서 실행한다.

```powershell
& .\.venv-maskpose\Scripts\python.exe -B data\derived\two_athlete\pmpose_v1\pmpose_probe.py --max-samples 2
& .\.venv-tracking\Scripts\python.exe -B data\derived\two_athlete\pose_mask_refine_v3\sam\pose_mask_refine.py --stage sam --max-samples 2
& .\.venv-maskpose\Scripts\python.exe -B data\derived\two_athlete\pose_mask_refine_v3\pose\pose_mask_refine.py --stage pose --max-samples 2
```

전체 회귀 테스트: 추적/포즈/검토 도구 **127개**, 데이터 도구 **53개**, 합계 **180개 통과**. 신규 PMPose 8개와 refinement 7개 포함. 테스트는 입력 검증, 출력 계약 및 재개 등 소프트웨어 검증이며 영상 인식 정확도 시험이 아니다.

## 다음 단계 제안: 선수 소유권 프롬프트 대조

이번 단계는 여기서 종료한다. 사용자 승인 후 다음의 제한된 실험을 우선한다.

1. 기존 자동 상위 3점 조건을 고정 기준으로 둔다. 개발자가 명확하게 확인 가능한 선수별 점을 지정한 진단 조건과 비교한다. 수동 도움 횟수/시간을 기록하고 자동 추적 성공으로 합산하지 않는다.
2. 애매한 점을 임의로 확정하지 않고 보류한다. 상대 선수의 확인된 점을 음성 프롬프트로 사용할 조건을 별도 분리해 오류 전파 여부를 살핀다. SAM-pose2seg의 원래 양성 3점 조건과 다르므로 새 실험 폴더/버전으로 관리한다.
3. 독립 검토자가 원본에서 지정한 선수 소유권/가시 관절 정답으로 평가한다. 같은 6장은 개발 진단 전용이고, 성능 주장은 별도 경기/선수 단위 검증셋에서 한다.
4. 검증된 BJJ 학습 표본과 사용조건/그룹 분할을 확보한 뒤 소규모 도메인 적응을 진행한다. 현재 공개 BJJ 자동 주석을 독립 GT로 바꾸거나, 학습을 실행한 것으로 보고하지 않는다.

이 대조로 프롬프트 소유권을 바로잡아도 하지 오인식이 남는지 분리한 다음, 추가 학습과 모델 변경의 우선순위를 정한다.
