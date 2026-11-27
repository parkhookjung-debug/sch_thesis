# 과거 전신 flow 영역과 현재 검출 영역의 RTMW 재추론 대조

## 결론

2026-10-03, 기존 연속 개발 영상 4구간/84프레임에서 **현재 검출 박스와 과거 전신 포즈의 flow 제안 박스에 같은 RTMW 모델을 새로 실행**했다. 박스 선택 효과를 분리해 비교할 수 있게 됐지만, 두 선수의 하체 추적 정확도가 좋아졌다는 증거는 확보하지 못했다. 운영 모델·UI·위험 경고에 적용하지 않았다.

특히 경기 예시에서는 기존 pair 선택이 **심판과 선수 한 명**을 잡았다. 잘못 선택된 대상의 몸을 포즈 모델이 일관되게 추정하는 것은 두 선수 인식 성공이 아니다. 같은 구간에서 두 팔/다리의 소유권 혼동도 남았다. 박스 조정뿐 아니라 선수 pair 선택과 해부학적 소유권을 별도로 다뤄야 한다.

## 문헌과 실제 실행

- [Xiao et al., Simple Baselines, ECCV 2018, 3.1~3.2절](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Bin_Xiao_Simple_Baselines_for_ECCV_2018_paper.pdf): 과거 관절의 optical flow 전파로 현재 포즈 추론용 사람 영역을 제안하는 아이디어를 참고했다. 이번은 자체 구현이며 논문의 FlowNet2S/포즈 네트워크/전체 추적 시스템 재현이 아니다.
- [RTMW 논문](https://arxiv.org/abs/2407.08634): 기존 로컬 `rtmw-dw-x-l` 2D WholeBody ONNX export를 사용했다. 모델명이나 논문 제목만으로 BJJ에서 최고 성능 또는 실제 파이프라인 실시간성을 주장하지 않는다.
- [고정 rtmlib 구현](https://github.com/Tau-J/rtmlib/blob/03a1693e59e4f7cd84582c0fb30459b3bf18ad42/rtmlib/tools/pose_estimation/rtmpose.py): RGB 변환 후 동일 affine/normalization/SimCC decode를 사용했다. 실제 ONNX 입력은 288x384, 133점이다. 원 archive의 일부 192x256 메타데이터를 따르지 않고 실제 graph 크기를 검사했다. vendor padding 1.25는 두 조건 공통이다.

새 가중치 다운로드, 패키지 설치, 모델 학습, 영상 수집, 인간 주석은 모두 0이다. 기존 공개 영상의 학습·재배포 허가는 미확인이고 이번에는 이전 로컬 개발 자료의 추론만 수행했다.

## 공정한 비교 범위

| 항목 | detector_box | flow_box |
|---|---|---|
| 현재 RGB, RTMW, 크기, preprocessing | 동일 | 동일 |
| 선수 후보 ID/현재 상체/표시 기준 | 동일 | 동일 |
| 최대 입력 박스 수 | 프레임당 2개 | 프레임당 2개 |
| 박스 | 현재 RTMO 대표 후보 검출 박스 | 과거 전신 RTMO를 현재로 이동한 박스, 실패 시 검출 박스 |
| 현재 관절 출력 | 현재 RGB 새 추론 | 현재 RGB 새 추론 |

과거 seed는 두 조건에 공유된 RTMO이며, 한 조건의 새 RTMW 출력으로 다음 박스를 만드는 feedback은 없다. 따라서 이 실험은 전체 adaptive RTMW tracker가 아니라 **현재 상체가 확보된 조건에서의 causal crop ablation**이다. 현재 상체가 사라진 ID에는 두 조건 모두 추론하지 않으며, missing athlete 재검출을 해결하지 않는다.

현재 박스가 같으면 같은 프레임에서 추론 결과를 재사용한다. 총 각 조건112개 입력/합계224요청 중 실제198forward(26개 재사용). 검출 조건만 단독 실행할 때보다 빠르다는 뜻은 아니다. 두 조건 동시 비교에서 불필요한 같은 입력 추론을 줄인 것이다. 달라진 flow 박스는86/112개였다. 원 RTMO 열은 문맥용이며 RTMW와의 차이를 박스만의 개선으로 계산하지 않는다.

## 구현 규칙

1. 이전 단계와 같은 `PairSelector` 및 기존 upper grouped 결과를 사용한다. 최초 continued 어깨 폭 큰 두 ID를 유지한다. 선수·심판·관중 분류기가 아니므로 잘못된 pair가 지속될 수 있다.
2. 현재 continued ID별 원 RTMO 대표 skeleton의 17점 중 score >=0.3/영상 안 점을 과거 seed로 보관한다. 현재 검출 박스는 영상 경계로 clip한다.
3. 최대0.25초 전 seed를 기존 RAFT 양방향 캐시79쌍으로 이동시킨다. flow의 양방향 일치 검사1.5px를 통과한 점만 영역 계산에 쓴다. 최소6점, 양쪽 어깨, hip/knee/ankle 중 최소2점 필요.
4. 이동된 점들의 bounding rectangle을 각 방향15% 확장하고 최소 span32px를 적용한다. 현재 어깨가 박스 밖이거나 검출 박스 대비 면적비가0.2~2.0 밖이면 현재 검출 박스로 fallback한다. 자체 휴리스틱이며 문턱을 이번 결과에 맞춰 재조정하지 않았다.
5. 현재 raw RTMO만 이력으로 갱신한다. 컷·긴 공백은 초기화한다. 과거 전파 좌표는 영역 prior일 뿐 현재 관절 출력에 복사·보간하지 않는다.
6. 새 RTMW 결과의 hip/knee/ankle/foot 및 상체를 함께 표시한다. 모든 점은 미검증 모델 예측이며 `identity_verified=false`, `measurement_eligible=false`, `joint_measurements=null`, `risk_warning=null`이다.

영역에 상대 선수·심판이 포함될 수 있고, 필요한 팔다리가 crop 밖에 남을 수도 있다. 133점 모델이 점을 출력한다는 사실은 가시성이나 정확한 발 소유권을 보장하지 않는다.

## 결과

4구간×21표본, 원본3프레임 간격(~0.1초), 640x360. 기존3영상의 개발 표본이며 경기 두 구간은 같은 영상이다. 독립 선수/영상 test가 아니다. 84개 중 두 현재 ID 추론52프레임, 한 ID만8프레임, 추론할 ID 없음24프레임이었다. 두 ID는 실제 두 선수로 검증되지 않았다.

표의 하퇴는 현재 raw score >=0.3/영상 안 knee-ankle 쌍의 **표시 수**, near는 두 입력 ID의 같은 이름 하체점이6px 이내인 수다. 정확도 지표가 아니다.

| 구간 | 입력 slot | 달라진 flow박스 | 표시 하퇴 검출/flow | near 쌍 검출/flow | 상체 RTMO anchor 거리 중앙값 검출/flow |
|---|---:|---:|---:|---:|---:|
| seated |38|34|76 /76|1 /1|0.076 /0.084|
| inverted |38|32|76 /76|11 /8|0.076 /0.072|
| referee |21|8|34 /31|0 /0|0.059 /0.081|
| merged |15|12|18 /15|0 /0|0.128 /0.131|
| 합계 |112|86|204 /198|12 /9|전체 정확도 아님|

하체12점의 raw score 범위는 **0.797~7.419**로 확률이 아니며 모두 표시 문턱0.3보다 높았다. 표시 개수 감소는 이 문턱을 통과 못해서가 아니라 영상 밖 점이 제외돼 발생했다. 같은 이름 점이 덜 겹쳐도 실제 맞닿은 관절일 수 있어 오류 감소라고 확정하지 않는다.

두 조건 모두 비교 가능한104/104개의 상체 출력이 다른 ID보다 자신의 현재 RTMO 어깨 anchor에 가까웠다. **이것도 선수 선택 성공이 아니다.** 경기 예시에서 심판을 자신의 anchor에 맞춰 추정한 경우까지 포함되므로, 상체 proxy를 실제 소유권 정답처럼 사용하면 안 된다.

실제198forward의 model-call 구간 시간 합은22.824초, 중앙값 약110ms였다. 모델 loading/flow 준비/검출·tracking/이미지 처리 전체/시각화 시간은 포함하지 않는다. 기존 실행값과 환경이 다르므로 속도 개선 대조가 아니며, FPS·실시간 경고 선행시간은 미측정이다. 별도 재추론 검증15forward는 이 시간과 본 비교198회에 포함하지 않았다.

## 검토와 검증

- 신규25tests 포함 C437관련 회귀 통과. `.venv-topdown`에서도 신규25tests 통과. maskpose 환경은 NumPy1.26.4/OpenCV4.9.0, 추론 환경은 NumPy2.4.6/OpenCV5.0.0/ORT1.30.0. 기존 환경을 변경하지 않았다. SciPy 없는 topdown 환경과 분리해 준비·감사를 maskpose에서 수행했다.
- `infer --max-frames 8` 후 `--max-frames 84`로 실제 중단 지점 재개했다. 프레임별 checkpoint/SHA/잠금; 모델·vendor tracked commit/전체vendor Python SHA·pipeline·코드·원자료·보호4파일 검증. 완료 실행은 모델을 로드하지 않는다.
- 전체84개 박스/이력 재계산, 각 구간 앞11개 합44개의 prefix 일치 확인. 현재 RGB/박스/추론 reuse index/출력 claims/표시 진단/집계 재계산을 감사했다. 저장한 RTMW 값 전체를 다시 neural forward한 감사는 아니다.
- 별도 검증으로 각 구간에서 처음 박스가 달라진 프레임1208/11948/949/3738을 다시 추론했다. 4프레임/15forward, raw 좌표·score 차이는 모두0. 이 4개 선택은 출력이 아니라 입력 박스 변화 기준이며 전체84개 재추론/독립 정확도 검증은 아니다.
- 시각 검토는 4example+3sheet의 중복 없는24/84개 프레임만 했다. 원 영상 가시성·해부학적 좌표는 독립 전문가 정답 미확보. GIF 전재생·출력 전수검토를 했다고 주장하지 않는다. `configs/flow_roi_visual_review_v1.json` 참조.
- 검토 화면에서 seated/inverted의 팔-다리·상대 신체 소유권 혼동 의심이 남는다. referee f961 및 후반 sheet는 심판을 선택한 상태가 분명하고, f979 이후 검토 구간은 심판만 남은 출력이다. merged f3756도 심판과 한 선수만 추론한다. 이는 개발자 역할 검토이며 관절 GT가 아니다.

## 보존과 재개

`D:/Assign/JIUJITSU/data/derived/two_athlete` 아래 `flow_roi_packet_v1`, `flow_roi_compare_v1`, `flow_roi_audit_v1`, `flow_roi_reinfer_v1`에 저장한다. 핵심 코드 snapshot과 실험 원자료 의존성이 있어 독립 전체 배포 패키지는 아니다. 기존 모델·주석·이전 snapshot·운영 경고 설정은 덮어쓰지 않는다. 설치 검증은 `RESUME.md` 최신 블록 참조.

```powershell
D:/Assign/JIUJITSU/.venv-topdown/Scripts/python.exe -B D:/Assign/JIUJITSU/tools/two_athlete/flow_roi_experiment.py infer --packet D:/Assign/JIUJITSU/data/derived/two_athlete/flow_roi_packet_v1/packet.json --output D:/Assign/JIUJITSU/data/derived/two_athlete/flow_roi_compare_v1 --max-frames 84
```

## 다음 승인 시 우선순위

어깨 폭이 큰 두 명을 고정하는 규칙을 대체할 **접촉 관계 기반 선수 pair 선택과 잘못된 ID에서의 재획득**을 우선 대조한다. 모든 후보의 상체-몸통-다리 연결 및 두 사람의 상호작용을 보고, 심판 제외만으로 두 선수가 복구되는지도 따로 검증한다. 한 선수만 검출된 상황에서 두 명을 지어내지 않는다.

그 다음 검증된 pair 조건에서 하체 소유권 학습/가림 복구를 비교한다. 역할 proxy를 자동 GT로 승격하지 않고 최소한의 독립 소유권·가시성 확인은 필요하다. 동영상·선수·출처 그룹을 나눈 평가와 권한 확인 후 새 자료 확장이 필요하다. 실제 인대 부하/회전성 손상 위험을 단일 RGB 관절 표시만으로 확정하거나 부상을 유도하는 검증은 하지 않는다. 논문/PPT 작성과 운영 승격은 아직 보류한다.
