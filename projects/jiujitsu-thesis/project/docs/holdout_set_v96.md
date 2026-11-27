# v96 독립 시험 세트 (새 그룹 10개, 시험 50장) — 준비 완료, 정답 표시 대기 (2026-10-11)

목적: v93–v95의 영상 경고·결합 규칙을, 방법을 정할 때 쓰지 않은 **완전히 새 그룹**으로 확인한다.
시험 규칙은 정답 표시 전에 `docs/holdout_protocol_v96.md`에 고정했다.

## 구성
- **10그룹 × (선수 지정 1장 + 시험 5장) = 60장**이고, 이 중 시험 키프레임이 **50장**이다. 그룹 번호는 기존과 겹치지 않게 G71–G80을 썼다.
- 10그룹 모두 **실전**(대회 경기 7, 체육관 스파링 3)이다. 복장은 도복 5, 노기 4, 혼합 1이다.
- 독립 단위는 채널이다. 주 평가 28그룹·2차 검토·Harmony4D·ViCoS와 같은 영상·채널·경기는 없다.

| 그룹 | 영상 | 채널 | 종류 | 복장 | 선수 지정(초) | 시험 구간(초) | 메모 |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| G71 | CaGuEzhiauc | Jordan Laster | 대회(ADCC Open) | 노기 | 152 | 156–168 | 앉은 가드 공방 |
| G72 | HLSa9ggMD-8 | shrymc | 대회(서브미션 그래플링) | 혼합 | 26 | 40–96 | 바닥 스크램블, 손 카메라 |
| G73 | 2T5l9p_zysU | triuneBJJ | 대회(2012 Gracie Worlds) | 도복 | 28 | 40–96 | 먼 카메라, 주변 다른 경기 |
| G74 | kkDkVjgCSQA | Everyday 24 Seven | 대회(Sub-only) | 노기 | 14 | 22–58 | 가드·다리 얽힘 |
| G75 | I1O5dSosQYk | Dmitrii Vostrikov | 대회(노기 결승) | 노기 | 284 | 296–336 | 오픈 가드, 먼 카메라 |
| G76 | ULW-nHoXLos | François Ouellet | 스파링 | 노기 | 21 | 26–55 | 근접 손 카메라 |
| G77 | Bp5mNn6h4UA | Atlantic Jiu Jitsu | 대회(유럽선수권 결승) | 도복 | 64 | 72–100 | 먼 카메라, 앞에 스태프 |
| G78 | 9wNxaNkR4Uw | Goose | 스파링(Pan Am 현장) | 도복 | 60 | 64–79 | 손 카메라 |
| G79 | Y3yYqpo2gyE | BJJ TV | 대회(블루벨트) | 도복 | 130 | 146–178 | 바닥 다리 얽힘 |
| G80 | RLHIqUsAMVc | Fabian Jiu Jitsu | 스파링 | 도복 | 14 | 20–48 | 배경에 다른 짝 다수 |

- 선수 지정 프레임은 구간 시작(가능하면 얽힘 전)이다. 시험 키프레임 5장은 구간 안에서 균등 간격이다.
- 구간은 2초 간격 축소 이미지 시트(장면 전환 자동 표시: 색 히스토그램)만 보고 골랐다. **포즈·검출 모델 출력은 쓰지 않았다.**
- 60장을 한 장 모음(`holdout_v96/montage.jpg`)으로 확인했고, 모두 두 선수가 보였다. 고른 뒤 바꾼 장면은 없다.

## 뺀 영상과 이유
- **다운로드 403 거부**(우회하지 않음): -izpuE8xgpA, leZpIoR3oXw, Gs0saG9tiP0, HKLQEmyyWDQ, QVzqJVcV3Dg.
- **ZpRd5FXCyaI**(노기 인터클럽): 관중석에 미성년자로 보이는 아이들이 있어 제외했다.
- **OW58h82vbKM, yj9WsOD7pWk**: 손 카메라 흔들림·편집으로 장면 전환 표시가 잦아(31·17회) 연속 구간이 짧아 제외했다.
- **기존 미사용 영상 중 시연 영상**(G40·G42·G22·G16 등): 실전 우선 원칙과 10그룹 충족으로 쓰지 않았다(예비).
- G06·G53은 v76 때 예비(reserve)로만 분류되고 정답 표시·평가에 쓰인 적이 없어 G72·G73으로 넣었다.

## 한계(미리 밝힘)
- 실전 영상이라 **전형적인 다리 얽힘(애시 가라미·새들·50/50)은 적고**, 가드·하프가드·스크램블이 많다. 상대 가림은 많지만 "다리 얽힘 시험"이라기보다 "실전 바닥 그래플링 시험"에 가깝다.
- 먼 카메라(G73·G75·G77·G80)와 손 카메라(G72·G76·G78)가 섞여 있어 개발 자료보다 어렵다. 개발 자료와 차이가 나면 장면 난이도 차이도 원인일 수 있다.
- 10그룹이라 그룹 bootstrap 구간이 넓다.

## 정답 표시 방법
- 실행: **`홀드아웃_정답표시_시작_v96.bat`** 더블클릭 → 브라우저에서 **http://127.0.0.1:8805** 가 열린다. 기존 정답표시 도구와 같은 화면이다.
- 저장: `data/annotations/holdout_v96`. 기존 정답(`eval_v79`)과 분리되어 있다.
- 미리 채워지는 것은 장면 전환 "없음"뿐이다. **자세와 관절은 비어 있고, AI 예측 점은 보이지도 채워지지도 않는다.** 화면 아래 안내문의 "자세 기본값"은 이 세트에는 적용되지 않는다.
- 규칙은 기존과 같다(`docs/annotation_howto_v81.md`): 선수 A = 그룹 첫 프레임(선수 지정 프레임)에서 화면 위쪽 선수, 몸 박스 = 머리부터 발끝까지 보이는 몸 전체, 관절 6개 × 가림 L0–L3.
- 분량: 60장. 이전 속도(장당 중앙값 21초, 평균 42초)로 약 40분–1시간이다.

## 미리 해 둔 모델 실행 (채점은 정답 표시 후)
- `tools/two_athlete/holdout_infer_v96.py`(.venv-topdown)로 키프레임 RTMO→RTMW, 선수 지정 프레임부터 마지막 키프레임까지 약 10fps의 RTMO 검출과 RTMW 다리를 돌렸다.
- 출력: `data/derived/two_athlete/holdout_v96/{inference/rtmo_rtmw, dense, dense_rtmw}/`.
- 정답 표시가 끝나면 `holdout_protocol_v96.md`대로 채점 스크립트 하나만 실행한다(개발 자료로 학습한 경고 모델·문턱을 그대로 적용).

## 파일
- 영상 받기: `tools/two_athlete/holdout_fetch_v96.py` (v75 다운로더, CC 재확인, 쿠키·우회 없음) → `holdout_v96/sources/`
- 시트: `tools/two_athlete/holdout_sheets_v96.py` → `holdout_v96/sheets/`
- 패킷: `tools/two_athlete/holdout_packets_v96.py` → `holdout_v96/packets/G71–G80`
- 표시 도구: `tools/two_athlete/launch_holdout_v96.py`, `홀드아웃_정답표시_시작_v96.bat`

## 고정 기록 (정답 표시 전, 2026-10-11)
- 채점 스크립트 `tools/two_athlete/eval_holdout_v96.py` SHA-256 `795596c13a89c9c9462ebd94a6dde1596b24199d78be3d770fc336b8cb5b9ef7`
  (정답이 없으면 "nothing scored"로 멈추는 것을 확인했다. 작성 직후 결합 규칙 문턱의 개발 자료 짝짓기 오류 1건을 고친 뒤 고정했다.)
- 시험 규약 `docs/holdout_protocol_v96.md` SHA-256 `bc161518102dcbdc6995fef3bfd44f160ac0b917308fb8400732b77a039cd084`
