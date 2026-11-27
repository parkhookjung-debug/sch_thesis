"""Report controlled temporal-query arms and fixed-rule visual comparisons without GT claims."""
import argparse
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_flow_v11 import ARMS,UPPER
from heel_event_body_v8 import points
from heel_event_body_report_v8 import overlay
from heel_event_rotation_infer_v10 import OLD


def report(phase):
    summary = read(phase/'analysis/summary.json')
    samples = read(phase/'analysis/samples.json')
    folder = phase/'report'
    folder.mkdir(exist_ok=True)
    selected = []
    for case in sorted({r['task']['case'] for r in samples}):
        rows = sorted((r for r in samples if r['arm']=='flow_roi' and r['task']['case']==case),key=lambda r:r['task']['available_s'])
        selected.append((rows[len(rows)//2],'fixed_middle'))
        extra = [r for r in rows if r['tracking']['complete_pair'] and any(
            o is not None and o['scope']=='roi' for o in r['tracking']['origins'])]
        if extra:
            selected.append((extra[0],'first_roi_pair'))
    illustrations = []
    for row,rule in selected:
        task = row['task']
        if sha(Path(task['image']))!=task['image_sha256']:
            raise ValueError('Original illustration changed')
        with Image.open(task['image']) as source:
            rgb = np.asarray(source.convert('RGB')).copy()
        native = read(OLD/'inference/cache'/(task['key']+'.json'))
        current = read(phase/'inference/streams/flow_roi'/(task['key']+'.json'))
        prediction = current['query_prediction']['queries'] or []
        current_panel = overlay(rgb,current['tracking']['observed_people'])
        for q in prediction:
            xy,valid = points(q,17)
            for j in UPPER:
                if valid[j]:
                    x,y = np.rint(xy[j]).astype(int)
                    cv2.rectangle(current_panel,(x-4,y-4),(x+4,y+4),(245,200,20),1)
        for reference in current['roi_refs']:
            x1,y1,x2,y2 = reference['box']
            cv2.rectangle(current_panel,(x1,y1),(x2,y2),(160,160,160),1)
        panels = [rgb,overlay(rgb,native['retained_people']),current_panel,
                  overlay(rgb,current['wholebody'] or [],True)]
        titles = ['Source RGB',f"Native RTMO: {len(native['retained_people'])} candidates",
                  f"Current observed poses: {len(current['tracking']['observed_people'])}; pair={current['tracking']['complete_pair']}",
                  'Current RTMW crop predictions (not transported joints)']
        sheet = Image.new('RGB',(1280,850),'white')
        draw = ImageDraw.Draw(sheet)
        for i,(image,title) in enumerate(zip(panels,titles)):
            x,y = (i%2)*640,(i//2)*418
            draw.text((x+8,y+7),title,fill='black')
            text = 'Yellow squares=search only; gray box=search ROI; colors=current model poses' if i==2 else 'Local M indices; physical identity, anatomy and contact UNVERIFIED'
            draw.text((x+8,y+24),text,fill='black')
            sheet.paste(Image.fromarray(image),(x,y+48))
        draw.text((8,836),f"{task['key']} | source {task['source_time_s']:.3f}s | {rule}, nonblind illustration NOT ground truth",fill='black')
        path = folder/(task['case']+'_'+rule+'.png')
        buffer = BytesIO()
        sheet.save(buffer,format='PNG')
        if path.exists() and path.read_bytes()!=buffer.getvalue():
            raise ValueError('Frozen comparison rendering differs')
        if not path.exists():
            path.write_bytes(buffer.getvalue())
        illustrations.append(dict(key=task['key'],rule=rule,file=path.name,sha256=sha(path),
                                  native_count=len(native['retained_people']),complete_pair=current['tracking']['complete_pair'],
                                  physical_identity_verified=False,not_ground_truth=True))
    arms = {r['arm']:r for r in summary['arms']}
    baseline = summary['baseline_v9']
    receipt = read(phase/'inference/receipt.json')
    detector_seconds = sum(read(phase/'inference/roi_cache'/n)['elapsed_s'] for n in receipt['roi_cache'])
    crop_seconds = sum(read(phase/'inference/crop_cache'/n)['elapsed_s'] for n in receipt['crop_cache'])
    lines = ['# 시간 상체 검색과 현재 영상 재검출 대조 v11','', '## 핵심 결론','',
        '**현재 이미지 재검출로 원래 한 후보였던2프레임에서 추가 쌍 후보를 얻었지만, 전체 추적·하체 측정 가용성은 기존v9보다 낮았다. 기본 방식을 교체하지 않는다.** 선수별 하체 소유권·힐 그립 인식 정확도를 개선했다고 결론 내리지 않는다.', '',
        '## 구현과 고정 비교','',
        '단일 카메라 기존6클립/5출처/112관측프레임에서 같은 RTMO·RTMW와 하체 검사 조건을 유지했다. 새 영상·수동 박스·전문가 답안·학습 업데이트는0이다. 미래 프레임은 사용하지 않는다.', '',
        '1. memory_native: 이전 실제 상체 어깨·골반 위치를 임시 검색 정보로 유지하고 현재 전체 프레임 RTMO 관측만 대응한다.',
        '2. flow_native: 기존 RGB 프레임 사이의 OpenCV pyramidal Lucas-Kanade 움직임으로 상체 검색 좌표를 갱신한다. 현재 전체 프레임 RTMO 관측만 출력한다.',
        '3. flow_roi: 같은 움직임 대응에서 현재 관측을 찾지 못한 슬롯 주변의 현재 RGB 영역을 RTMO로 다시 검출한다. 대응 근거가 있는 현재 포즈만 추가하고 RTMW를 적용한다.', '',
        '검색 좌표와 이전 관절은 각도·접촉 측정에 절대 넣지 않는다. 현재 한 사람만 대응되면 한 관측만 기록하고 쌍·하체 관계 측정은 보류한다. 초기 두 선수 쌍을 한 번도 구별하지 못하면 시간 검색을 시작하지 못한다. case02의 전체 실패가 이 조건에 해당한다.', '',
        '세 신규 조건은 같은 초기 슬롯·유효기간·현재 대응 조건을 공유한다. 초기 슬롯은 v9의 구별 가능한 상호작용 쌍 검출 순서이며, x좌표 좌우순 정렬을 요구하지 않는다. 이 초기화 변경과 짧은 누락 후 유지 자체의 효과는 기존v9 대비 비교에 포함되므로, v9 대비 차이를 광학 흐름만의 효과로 해석하지 않는다. memory와flow, flow와ROI 조건의 직접 차이를 따로 본다.', '',
        '샘플 간격>0.35초면 초기화하고 검색 메모리는 마지막 실제 관측부터0.64초까지만 유지한다. 상체 대응은 공통 어깨+골반, 평균40px 이하, 자기-상대와 차선 후보 여유12px를 요구한다. ROI는 이전 관측 박스를 유효 상체 움직임의 중앙값으로 옮긴 뒤15% 확장하고 현재 프레임 경계로 제한한다. 영상 흐름 좌표는 실제 해부학 관절 관측이나 신원 정답이 아니다.', '',
        'LK는21px윈도/3단계 피라미드/30회 반복/.01epsilon/minEigen1e-4다. 정방향-역방향 오차1.5px, 패치 오차20, 경계·유효 상태를 검사한다. 중간 입력 간격>0.15초 또는 움직임 추적 실패시 해당 검색점은 버린다. 하체 후보 생성과 소유권 검사는 v8/v9 그대로다. 검색 실패를 정답 음성으로 만들지 않는다.', '',
        '조건·코드·원본 SHA는 새 추론 전에 로컬 계획에 고정했다. 이미 반복 개발한 영상이므로 독립 시험·공개 사전등록이 아니다. 보고서 그림은 사전 정의한 중앙 프레임과 추가ROI쌍이 있을 때 시간상 첫 프레임이다.', '',
        '## 관측 결과','', '| 개발 지표 | 기존v9 | 메모리 | 영상 움직임 | 움직임+ROI |', '|---|---:|---:|---:|---:|',
        f"| 쌍 후보 프레임 | {baseline['selected_pair_frames']} | {arms['memory_native']['pair_frames']} | {arms['flow_native']['pair_frames']} | {arms['flow_roi']['pair_frames']} |",
        f"| 임시 상체 연결 프레임 | {baseline['upper_continued_frames']} | {arms['memory_native']['continued_frames']} | {arms['flow_native']['continued_frames']} | {arms['flow_roi']['continued_frames']} |",
        f"| 하체 소유권 검사 후 표본 | {baseline['guarded_chain_samples']} | {arms['memory_native']['guarded_chains']} | {arms['flow_native']['guarded_chains']} | {arms['flow_roi']['guarded_chains']} |",
        f"| 원래1후보에서 쌍 후보 생성 | 0 | {arms['memory_native']['single_native_recovery_frames']} | {arms['flow_native']['single_native_recovery_frames']} | {arms['flow_roi']['single_native_recovery_frames']} |", '',
        'ROI는 움직임만 사용하는 조건 대비 쌍41→44, 임시 연결23→26으로 증가시켰지만 하체 검사 통과는12→12다. 기존v9의58/33/17이나 메모리의49/33/16보다 전체 가용성이 낮다. 이 수치는 정답·인식률·ID switch나 false-positive 지표가 아니다.', '',
        '| 사례 | 메모리 쌍/연결/체인 | 움직임 쌍/연결/체인 | ROI 쌍/연결/체인 |', '|---|---:|---:|---:|']
    for case in sorted({r['case'] for r in summary['cases']}):
        rows = [next(r for r in summary['cases'] if r['case']==case and r['arm']==arm) for arm in ARMS]
        lines.append('| '+case+' | '+' | '.join(f"{r['pair_frames']}/{r['continued_frames']}/{r['guarded_chains']}" for r in rows)+' |')
    lines.extend(['',
        'ROI 관측을 포함한 쌍은 case03_w_0017(원래1후보), case04_w_0007(원래3후보), case05_w_0011(원래1후보)이다. 이는 이전 영상의 좌표를 새 관측으로 복사한 것이 아니라 현재 이미지에 대한 추가 모델 결과다. 두 선수와 하체가 실제 올바르게 구별됐는지는 미검증이다.', '',
        f"지속 사건 점수와 손-뒤꿈치 연결은 세 조건 모두 {arms['flow_roi']['scene_linked_frames']}다. 확정 Heel Hook·탭·부상 예방·과신전 경고 성과는 없다. 실제 관절/ID/그립 정확도null, 운영 알림0이다.", '',
        '## 실제 계산·검증','',
        f"신규 RTMO ROI {summary['original_new_rtmo_roi_calls']}회, RTMW 사람crop {summary['original_new_rtmw_person_crops']}개, LK방향호출 {summary['original_lk_calls']}회다. LK정방향/역방향을 각각1회로 센다. 원래 전체프레임RTMO112결과를 공유했고, 같은 현재RTMW crop은 조건 간 재사용했다. 세 조건336관측행은112원본프레임의 반복이지336독립자료가 아니다.", '',
        f"ROI 검출 처리구간 CPU합 {detector_seconds:.3f}초, 신규RTMW 처리구간합 {crop_seconds:.3f}초. 전체 흐름·로드·앱 처리시간을 합친 스트림FPS가 아니며 실시간 적합성은 미검증이다.", '',
        f"현재 관측 증거배열 exact검사 {summary['observed_pose_evidence_checks']}개(native {summary['native_pose_evidence_checks']}/ROI {summary['roi_pose_evidence_checks']}), 인접prefix 상태검사 {summary['causal_prefix_state_checks']}개, 미래 프레임 금지 흐름step검사 {summary['no_future_flow_step_checks']}개. transported measurements0. 이 검사는 관절 정확도나 해부학 소유권 검사가 아니다.", '',
        '단위 검증은 좌표기억과 관측의 분리, 한 사람시 쌍 미출력, 두 후보의 중복/모호 대응 보류, 누락 후 접촉 연속성 금지, 만료/새세대, JSON상태재개, 미래시간/영상간격을 다룬다. 초기 무작위 잡음 이동fixture에서는4검색점 중2개만 유지돼 전부추적 기대가 실패했다. 설정은 그대로 두고 알려진 코너 표식의 이동·무텍스처·간격실패로 라이브러리 QA를 검증했다. 절차적 영상은BJJ 정답이 아니다.', '',
        '## 한계와 후속 판단','',
        '광학 흐름은 피부/옷의 작은 영상 패치 움직임이지 관절의 의미나 선수 소유권이 아니다. 겹치거나 색이 비슷하면 다른 사람의 패치를 따라갈 수 있고, 역방향 일치도 이를 보장하지 않는다. 강한 필터는 검색점을 잃어 기존 방식보다 연결을 줄일 수 있다. 이번 결과에서 움직임 조건이 메모리보다 불리한 것은 이 설정의 실효성을 제한한다.', '',
        '가림된 사람의 초기 쌍 없이 탐색을 시작하지 못하고, 초기 자동 쌍이 틀리면 시간 조건도 틀릴 수 있다. 현재 모델이 높은 confidence로 잘못 나눈 몸을 ROI가 반복 강화할 수 있다. 투영각·속도는 실제3D 굴곡·과신전·인대부하가 아니며, 이 데이터로 부상 예측 성능을 주장하지 않는다.', '',
        '**기본 모델 승격하지 않는다.** 다음 우선은 시간 검색을 전면 적용하는 것이 아니라, 현재 상체가 확실한 구간의 정보만 선택적으로 활용할 수 있는지와 현재 하체 관측의 신체 소유권 근거를 분리 평가하는 것이다. 현재 실패 구간에 맞춰 거리/신뢰도 기준을 완화하거나 AI후보를 독립 정답으로 바꾸지 않는다.', '',
        '## 논문 연결','',
        '[Xiu 등, Pose Flow: Efficient Online Pose Tracking, BMVC2018](https://arxiv.org/abs/1802.00977)은 프레임 간 관절 대응·연결과 중복 흐름을 다룬다. 시간 대응 문제의식을 참고했지만 PF-Builder/PF-NMS 전체를 재현하거나 원 논문의MOTA·FPS를 우리 결과에 적용하지 않는다.', '',
        '[OpenCV 공식 Optical Flow 문서](https://docs.opencv.org/4.13.0/d4/dee/tutorial_optical_flow.html)의 pyramidal Lucas-Kanade 구현을 실제 영상 점 검색에 사용했다. 점유효 상태·정방향/역방향·패치오차 검사는 개발용 추가 조건이며, 이 라이브러리가BJJ가림 복구를 보장하는 것은 아니다.', '',
        '[Zhou 등, Rethinking Pose Estimation in Crowds, ICCV2023](https://arxiv.org/abs/2306.07879)의 detector정보 병목과 신체 부위 소유권 모호 문제는 원래 연구 목적과 연결된다. 이전 프로젝트는 공개BUCTD모델을 별도로 실험했지만, 이번은 그신경망의 시간학습/주의모듈을 추가한 실험이 아니라 현재 영상의 조건부 검색·검출 비교다.'])
    text = '\n'.join(lines)+'\n'
    path = folder/'report.md'
    if path.exists() and path.read_text(encoding='utf-8')!=text:
        raise ValueError('Frozen research report differs')
    if not path.exists():
        path.write_text(text,encoding='utf-8')
    write(folder/'receipt.json',dict(illustrations=illustrations,report_sha256=sha(path),
          code_sha256=sha(Path(__file__)),independent_accuracy=None,default_model_promoted=False))
    print(f'Temporal report saved; {len(illustrations)} fixed-rule illustrations; default not promoted')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',type=Path,required=True)
    report(parser.parse_args().phase)
