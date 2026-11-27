"""Native/rotation visual comparisons, including fixed middle frames and failures."""
import argparse
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_event_body_report_v8 import overlay
from heel_event_rotation_infer_v10 import OLD, PAIR


def report(phase):
    comparison = read(phase/'analysis/rotation_comparison.json')
    samples = read(phase/'analysis/samples.json')
    folder = phase/'report'
    folder.mkdir(exist_ok=True)
    selected = []
    for case in sorted({r['task']['case'] for r in samples}):
        rows = sorted((r for r in samples if r['task']['case']==case), key=lambda r:r['task']['available_s'])
        selected.append((rows[len(rows)//2], 'fixed_middle'))
        recovered = [r for r in rows if r['selection']['status']=='cross_view_pair_candidate']
        if recovered:
            selected.append((recovered[0], 'first_recovered'))
    illustrations = []
    for row, rule in selected:
        task = row['task']
        if sha(Path(task['image'])) != task['image_sha256']:
            raise ValueError('Illustration source changed')
        with Image.open(task['image']) as source:
            rgb = np.asarray(source.convert('RGB')).copy()
        native = read(OLD/'inference/cache'/(task['key']+'.json'))
        prior = read(PAIR/'inference/cache'/(task['key']+'.json'))
        current = read(phase/'inference/cache'/(task['key']+'.json'))
        k = current['selection']['chosen_rotation_k']
        view_people = native['retained_people'] if k in (0, None) else read(
            phase/'inference/views'/(task['key']+f'_r{k}.json'))['people']
        panels = [rgb, overlay(rgb, native['retained_people']), overlay(rgb, view_people),
                  overlay(rgb, current['wholebody'] or [], True)]
        titles = ['Source RGB', f"Native RTMO: {len(native['retained_people'])} candidates",
                  f"Restored RTMO view: {None if k is None else k*90} deg",
                  f"RTMW pair: {current['selection']['status']}"]
        sheet = Image.new('RGB', (1280, 850), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x, y = (i%2)*640, (i//2)*418
            draw.text((x+8, y+7), title, fill='black')
            draw.text((x+8, y+24), 'Local M indices; anatomy, physical identity and contact UNVERIFIED', fill='black')
            sheet.paste(Image.fromarray(panel), (x, y+48))
        draw.text((8, 836), f"{task['key']} | source {task['source_time_s']:.3f}s | {rule}; illustration NOT ground truth", fill='black')
        path = folder/(task['case']+'_'+rule+'.png')
        encoded = BytesIO()
        sheet.save(encoded, format='PNG')
        if path.exists() and path.read_bytes() != encoded.getvalue():
            raise ValueError('Re-render differs from frozen illustration')
        if not path.exists():
            path.write_bytes(encoded.getvalue())
        illustrations.append(dict(key=task['key'], rule=rule, file=path.name, sha256=sha(path),
                                  baseline_selected=prior['selection']['selected_indices'], chosen_rotation_k=k,
                                  not_ground_truth=True))
    c = comparison
    lines = ['# 회전 입력의 상체 쌍 일치 기반 후보 복구 v10', '', '## 목적과 방법', '',
        '단일 카메라 기존 6클립·5출처의 고정112프레임 전체에 같은 RTMO 모델을 90/180/270도 회전 입력으로 추가 적용했다. 카메라를 늘린 것이 아니다. 원래 좌표로 복원한 어깨·골반 쌍이 서로 다른 회전에서 구별되게 일치하는 경우에만 복구 후보로 선택한다. 기존 v9에서 선택된 쌍은 포즈까지 그대로 재사용한다.', '',
        '쌍 선택은 v9 규칙을 유지했다. 회전 간 대응은 각 사람에 대해 공통 어깨·골반이 있고 평균 이름별 거리 <=0.20 몸통, 최대 <=0.35 몸통, 자기 대비 상대 거리 여유 >=0.15 몸통을 요구한다. 지지하는 회전 쌍끼리 상충하면 보류한다. 지지 회전 수 우선, 평균 상체 거리 다음, 회전 번호 마지막으로 단일 입력을 고르며 관절 좌표를 평균하거나 다른 사람에게 재배정하지 않는다.', '',
        '선택 회전에서 RTMW133도 추론한 뒤 좌표를 복원한다. 이전 상체 임시 추적·RTMO/RTMW 대응·하체 소유권 보류·시간 연결 조건은 변경하지 않는다. 하체 관측 기준을 느슨하게 해서 후보 수만 늘리지 않는다.', '',
        '설정은 새 추론 전에 로컬 계획·코드 SHA로 고정했지만, 이미 반복 개발에 사용한 자료이고 독립 시험·공개 사전등록이 아니다. 이전 수동 박스 RTMW 회전 진단과 달리 이번에는 모든112프레임 자동 검출/상체 쌍 일치/후속 추적을 비교했다. 회전 기법 자체를 새로운 연구 기여로 주장하지 않는다.', '',
        '## 결과', '', '| 개발 지표 | v9 | v10 |', '|---|---:|---:|',
        f"| 전신 입력 쌍 후보 프레임 | {c['baseline_selected']} | {c['selected']} |",
        f"| 상체 임시 ID 연속 프레임 | {c['upper_continued_before']} | {c['upper_continued_after']} |",
        f"| 소유권 검사 후 투영 체인 표본 | {c['guarded_chain_before']} | {c['guarded_chain_after']} |", '',
        f"추가 쌍 후보 {c['recovered']}개 중 원래 검출1명 프레임은 {c['recovered_native_single_person']}개다. 기존 쌍 {c['native_pose_exact_checks']}개는 RTMO와 RTMW 관절 배열까지 완전히 동일하게 유지했다. 후보 가용성과 임시 ID 연속성은 실제 인식 정확도가 아니다.", '',
        '| 사례 | 기존 쌍 | 새 쌍 | 추가 | 원래1명에서 추가 | 연속 전/후 | 체인 전/후 |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in c['cases']:
        lines.append(f"| {r['case']} | {r['baseline_selected']} | {r['selected']} | {r['recovered']} | {r['recovered_native_single_person']} | {r['upper_continued_before']}/{r['upper_continued_after']} | {r['guarded_chain_before']}/{r['guarded_chain_after']} |")
    lines.extend(['', f"지속 사건 점수와 손-뒤꿈치 관계 연결 후보: {c['scene_linked_frames']}. 이는 확정 힐 그립·탭이 아니다. 운영 경고0, 정확도와 물리 ID/관절 소유권 정답은 null이다.", '',
        '## 실제 계산과 실패 기록', '',
        f"평가용 추가 RTMO {c['evaluated_new_rtmo_calls']}회, RTMW 사람 crop {c['evaluated_new_rtmw_crops']}개. 저장 후 JSON 회전 키 자료형 검사에서 초기1프레임이 중단됐다. 초기 실패 RTMO {c['failed_preflight_rtmo_calls']}회/crop {c['failed_preflight_rtmw_crops']}개를 별도로 보존·제외했으며 총 실제 RTMO {c['actual_total_rtmo_calls']}회다. 추가 학습0, 수동 박스0, 새 영상0이다.", '',
        f"평가용 회전 검출 CPU 구간 합 {c['additional_rotation_detector_cpu_elapsed_s']:.3f}초. 모델 로딩·전체 앱·영상 디코딩을 포함한 스트림 FPS나 경고 지연이 아니다. 3회 추가 검출과 조건부 RTMW 비용 때문에 실시간 적합성은 별도 측정이 필요하다.", '',
        '## 그림과 한계', '',
        '각 사례 중앙 고정 프레임과 추가 후보가 있다면 시간상 첫 추가 프레임을 원본/원래RTMO/복원된회전RTMO/선택RTMW로 저장했다. 좋은 결과를 골라 정량 지표로 쓰지 않았다. 개발자 비맹검 그림이며 독립 관절 정답이나 전문가 답안이 아니다. 기존 맹검 검토 화면을 바꾸지 않는다.', '',
        '같은 모델이 같은 사람의 몸을 다른 방향에서도 잘못 나눌 수 있다. 회전 간 일치와 높은 신뢰도가 관절 가시성·사람 수·정답을 보장하지 않는다. 같은 입력 프레임의 상관된 예측이지 독립 모델의 투표나 다중 카메라 복원이 아니다. 완전히 숨겨진 하체 복구를 입증하지 못했다.', '',
        '기존 쌍을 보존해도 이전에 끊겼던 프레임이 삽입되면 임시 ID 상태의 전후 연결 결과는 달라질 수 있다. 연속 프레임 증가만으로 ID switch 감소를 주장하지 않는다. 투영각·속도는 실제3D관절각·과신전·인대 부하·부상 예측이 아니다.', '',
        '## 논문 연결', '',
        '[RTMO, Lu 등, CVPR2024](https://arxiv.org/abs/2312.07526)의 공개 다인 포즈 모델을 후보 생성기로 사용한다. [RTMW, Jiang 등, 2024](https://arxiv.org/abs/2407.08634)의 공개 전신 모델로 손·발 관절을 얻는다. 이 자료에 대한 원 논문의 성능을 적용하거나 논문이 주짓수 회전 복구 효과를 입증했다고 해석하지 않는다.', '',
        '[PoseTrack, Iqbal 등, CVPR2017](https://arxiv.org/abs/1611.07727)의 사람별 관절·시간 대응 문제의식을 이어간다. 이번 기여 후보는 상관된 회전 예측의 보류 가능한 자동 쌍 선택과 전후 비교이며, 독립 ID/관절 정답에 대한 성능 검증 전에는 기존 모델보다 정확하다고 결론 내리지 않는다.', '',
        '다음 판단은 추가 후보의 상체가 실제 두 선수인지와 하체가 올바른 몸통에 붙는지 분리하는 것이다. 추가 상체 후보만 늘고 하체 측정이나 사건 연결이 개선되지 않으면, 회전만으로 핵심 병목을 해결했다고 볼 수 없다.'])
    text = '\n'.join(lines)+'\n'
    path = folder/'report.md'
    if path.exists() and path.read_text(encoding='utf-8') != text:
        raise ValueError('Report changed')
    if not path.exists():
        path.write_text(text, encoding='utf-8')
    write(folder/'receipt.json', dict(illustrations=illustrations, report_sha256=sha(path),
          code_sha256=sha(Path(__file__)), independent_accuracy=None, production_alerts=0))
    print(f"Rotation report: {len(illustrations)} fixed-rule illustrations; accuracy unverified")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    report(parser.parse_args().phase)
