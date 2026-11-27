"""Post-hoc failure diagnosis only; no setting updates or new model calls."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_event_body_report_v8 import overlay
from heel_event_rotation_infer_v10 import OLD


def audit(phase):
    plan = read(phase/'inference/plan.json')
    cases = []
    for case in sorted({e['task']['case'] for e in plan['tasks']}):
        entries = [e for e in plan['tasks'] if e['task']['case']==case]
        diagnostics = []
        for k in (0, 1, 2, 3):
            people_counts = []
            statuses = []
            for e in entries:
                key = e['task']['key']
                record = read(phase/'inference/cache'/(key+'.json'))
                people_counts.append(len(read(OLD/'inference/cache'/(key+'.json'))['retained_people']) if k==0
                                     else len(read(phase/'inference/views'/(key+f'_r{k}.json'))['people']))
                statuses.append(record['selection']['per_view_selection'][str(k)]['status'])
            diagnostics.append(dict(rotation_k=k, candidate_count_histogram=dict(Counter(map(str, people_counts))),
                                    pair_selection_statuses=dict(Counter(statuses)),
                                    selected_pairs=sum(s=='provisional_interaction_pair' for s in statuses)))
        cases.append(dict(case=case, views=diagnostics))
    result = dict(cases=cases, diagnosis_after_results=True, threshold_tuning=False,
                  independent_test=False, no_extra_model_calls=True,
                  inference_receipt_sha256=sha(phase/'inference/receipt.json'), code_sha256=sha(Path(__file__)))
    write(phase/'analysis/orientation_diagnosis.json', result)
    # Display every orientation for the same pre-existing fixed middle failure.
    tasks = [e['task'] for e in plan['tasks'] if e['task']['case']=='case02']
    task = tasks[len(tasks)//2]
    with Image.open(task['image']) as source:
        rgb = np.asarray(source.convert('RGB')).copy()
    sheet = Image.new('RGB', (1280, 834), 'white')
    draw = ImageDraw.Draw(sheet)
    for k in (0, 1, 2, 3):
        people = read(OLD/'inference/cache'/(task['key']+'.json'))['retained_people'] if k==0 else read(
            phase/'inference/views'/(task['key']+f'_r{k}.json'))['people']
        x, y = (k%2)*640, (k//2)*408
        draw.text((x+8, y+6), f'RTMO {k*90} deg restored | {len(people)} candidates | UNVERIFIED', fill='black')
        draw.text((x+8, y+23), 'Same frozen middle source frame; no manual boxes or coordinate fusion', fill='black')
        sheet.paste(Image.fromarray(overlay(rgb, people)), (x, y+48))
    draw.text((8, 821), f"{task['key']}: all rotations shown; developer diagnosis, NOT ground truth", fill='black')
    from io import BytesIO
    buffer = BytesIO()
    sheet.save(buffer, format='PNG')
    path = phase/'report/case02_all_rotations.png'
    if path.exists() and path.read_bytes()!=buffer.getvalue():
        raise ValueError('Failure illustration changed')
    if not path.exists():
        path.write_bytes(buffer.getvalue())
    lines = ['# 회전별 실패 진단', '', '결과 이후의 개발 진단이다. 선택 설정·기준을 바꾸거나 추가 추론하지 않았다.', '',
             '| 사례 | 원본 선택 | 90도 선택 | 180도 선택 | 270도 선택 |', '|---|---:|---:|---:|---:|']
    for row in cases:
        lines.append('| '+row['case']+' | '+' | '.join(str(v['selected_pairs']) for v in row['views'])+' |')
    lines.extend(['', '단일 회전에서 쌍이 선택돼도 상체 쌍이 다른 회전과 구별되게 일치하지 않으면 추가 후보로 채택하지 않았다. 한 회전의 선택 수는 두 선수 인식 정확도가 아니다.', '',
                  'case02 중앙 프레임에서 원본을 포함한 네 방향의 전체 검출을 동시에 보관했다. 복구 성공 그림을 대신 고르지 않았으며, 사람 수·관절 연결을 개발자가 비교할 수 있다. 완전 가림, 관절 소유권, 보이는 조각을 서로 다른 사람으로 연결하는 문제는 회전만으로 해결됐다고 볼 수 없다.', '',
                  '결론: 이번112프레임에서 추가 계산량 대비 하체·사건 연결 이득이 없었다. 기본 모델로 승격하지 않는다. 다음은 시간적으로 앞서 관측된 사람별 상체와 현재 영상의 신체 조각 대응을 개선하는 별도 비교가 우선이며, 좌표를 무조건 보간해 관측값으로 만드는 방식은 제외한다.'])
    text = '\n'.join(lines)+'\n'
    addendum = phase/'report/diagnostic_addendum.md'
    if addendum.exists() and addendum.read_text(encoding='utf-8') != text:
        raise ValueError('Diagnosis report changed')
    if not addendum.exists():
        addendum.write_text(text, encoding='utf-8')
    write(phase/'analysis/orientation_diagnosis_receipt.json', dict(
          files={str(p.relative_to(phase)):sha(p) for p in (phase/'analysis/orientation_diagnosis.json', path, addendum)},
          promoted_to_default=False, independent_accuracy=None))
    print([(r['case'], [v['selected_pairs'] for v in r['views']]) for r in cases])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    audit(parser.parse_args().phase)
