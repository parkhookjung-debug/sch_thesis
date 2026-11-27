"""Describe provisional pair availability and guard costs; no identity accuracy claims."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_body_report_v8 import overlay
from heel_event_pair_infer_v9 import OLD


def report(phase):
    summary=read(phase/'analysis/summary.json');samples=read(phase/'analysis/samples.json')
    inference=read(phase/'inference/receipt.json');folder=phase/'report';folder.mkdir(exist_ok=True)
    illustrations=[]
    for case in ('case01','case06'):
        rows=sorted((r for r in samples if r['task']['case']==case),key=lambda r:r['task']['available_s'])
        row=rows[len(rows)//2];task=row['task'];source=read(OLD/'inference/cache'/(task['key']+'.json'))
        selected=read(phase/'inference/cache'/(task['key']+'.json'))
        if sha(Path(task['image']))!=task['image_sha256']:raise ValueError('Source illustration changed')
        with Image.open(task['image']) as original:rgb=np.asarray(original.convert('RGB')).copy()
        sheet=Image.new('RGB',(1920,426),'white');draw=ImageDraw.Draw(sheet)
        panels=[rgb,overlay(rgb,source['retained_people']),overlay(rgb,selected['wholebody'] or [],True)]
        for m in row['guarded']['measurements']:
            if m['usable']:
                points=np.rint(m['projected_chain_xy']).astype(int)
                for a,b in zip(points,points[1:]):cv2.line(panels[2],tuple(a),tuple(b),(0,190,80),3)
            elif m['pre_guard_chain_usable'] and m.get('projected_chain_xy'):
                for point in np.rint(m['projected_chain_xy']).astype(int):
                    x,y=point;cv2.line(panels[2],(x-4,y-4),(x+4,y+4),(245,50,50),2);cv2.line(panels[2],(x-4,y+4),(x+4,y-4),(245,50,50),2)
        titles=['Native RGB','All RTMO candidates (including possible background)','Selected pair + RTMW (unverified anatomy/ID)']
        for i,(image,title) in enumerate(zip(panels,titles)):
            draw.text((i*640+8,8),title,fill='black')
            draw.text((i*640+8,27),'Local M indices only. Green chain = guard passed, not verified.',fill='black')
            sheet.paste(Image.fromarray(image),(i*640,48))
        draw.text((8,411),f"{case} | source {task['source_time_s']:.3f}s | selected original indices {row['selection']['selected_indices']} | fixed middle frame, not GT",fill='black')
        path=folder/(case+'_pair_comparison.png')
        if not path.exists():sheet.save(path)
        illustrations.append(dict(case=case,key=task['key'],file=path.name,sha256=sha(path),selection='middle sampled frame, not GT'))
    baseline=summary['baseline_v8'];lines=['# 상호작용 쌍 선택·다리 소유권 보류 비교 v9','',
        '## 구현과 실험 범위','',
        '기존 RTMO 검출112프레임을 재사용했다. 검출 점수 상위2개 또는 가장 큰 박스2개로 고정하지 않고, 이름이 있는 어깨·골반, 몸통 크기, 두 몸통의 구별 가능성, 두 선수 사이 거리, 양방향 손−상대 몸의 근접 정보를 이용해 가능한 쌍을 평가한다. 최선 쌍과 차선 쌍의 비용 차이가 작거나 근거가 부족하면 선택하지 않는다. 이 점수는 학습된 신원 확률이 아닌 개발용 기하 비용이다.',
        '', '관절 후보 소유권은 이전 RTMO↔RTMW 대응 검사에 더해 상대 골반과의 구별 가능성을 요구한다. 같은 hip/knee/ankle 위치가 여러 다리에 중복 사용되면 해당 후보를 모두 보류한다. 손실을 줄이기 위해 다른 선수에게 다리를 재배정하거나 숨겨진 관절을 만들어 넣지 않는다.',
        '', 'v8의 실패와 한 개발 프레임을 확인한 뒤 설계한 로컬 개발 비교이며 독립 시험·공개 사전등록이 아니다. 설정은 v9 결과 전에 고정했다. 같은 선택/포즈 결과에 쌍 선택만 적용한 비교군과 소유권 보류까지 적용한 비교군을 적용해 효과를 분리했다.',
        '', '## 관측 결과','',
        '| 지표 | 기존 v8 | 쌍 선택 v9 | 소유권 검사 추가 |',
        '|---|---:|---:|---:|',
        f"| 전신 모델 입력 쌍 프레임 | 43 | {summary['selected_pair_frames']} | 동일 |",
        f"| 상체 임시 ID 연속 프레임 | {baseline['upper_continued_frames']} | {summary['upper_continued_frames']} | 동일 |",
        f"| 투영 하체 체인 표본 | {baseline['projected_chain_samples']} | {summary['selection_only_chain_samples']} | {summary['guarded_chain_samples']} |",
        '', '검출3명 이상22개 프레임에서 새 쌍 후보를 선택했다. 기존 검출2명43개 중7개는 근거 부족으로 선택하지 않아, 새 쌍 후보는58개다. 후보 수와 ID 연속 수는 실제 선수 인식 정확도가 아니다.',
        '', '| 사례 | 선택 쌍 | 3명 이상에서 선택 | 임시 ID 연속 | 검사 전 체인 | 검사 후 체인 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in summary['cases']:
        lines.append(f"| {r['case']} | {r['selected_pair_frames']} | {r['selected_from_more_than_two']} | {r['upper_continued_frames']} | {r['selection_only_chain_samples']} | {r['guarded_chain_samples']} |")
    lines.extend(['', '기존에 배경 인물 때문에 모두 보류되던 case06은22프레임 중21개에서 쌍 후보,19개에서 임시 ID 연속을 얻었다. case02는 선택 근거가 부족해 모든 프레임이 보류됐다. 한 환경의 연결 가능성 증가가 모든 환경의 개선은 아니다.',
        '', '검사 전22개 체인 중 골반 소유권 모호3개·중복 관절 소유권 충돌2개를 보류해17개가 남았다. 중복 충돌은1프레임에서 나타났다. 보류는 자기일관성 검사이지 실제 오배정5개를 고쳤다는 증거가 아니다. 투영 영상에서 실제 다른 사람의 관절이 겹치는 경우도 있어 유효 후보를 버렸을 수 있다.',
        '', '**두 head 모두 지속 사건 점수와 손−뒤꿈치 관계가 연결된 후보는 여전히0프레임이다.** 힐 그립·정확한 다리 소유권·물리 선수 ID 인식 성공으로 결론 내리지 않는다. scene score가 낮거나 손/발 가림·서로 다른 하체 포즈 추정이 남아 있어 연결이 보류된다.',
        '', '## 그림과 판정','',
        'case01과 case06의 중앙 관측 프레임을 원본/전체 RTMO 후보/선택 쌍+RTMW로 보관했다. 선택한 두 개가 실제 선수인지 개발자가 시각 확인할 수 있는 그림이며, 정답이나 정량 평가가 아니다. M0/M1은 현재 crop 순서다. 초록 선은 검사 조건 통과 후보이고 실제 정확한 다리라고 확정한 선이 아니다. 기존 맹검 전문가 검토 화면에는 그림·점수를 넣지 않았다.',
        '', '## 논문 연결','',
        '[Iqbal·Milan·Gall, PoseTrack, CVPR2017](https://arxiv.org/abs/1611.07727)은 사람별 관절 검출과 시간적 사람 대응을 함께 다루는 문제를 정식화한다. 이번에는 그 문제의식과 기존 프로젝트의 소유권 충돌 보류 원칙을 활용했다. 논문의 ILP·spatio-temporal graph 전체나 정확도 수치를 재현한 것은 아니며, 단순 기하 쌍 선택을 새 학습 모델로 주장하지 않는다.',
        '', '[PoseTrack Benchmark, CVPR2018](https://arxiv.org/abs/1710.10000)의 관절 위치와 추적 평가처럼, 실제 정확도에는 독립 관절·ID 정답이 필요하다. 현재는 후보 가용성과 시간적 자기일관성만 보고한다.',
        '', '## 비용과 재현','',
        f"새 RTMO 추론0회, 기존 전신 crop {inference['reused_prior_wholebody_person_crops']}개 재사용, 추가 선택 쌍 RTMW crop {inference['original_new_wholebody_person_crops']}개 추론. 기존86개 crop는 보존했다. 새 실제 영상·수동 박스·학습 업데이트·자동 전문가 정답 생성0이다. CPU backend/원본·기존 출력·모델 SHA를 보존했다. 실시간 시스템 성능이나 임상 경고 지연을 측정하지 않았다.",
        '', '## 한계와 다음 방향','',
        '기하학적 손 근접은 실제 접촉의 증거가 아니며, 가까이 서 있는 심판·관람자도 경쟁 쌍으로 오선택할 수 있다. 하나의 선수만 검출된 프레임을 두 명으로 복구하지 못한다. RTMO와 RTMW가 같은 잘못된 다리를 추정하면 모델 간 일치 검사도 통과할 수 있다. 가까운 골반·관절을 보류해 실제 가림·접촉에서 측정이 줄어들 수도 있다.',
        '', '투영 각도는 여전히 실제3D 무릎 굴곡·발목 배측굴곡·과신전이 아니다. 그립 정확도·ID switch·관절 정확도·부상 예방·운영 경고는 미검증이며 알림0이다.',
        '', '다음 우선순위는 한 선수만 남는 프레임과 하체가 상대 선수에게 붙는 프레임의 관측 후보 개선이다. 사람 수·연속 수를 늘리는 것을 정답으로 학습하지 않고, 부위 영상·관절 후보의 독립 근거를 보강해야 한다.'])
    text='\n'.join(lines)+'\n';path=folder/'report.md'
    if path.exists() and path.read_text(encoding='utf-8')!=text:raise ValueError('Frozen report changed')
    if not path.exists():path.write_text(text,encoding='utf-8')
    write(folder/'receipt.json',dict(illustrations=illustrations,report_sha256=sha(path),code_sha256=sha(Path(__file__)),
          physical_pair_accuracy=None,limb_ownership_accuracy=None,production_alerts=0))
    print('Pair/ownership report ready; availability increases do not establish correctness; event linkage0')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True);report(parser.parse_args().phase)
