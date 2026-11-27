"""Describe baseline-preserving integration, not a new recognition model or clinical result."""
import argparse
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_body_report_v8 import overlay
from heel_event_fallback_prepare_v12 import OLD,PAIR


def report(phase):
    summary = read(phase/'preserved_analysis/summary.json')
    samples = read(phase/'preserved_analysis/samples.json')
    folder = phase/'report'
    folder.mkdir(exist_ok=True)
    picks = []
    for case in sorted({r['task']['case'] for r in samples}):
        rows = sorted((r for r in samples if r['task']['case']==case),key=lambda r:r['task']['available_s'])
        picks.append((rows[len(rows)//2],'fixed_middle'))
        extra = [r for r in rows if r['supplementary'] is not None]
        if extra:
            picks.append((extra[0],'first_supplementary'))
    illustrations = []
    for row,rule in picks:
        task = row['task']
        if sha(Path(task['image']))!=task['image_sha256']:
            raise ValueError('Illustration source changed')
        with Image.open(task['image']) as source:
            rgb = np.asarray(source.convert('RGB')).copy()
        native = read(OLD/'inference/cache'/(task['key']+'.json'))
        chosen = read(phase/'inference/cache'/(task['key']+'.json'))
        primary = read(PAIR/'inference/cache'/(task['key']+'.json'))
        panels = [rgb,overlay(rgb,native['retained_people']),overlay(rgb,chosen['selected_people']),
                  overlay(rgb,chosen['wholebody'] or [],True)]
        titles = ['Source RGB',f"Native RTMO: {len(native['retained_people'])} candidates",
                  'Display pair: '+chosen['scope'],'RTMW crop outputs: anatomy/ownership UNVERIFIED']
        sheet = Image.new('RGB',(1280,850),'white')
        draw = ImageDraw.Draw(sheet)
        for i,(panel,title) in enumerate(zip(panels,titles)):
            x,y = (i%2)*640,(i//2)*418
            draw.text((x+8,y+7),title,fill='black')
            draw.text((x+8,y+24),'Local M indices; auxiliary IDs are NOT primary IDs; no clinical alerts',fill='black')
            sheet.paste(Image.fromarray(panel),(x,y+48))
        draw.text((8,836),f"{task['key']} | source {task['source_time_s']:.3f}s | {rule}; developer illustration NOT ground truth",fill='black')
        path = folder/(task['case']+'_'+rule+'.png')
        buffer = BytesIO()
        sheet.save(buffer,format='PNG')
        if path.exists() and path.read_bytes()!=buffer.getvalue():
            raise ValueError('Frozen illustration changed')
        if not path.exists():
            path.write_bytes(buffer.getvalue())
        illustrations.append(dict(key=task['key'],rule=rule,file=path.name,sha256=sha(path),
                                  selection_scope=chosen['scope'],primary_selected=bool(primary['selected_people']),not_ground_truth=True))
    s = summary
    insertion = s['sequence_insertion']
    lines = ['# 기존 추적 보존형 현재 영상 재검출 보완 v12','', '## 결론','',
        '**기존112행의 추적·측정 결과와58개 선택 쌍의 포즈를 그대로 보존하면서, 보류3프레임에 현재 영상 재검출 쌍 후보를 별도로 추가했다. 표시 가능한 쌍 후보는58→61이지만, 추가 하체 검사 통과0·확정 그립0이다.** 기존 모델보다 정확하다고 주장하거나 부상 경고를 활성화하지 않는다.', '',
        '## 범위와 두 통합 방식','',
        '기존6클립/5출처/112프레임과 v9·v11의 동결된 모델 출력을 재사용했다. 새 모델 추론·영상 움직임 계산·학습·영상 수집·수동 박스·전문가 답안은0이다. 이전v11 결과를 보고 설계한 사후 개발 통합 비교이지 새로운 독립 시험 또는 새 포즈 모델 학습이 아니다.', '',
        '현재v9에 선택 쌍이 있으면 무조건 원래 선택·RTMO17·RTMW133을 보존한다. v9가 보류한 경우에만 v11에서 두 현재 관측과 RTMW crop이 있고 최소한 한 포즈가 현재 RGB ROI의 새 검출인 후보를 보완 대상으로 삼는다. 이전 좌표·검색점·추정된 숨은 관절은 추가 관측으로 허용하지 않고, 같은현재프레임/영상SHA/가용시각과 원 검출 배열의 exact 대응을 검증한다.', '',
        '1. sequence insertion: 같은 원래v9 시간 추적기에 보완 후보를 삽입하고 처음부터 시간 순서로 다시 분석한다. 관절 좌표 보존만으로 다음프레임의 상태가 보존되는지 보장할 수 없기 때문에 실제 전후를 비교한다.',
        '2. isolated supplementary: 원래v9의112개 주 추적·각도·속도·관계·사건 행을 통째로 보존하고 보완 후보를 별도 필드에 제공한다. 보조ID는각현재프레임별 다른namespace이고, 주선수ID와 연결하지 않는다. 보조각속도와 보조접촉 연속성은 사용하지 않는다.', '',
        '두 방식 모두 거리·confidence·하체 검사 기준은 바꾸지 않았고 포즈를 합쳐 평균하지 않는다. 보완 원검출의 배열 순서0/1을 원래native 검출인덱스로 오해하지 않도록 별도namespace를 기록한다. 기본원본이 보류하면 주행의unknown 상태도 그대로다. 별도표시 후보가 있다고 기본주행의unknown을양성으로 바꾸지 않는다.', '',
        '## 실제 결과','',
        '| 개발 지표 | 기존v9 | 같은추적기 삽입 | 주추적 보존+보조 |', '|---|---:|---:|---:|',
        f"| 표시 쌍 후보 프레임 | {s['primary_pair_frames']} | {insertion['pair_frames']} | {s['combined_display_pair_frames']} |",
        f"| 주추적기에 들어간 쌍 프레임 | {s['primary_pair_frames']} | {insertion['pair_frames']} | {s['primary_pair_frames']} |",
        f"| 주상체 임시 연속 프레임 | {s['primary_continued_frames']} | {insertion['continued_frames']} | {s['primary_continued_frames']} |",
        f"| 주하체 검사 통과 표본 | {s['primary_guarded_chains']} | {insertion['guarded_chains']} | {s['primary_guarded_chains']} |",
        f"| 보조하체 검사 통과 표본 | - | 통합값에 포함 | {s['supplementary_guarded_chains']} |", '',
        f"같은추적기 삽입에서는 쌍61/연속35/하체17이었고, 기존선택58프레임의 상체상태·native후보매핑·검사통과·투영각·속도 의미차이 {insertion['existing_selected_semantic_changes']}개, 기존통과체인소실 {insertion['lost_usable_slots']}개였다. 이 자료에서는 악화가 관측되지 않았다. 다른 영상에서도 상태가 보존된다는 증명은 아니다.", '',
        f"주추적 보존형은 원래112행을 exact보존하고, 선택58쌍의 모델관절배열을 exact보존한다. 이는 설계한 소프트웨어 불변조건을 검증한 것이지 선수 ID/관절 정확도 향상이 아니다. 양head 원래사건-손뒤꿈치연결 {s['primary_scene_linked_frames']}, 추가그립 판정null, 알림0이다.", '',
        '| 사례 | 기존쌍 | 보조쌍 | 합계표시쌍 | 원래1후보에서 추가 | 보조체인 |', '|---|---:|---:|---:|---:|---:|']
    for r in s['cases']:
        lines.append(f"| {r['case']} | {r['primary_pair_frames']} | {r['supplementary_pair_frames']} | {r['combined_display_pair_frames']} | {r['supplementary_native_single_frames']} | {r['supplementary_guarded_chains']} |")
    lines.extend(['', '## 추가 후보가 측정으로 이어지지 않은 이유','',
        'case03_w_0017: 원래1후보에서 추가 쌍을 얻었지만 RTMO와RTMW의 상체가 두슬롯 모두 불일치했다. case04_w_0007: 원래3후보에서 보완했지만 한슬롯의 상체가 불일치했다. 두사람 상체 대응이 모두 필요하므로 하체관계 분석을 보류했다.', '',
        'case05_w_0011: 원래1후보에서 두상체 대응 검사는 통과했지만, 네다리의 조건 중3개는 같은이름 하체좌표 모델 간 불일치이고1개는 필요한관절체인 누락이었다. 모델이 현재RGB에서2포즈를 만들었다는 사실이 실제2선수의 하체 소유권 복구를 뜻하지 않는다.', '',
        '## 검증과 계산 비용','',
        f"원관절/기존선택 보존58개, 원분석행 보존112개, 추가현재관측6개(native3+ROI3)를 원모델 출력과 exact대조했다. 새모델호출 {s['new_model_calls']}, 새학습 {s['new_training_steps']}, 보조각속도0, transported measurements0, 공유ID0이다. C/D 재실행에서 파일·그림 일치를 확인한다.", '',
        '새추론0은 이미v11에서 계산한결과를 재사용했다는 뜻이다. 실제 새영상에서 이보완방식을 실행하려면 기본검출과영상흐름/현재ROI재검출 비용이 필요하다. 처리시간 절감·실시간FPS 개선·부상사전경고지연 단축을 입증한 결과가 아니다.', '',
        '기존selected 프레임의 의미비교에서 generation문자열 변경만으로 ID오류를 세지 않고 원래native후보 순서·연속성·측정값을 비교했다. 실제physical IDswitch·관절오차·그립오탐미탐은 독립정답 없이 계산하지 않는다. 전문가 답안과 기존맹검화면은 변경하지 않았다.', '',
        '## 그림과 한계','',
        '각사례 중앙6그림과 보조쌍이 있는사례의 시간상첫추가3그림을 원본/전체nativeRTMO/표시쌍/RTMW로 보관했다. 개발자비맹검 비교이며 정답·학습타깃이 아니다. M은해당프레임 모델배열의순서일뿐 물리선수ID가 아니다.', '',
        '기존결과 보존은 기존오류도 보존한다. v11개발그림에서 관찰한 상대몸에다리연결/같은다리혼동은 해결되지 않았다. 이번기여는 성공했다고보기어려운새조건이 기존결과를훼손하지않게 통합하는방법과 출력근거검증이며, 안정적인하체추적 성공이 아니다.', '',
        '투영각과속도는 실제3D관절각/과신전/인대힘이 아니고, HeelHook그립·탭·부상예측/예방효과는 미검증이다. 새모델을최선으로승격하지않는다. 현재정답없이 개발비교는가능하지만 논문의인식률결론은별도독립기준이필요하다.', '',
        '## 논문 연결과 다음 우선순위','',
        '[PoseTrack, Iqbal 등, CVPR2017](https://arxiv.org/abs/1611.07727)은 관절 검출뿐아니라 시간적 사람대응을 함께 다룬다. [Pose Flow, Xiu 등, BMVC2018](https://arxiv.org/abs/1802.00977)도 프레임간 대응/중복흐름 연결을 다룬다. 이 문제의식을 참고해 관측보존과시간상태를 분리했다. 두논문의 ILP/PFBuilder/PFNMS를 재현하거나 원성능을우리결과에 적용하지 않는다.', '',
        '다음핵심은 검출수를 더늘리는것보다 현재구별가능한 상체가 어떤하체를소유하는지를 전신포즈 생성단계에서 제한하는 방법이다. 이번실패는 박스가겹치면 서로다른 RTMWcrop이 같은사람/섞인몸을 예측할수있다는 기존문제와연결된다. 조건부포즈/부위대응 방향은 이전BUCTD실험과중복되지않는지를 먼저확인하고, 하체정답없이 후보수만성공지표로쓰지않는다.'])
    text = '\n'.join(lines)+'\n'
    path = folder/'report.md'
    if path.exists() and path.read_text(encoding='utf-8')!=text:
        raise ValueError('Frozen report changed')
    if not path.exists():
        path.write_text(text,encoding='utf-8')
    write(folder/'receipt.json',dict(illustrations=illustrations,report_sha256=sha(path),code_sha256=sha(Path(__file__)),
          independently_verified_accuracy=None,default_pose_model_promoted=False))
    print('Baseline-preserving comparison report ready; auxiliary lower chains0; clinical alerts0')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',type=Path,required=True)
    report(parser.parse_args().phase)
