"""Raw/model comparison illustrations and limitations, not adjudicated pose quality."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_body_v8 import points

EDGES=((5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16))
COLORS=((0,178,209),(210,72,130),(135,90,20),(62,132,62),(110,110,110))


def overlay(rgb,people,whole=False):
    image=rgb.copy()
    for i,p in enumerate(people):
        xy,valid=points(p,133 if whole else 17);color=COLORS[i%len(COLORS)]
        box=p['box_xyxy'];a=(int(max(0,box[0])),int(max(0,box[1])));b=(int(min(639,box[2])),int(min(359,box[3])))
        cv2.rectangle(image,a,b,color,1);cv2.putText(image,'M'+str(i),a,cv2.FONT_HERSHEY_SIMPLEX,.5,color,1)
        for j,k in EDGES:
            if valid[j] and valid[k]:cv2.line(image,tuple(np.rint(xy[j]).astype(int)),tuple(np.rint(xy[k]).astype(int)),color,2)
        indices=list(range(5,17))+([17,18,19,20,21,22] if whole else [])
        if whole:indices+=list(range(91,133))
        for j in indices:
            if valid[j]:
                where=tuple(np.rint(xy[j]).astype(int));cv2.circle(image,where,3 if j<23 else 1,color,-1)
                if j in (13,14,15,16,19,22):cv2.putText(image,str(j),where,cv2.FONT_HERSHEY_SIMPLEX,.35,(245,245,245),1)
    return image


def report(phase):
    summary=read(phase/'analysis/summary.json');samples=read(phase/'analysis/samples.json')
    inference=read(phase/'inference/receipt.json')
    folder=phase/'report';folder.mkdir(exist_ok=True)
    illustrations=[]
    for case in sorted({r['task']['case'] for r in samples}):
        rows=sorted((r for r in samples if r['task']['case']==case),key=lambda r:r['task']['available_s'])
        row=rows[len(rows)//2];task=row['task'];path=folder/(case+'_comparison.png')
        cached=read(phase/'inference/cache'/(task['key']+'.json'))
        if sha(Path(task['image']))!=task['image_sha256']:raise ValueError('Native illustration changed')
        with Image.open(task['image']) as original:rgb=np.asarray(original.convert('RGB')).copy()
        sheet=Image.new('RGB',(1920,426),'white');draw=ImageDraw.Draw(sheet)
        titles=['Native source RGB','RTMO body17: automatic person candidates','RTMW wholebody133: automatic RTMO crops']
        images=[rgb,overlay(rgb,cached['retained_people']),overlay(rgb,cached['wholebody'] or [],True)]
        for i,(title,image) in enumerate(zip(titles,images)):
            draw.text((i*640+8,8),title,fill='black')
            draw.text((i*640+8,27),'UNVERIFIED ID/side/anatomy/contact. M = local crop index only.',fill='black')
            sheet.paste(Image.fromarray(image),(i*640,48))
        draw.text((8,411),f"{case} | source t={task['source_time_s']:.3f}s | {row['upper_pair']['status']} | fixed middle illustration, not evaluation GT",fill='black')
        if not path.exists():sheet.save(path)
        illustrations.append(dict(case=case,key=task['key'],file=path.name,sha256=sha(path),
             selection='fixed middle sampled frame; nonblind illustration not GT',wholebody_available=cached['wholebody'] is not None))
    lines=['# 사건 후보와 상체·손·뒤꿈치·하체 체인 연결 v8','',
        '## 실제 구현','',
        '기존 6개 유튜브 클립/112개 창의 마지막 원본 RGB 프레임에 RTMO17 자동 다인 검출을 적용했다. 중복 후보 억제 후 정확히 두 후보가 남을 때만 자동 박스를 RTMW133에 입력했다. 수동 박스·사용자 관절 답지·학습 업데이트는0이다. 다른 사람 후보가 남아도 임의로 두 명만 고르지 않는다. 43개 프레임에 전신 포즈를 적용했으며 이는 실제 선수가 두 명임을 확인한 횟수가 아니다.',
        '', '기존 어깨·골반 기반 UpperPairCandidates를 재사용해 짧은 구간의 임시 ID를 만들었다. 가림·사람 수·상체 대응이 불확실하면 새 ID 세대로 시작하거나 연결을 보류한다. 임시 ID가 실제 선수 신원과 일치하거나 가림 동안 유지됐다는 뜻은 아니다.',
        '', 'RTMW의 손21점과 뒤꿈치·발가락 후보를 추가하고, RTMO와 RTMW의 상체가 맞는지 및 다른 사람과 더 가깝지 않은지 검사한다. 하체는 같은 이름의 hip/knee/ankle 두 모델 대응, heel/toes 후보, 투영 선분 길이 조건을 모두 만족해야 계산한다. 모델 confidence는 실제 가시성·정확도의 보정 확률이 아니다.',
        '', '손−뒤꿈치 근접과 다리 문맥을 통해 관계 후보를 만들고, v7 지속 점수 후보에 연결하는 인터페이스를 구현했다. 2D 근접은 실제 파지·관절기 성립·무릎 회전 부하를 증명하지 않는다.',
        '', '## 관측 결과','',
        '| 사례 | 프레임 | 상체 ID 연속 후보 | 기존 손목−발목 근접 프레임 | 손−뒤꿈치 근접 프레임 | 투영 하체 체인 표본 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in summary['cases']:
        lines.append(f"| {r['case']} | {r['frames']} | {r['upper_continued_frames']} | {r['baseline_wrist_ankle_proxy_frames']} | {r['fine_hand_heel_proxy_frames']} | {r['projected_chain_samples']} |")
    lines.extend(['',f"상체 임시 ID 연속 후보 {summary['upper_continued_frames']}프레임, 하체 투영 체인 {summary['projected_chain_samples']}개, 투영 각속도 후보 {summary['projected_velocity_samples']}개다. 손−뒤꿈치 정적 근접 후보는 {summary['fine_hand_heel_proxy_frames']}프레임이다. v7 지속 사건 점수와 동시에 조건을 만족한 연결 후보는 두 head 모두0프레임이었다.",
        '', '**이번 단계는 연결 기능의 구현과 실패 원인 진단이며, 안정적인 선수별 하체 인식에 성공한 결과가 아니다.** 기존 손목−발목 후보와 새 손−뒤꿈치 후보는 정의·모델·조건이 달라 개수 감소를 오탐 감소로 해석하지 않는다.',
        '', '주요 병목은 검출 후보 수가 두 명이 아닌 경우, 임시 상체 ID 대응 실패, 두 모델의 같은 이름 하체 좌표 불일치다. 검출이 없거나 3명 이상인 프레임을 임의 음성으로 만들지 않았고, 새 관계에 필요한 confidence와 체인 조건을 낮춰 결과를 맞추지 않았다.',
        '', '## 운동학적 수치의 범위','',
        'projected_knee_interior_deg는 hip−knee와 ankle−knee 두 영상 평면 벡터의 내각이다. 실제 3D 무릎 굴곡/과신전으로 부르지 않는다. projected_shank_foot_axis_deg는 knee→ankle과 heel→발가락 평균점 방향의 투영각이며 발목 배측굴곡·저측굴곡의 실제 해부학적 관절각이 아니다.',
        '', '각속도 후보는 같은 임시 ID·같은 예측 측·연속 유효 관측에서만 계산한다. 누락·ID 세대 변경·0.35초 초과 공백에서는 계산하지 않고 보간하지 않는다. 통과한11개 체인도 좌우·관절 소유권이 실제로 맞다는 독립 검증이 없어 전문가 운동학 정답으로 사용하지 않는다. ROM·인대 부하·회전 토크·부상 위험은 산출하지 않았다.',
        '', '## 원본 비교 화면','',
        '각 사례의 표본 중앙 프레임 하나를 원본/RTMO/RTMW로 나란히 보관했다. 결과에 맞춰 좋은 프레임만 고르지 않았으나, 개발자가 결과를 본 뒤 만드는 비맹검 설명 그림으로 정확도 정답이 아니다. M0/M1은 해당 프레임의 crop 순서이며 실제 선수 A/B가 아니다. 그림은 기존 맹검 전문가 화면에 넣지 않았다. 검토를 완료하기 전 참가자에게 AI 그림을 보여주면 예측 노출을 따로 기록해야 한다.',
        '', '## 논문 근거와 비용','',
        '[RTMW, Jiang 등](https://arxiv.org/abs/2407.08634)의 공개2D 전신 모델을 사용했다. [공식 COCO-WholeBody 정의](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/coco_wholebody.py)를 확인해 heel19/22, hand91~132 등의 이름을 연결했다. 본 연구의 BJJ 환경에서 해당 논문의 성능이 그대로 나온다고 주장하지 않는다.',
        '',f"실제 새 RTMO 호출 {inference['original_detector_calls']}회, RTMW person-crop 추론 {inference['original_wholebody_person_crops']}회. CPU 백엔드이며 실시간 end-to-end 성능을 확인하지 않았다. RTMO BGR/RTMW RGB와 ONNX 실제288x384 입력을 고정했다. 기존 모델 해시·vendor commit·원본 PNG를 확인했고 completed cache는 재사용한다.",
        '', '새 학습·물리 ID 검증·접촉 정답 검증·실제 관절각 정확도·독립 사건 정확도·운영 부상 경고는 모두0 또는 미산출이다. 기존 v4 검토 답안·v7 점수·이전 모델은 보존한다.',
        '', '## 다음 기술 우선순위','',
        '먼저 검출 혼동과 같은 신체의 두 모델 간 하체 불일치를 개선해야 한다. 손−뒤꿈치 근접 임계값을 낮추는 것으로 해결됐다고 하지 않는다. 배경 인물과 실제 대결 쌍을 구분하는 후보 선택, 접촉 상황용 포즈 학습/파츠 소유권 검증을 별도 대조하고, 좌우·다리 소유권이 확인된 소규모 독립 표본에서 정확도를 평가하는 순서가 필요하다.'])
    text='\n'.join(lines)+'\n';doc=folder/'report.md'
    if doc.exists() and doc.read_text(encoding='utf-8')!=text:raise ValueError('Frozen report changed')
    if not doc.exists():doc.write_text(text,encoding='utf-8')
    write(folder/'receipt.json',dict(illustrations=illustrations,report_sha256=sha(doc),code_sha256=sha(Path(__file__)),
          accuracy=None,verified_physical_ids=0,verified_contacts=0,production_alerts=0))
    print('Six fixed raw/RTMO/RTMW illustrations ready; observed linkage0, not a recognition success')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True);report(parser.parse_args().phase)
