"""Show failed ownership policies, not just their retained output coverage."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_condition_report_v13 import save_image
from lower_owner_report_v16 import COLORS
from lower_owner_reassociate_v18 import anchors,METHODS

LABELS=dict(input_slot='기존 입력 슬롯',whole_supported='몸통 재연결 / 모호하면 기존 유지',
            whole_selective='몸통 재연결 / 모호하면 보류',hip_selective='골반-다리 연결 / 모호·충돌 보류')


def predictions(rgb,points,mapping,gt=False):
    image=rgb.copy();boxes=[]
    for p in points:
        owner=p['owner'] if gt else (mapping or {}).get(p['slot'],'?');color=COLORS[owner]
        xy=tuple(np.rint(p['xy']).astype(int));cv2.circle(image,xy,6,color,2 if gt else -1)
        label=owner+('K' if p['kind']=='knee' else 'N')
        width,height=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.45,1)[0]
        options=[]
        for dx,dy in ((8,-8),(8,18),(-width-8,-8),(-width-8,18),(8,-28),(8,38),(-width-8,-28),(-width-8,38)):
            x=max(3,min(636-width,xy[0]+dx));y=max(height+3,min(354,xy[1]+dy))
            box=(x-2,y-height-3,x+width+2,y+4)
            overlap=sum(max(0,min(box[2],b[2])-max(box[0],b[0]))*max(0,min(box[3],b[3])-max(box[1],b[1])) for b in boxes)
            options.append((overlap,x,y,box))
        _,x,y,box=min(options,key=lambda o:o[0]);boxes.append(box)
        cv2.line(image,xy,(x,y-height//2),color,1)
        cv2.putText(image,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.45,(20,20,20),3)
        cv2.putText(image,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
    return image


def upper_panel(rgb,pair):
    image=rgb.copy()
    for i,p in enumerate(pair['selected_people']):
        for j,xy in anchors(p).items():
            xy=tuple(np.rint(xy).astype(int));color=(250,195,25) if i==0 else (30,210,225)
            cv2.circle(image,xy,4,color,2)
            text=f"s{i}"+('S' if j in (5,6) else 'H')
            cv2.putText(image,text,xy,cv2.FONT_HERSHEY_SIMPLEX,.4,(20,20,20),3)
            cv2.putText(image,text,xy,cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
    return image


def report(phase):
    plan=read(phase/'plan.json');summary=read(phase/'analysis/summary.json');rows=read(phase/'analysis/frames.json')
    folder=phase/'report_readable';folder.mkdir(exist_ok=True);figures=[]
    for row in rows:
        if not row['reference']['owner_reference_eligible']:continue
        key=row['frame']['key'];task=next(t for t in plan['tasks'] if t['frame']['key']==key)
        if sha(Path(row['image']))!=row['frame']['image_sha256']:raise ValueError('Source image changed')
        with Image.open(row['image']) as image:rgb=np.array(image.convert('RGB'))
        owner={int(k):v for k,v in row['fixed_input_owner_mapping'].items()} if row['fixed_input_owner_mapping'] else None
        panels=[predictions(rgb,row['reference']['points'],None,gt=True),upper_panel(rgb,read(Path(task['pair_path'])))];titles=[
            'Reviewer 1: visible lower reference only','RTMO input shoulder/hip anchors: s0 and s1']
        for method,title in zip(METHODS,('Input-slot baseline','Whole supported: ambiguous -> baseline',
                                      'Whole selective: ambiguous -> unknown','Hip selective: ambiguity/collision -> unknown')):
            result=row['methods'][method];panels.append(predictions(rgb,result['predictions'],owner))
            titles.append(title+f" | owner+location: {result['owner']['hits']}/{len(row['reference']['points'])}")
        sheet=Image.new('RGB',(1280,1270),'white');draw=ImageDraw.Draw(sheet)
        for i,(img,title) in enumerate(zip(panels,titles)):
            x,y=(i%2)*640,(i//2)*415
            draw.text((x+8,y+7),title,fill='black')
            draw.text((x+8,y+25),'Lower panels: yellow=A, cyan=B, gray=?; K=knee, N=ankle. Hypotheses only.',fill='black')
            sheet.paste(Image.fromarray(img),(x,y+47))
        draw.text((8,1251),key+' | Identical coordinates and candidate budget. Single-review development data; not injury detection.',fill='black')
        name=key+'.png';save_image(folder/name,sheet);figures.append(dict(file=name,sha256=sha(folder/name)))
    lines=['# 선수 소유권 재연결 대조 v18','',
        '## 결론','',
        '**이번 몸통·골반 기반 재연결은 기존 소유권 일치3/10을 개선하지 못했다. 운영 기본값으로 채택하지 않는다.** 하체 위치와 후보예산을 고정하여 연결 변경만 비교했고, 실패 결과도 그대로 보존했다.','',
        '## 고정 조건','',
        '검토자1의 v16 제출 답지와 v17 전체12장/26개 visible 하체점/80개 후보를 그대로 사용했다. 양쪽 몸통 정답이 보이는4장10개 하체점만 소유권 기본분모다. 다른16점도 위치 비교에 남겼다. 보조 단일후보16개는 owner 미확정이며 어느 방법도 A/B로 승격시키지 않는다.','',
        '좌표·관절 종류·raw response·순서·후보 수의 JSON 값이 정확히 같은지 검사했다. 선수 무시 위치 매칭도 v17과 동일하다. 640x360의10px 기본/20px 보조, side-free 일대일 매칭, v16 RTMO입력-사람몸통60px 대응을 유지했다. 하체 정답으로 출력 슬롯을 고르지 않는다.','',
        '## 구현과 대조군','',
        '입력 RTMO와 출력 RTMW의 현재 어깨5/6·골반11/12만 재연결에 사용한다. 점수0.3·유한·영상 내 상체 anchor를 사용하지만 모델 response를 확률로 해석하지 않는다. 입력 어깨-골반 길이 중앙값을 공통 scale로 사용한다. 최소20px 길이가 없으면 연결을 보류한다.','',
        '몸통 비교: 이름이 같은 공통 상체 anchor 최소3개, 어깨·골반 각각 포함. 평균 거리/scale로2x2 비용을 만든다. 두 선수의 일대일 대응 중 합계가 작은 것을 제안하되 각 비용≤0.75, 행과 열의 자기-상대 차이≥0.15를 모두 요구한다. 모호할 때 기존 입력슬롯을 유지하는 정책과 소유권만 미확정으로 바꾸는 정책을 별도로 비교한다.','',
        '골반 비교: 출력 각 골반점에서 입력 선수별 두 골반점까지 최소 거리/scale를 비교한다. 비용≤0.5, 상대여유≥0.15이면 같은 모델 anatomical-side의 무릎·발목 후보에 그 입력슬롯을 제안한다. 한 선수로3개 이상 다리 chain이 몰리면 해당 선수의 충돌 chain을 모두 미확정으로 둔다. 종류당2개/선수 예산을 초과해서 점수를 올리지 않는다.','',
        '**골반-다리의 같은 모델 index는 실제 같은 다리라는 검증이 아니다.** 답지 자체에도 좌우·같은 다리 연결 정답이 없다. 따라서 chain 기준은 시험용 가설이며 각도/ROM 계산을 허용하지 않는다. 가까운 anchor만으로 혼합 골격을 복구할 수 있다고 가정하지 않는다.','',
        '임계값·core/runner 코드 hash를 평가 저장 전에 고정했다. 기존 개발 결과를 본 뒤 설계했으므로 공개 사전등록이나 독립 맹검 시험은 아니다. 최초 preflight는 pair 없는 cache의 wholebody=null 입력에서 중단됐고 결과 저장/모델호출/학습은0이었다. adapter만 빈 목록으로 처리해 별도 verified plan을 고정했으며 임계값은 바꾸지 않았다.','',
        '## 결과','',
        '| 방법 | 전체 위치10px /26 | 소유권+위치10px /10 | 소유권20px /10 | 후보 수 | 입력슬롯 변경 | 소유권 보류 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for m,s in summary['methods'].items():
        lines.append(f"| {LABELS[m]} | {s['geometry_hits_10px']} | {s['owner_hits_10px']} | {s['owner_hits_20px']} | {s['lower_candidates']} | {s['reassigned_candidates']} | {s['withheld_candidates']} |")
    lines.extend(['','모든 방법의20px 위치 일치는21/26이다. 후보 수80과 좌표는 동일하고, 보류된 점도 위치 후보로 남는다. 소유권 보류는 무릎/발목 검출 삭제가 아니다. 입력슬롯 변경은0개로, 서로 뒤집힌 전체 골격을 단순 교환해 해결하는 사례는 이 기준에서 확인되지 않았다.','',
        '몸통 정책은12장 중5장 기존 대응 지지,3장 모호/거리초과,4장 쌍 없음이었다. 소유권 평가4장 중3장에서 몸통 대응이 모호했다. 지지될 때만 재연결하고 그렇지 않으면 유지하는 정책은 기존과 완전히 같은 소유권 점수를 얻었다. 선택적 보류 정책은3/10→1/10으로 감소했다. 보류가 실제 오탐을 줄였다는 결론은 낼 수 없다.','',
        '| 소유권 평가 프레임 | 기존 | 몸통 선택적 | 골반 선택적 | 몸통 상태 |','|---|---:|---:|---:|---|'])
    for r in rows:
        if r['reference']['owner_reference_eligible']:
            lines.append('| '+r['frame']['key']+' | '+' | '.join(str(r['methods'][m]['owner']['hits']) for m in ('input_slot','whole_selective','hip_selective'))+' | '+r['model_proposal']['whole']['status']+' |')
    lines.extend(['','## 실패에서 얻은 판단','',
        'case03_sample2에서 두 출력 골반 모두 같은 입력 선수로 몰려4개 chain 충돌이 발생했다. case04_sample1은3개, case04_sample2도 한 출력의 골반점이 상대 입력에 가까워3개 chain 충돌이 발생했다. 이 정보는 모델 anchor 충돌 진단이지 실제 사람의 다리4개라는 관측은 아니다. 전체 pose 슬롯 교환이나 hip 근접만으로 혼합된 하체를 안정적으로 분리하지 못했다.','',
        '같은 사람의 상체처럼 보이는 output 아래에도 상대 다리가 섞일 수 있다. 위 실험은 현재 whole-pose/hip 기하학 규칙의 한계를 보여줄 뿐 모든 단일 카메라 방법이 불가능하다는 증명은 아니다. 현재 성능 부족을 인정하고 후보 수 감소·불확실성 보류를 정확도 상승으로 포장하지 않는다.','',
        '## 문헌과 다음 실험','',
        '[Part Affinity Fields](https://arxiv.org/abs/1611.08050)는 관절 사이의 이미지 기반 연결 정보를 학습해 사람별 신체 부분을 묶는 접근이다. 이번 근접 규칙은 PAF를 구현하거나 재현한 것이 아니다. [BUCTD](https://arxiv.org/abs/2306.07879)는 겹치는 top-down 영역의 모호함을 pose proposal 조건으로 다룬다. 기존 공개 preNet/CoAM 대조도 이 개발자료에서 우세하지 않았으므로 논문 존재만으로 BJJ 성능 향상을 보장하지 않는다.','',
        '다음 우선순위는 전체 박스 ID가 아니라 관절/다리 단위의 RGB 소유권 근거와 시간적 연결을 검증하는 것이다. 가려짐 전후의 실제 보이는 관절로 학습 쌍을 만들고 어려운 겹침에서는 보류하는 방향을 별도 실험해야 한다. 단, 현재 point owner 정답에는 골반·좌우·다리 연결 정답이 없어 완전한 chain 감독학습 자료가 아니다.','',
        '학습/설정 선택에 사용한 원본을 최종 시험에 다시 넣지 않는다. 서로 다른 원본·선수/세션의 train/evaluation split과 사람이 독립 확인한 최소 owner labels가 필요하다. 자체 예측을 답지로 만들어 같은 모델을 채점하지 않는다. 검토자2를 지금 필수 조건으로 삼지는 않지만, 검토자1 잠정 답지와 소수 개발자료의 한계를 논문에 명시해야 한다.','',
        '## 검증 범위','',
        '신규 모델호출0/학습0/새영상0/답지수정0/운영경고0. auxiliary owner확정0, 모델 승격0. precision/전체오탐율·IDSW·부상예측·힐그립·탭·실시간 지연은 평가하지 않았다. 위치19/26과 소유권3/10은 서로 다른 분모의 단일검토자 개발 일치 개수이며 일반 인식률이 아니다.','',
        '4개의 비교 그림은 정답·입력 상체 anchor·기존·지원된 몸통 재연결·몸통 보류·골반 보류를 나란히 보여준다. 노랑A/청록B는 소유권 가설, 회색은 미확정이다. 그림의 연결선이나 모델 좌우를 해부학 정답으로 추가하지 않았다.'])
    path=folder/'report.md';raw=('\n'.join(lines)+'\n').encode('utf-8')
    if path.exists() and path.read_bytes()!=raw:raise ValueError('Frozen report changed')
    if not path.exists():path.write_bytes(raw)
    write(folder/'receipt.json',dict(figures=figures,report_sha256=sha(path),code_sha256=sha(Path(__file__))))
    print(dict(figures=len(figures),owner_improvement=False,report=str(path)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);report(p.parse_args().phase)
