"""Partial raw observations are not verified athletes, risk, or full-pair recovery."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_condition_report_v13 import save_image
from lower_owner_report_v16 import markers


def partial_markers(rgb,points):
    img=rgb.copy()
    for p in points:
        xy=tuple(np.rint(p['xy']).astype(int));cv2.circle(img,xy,5,(160,75,225),-1)
        label='?K' if p['kind']=='knee' else '?N';x=max(2,min(598,xy[0]+7));y=max(15,min(350,xy[1]-6))
        cv2.putText(img,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.45,(20,20,20),3)
        cv2.putText(img,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
    return img


def report(phase):
    plan=read(phase/'plan.json');summary=read(phase/'analysis/summary.json');rows=read(phase/'analysis/frames.json')
    folder=phase/'report';folder.mkdir(exist_ok=True);illustrations=[]
    for row in rows:
        if row['selection_status']!='auxiliary_single_unverified':continue
        frame=row['frame']
        if sha(Path(row['image']))!=frame['image_sha256']:raise ValueError('Raw image changed')
        with Image.open(row['image']) as image:rgb=np.array(image.convert('RGB'))
        panels=[markers(rgb,row['reference']['points'],gt=True),rgb.copy(),
                partial_markers(rgb,row['methods']['partial_native']['predictions']),
                partial_markers(rgb,row['methods']['partial_rtmw']['predictions'])]
        titles=['Human reviewer 1: visible knee/ankle','Previous pair-only output: no selected pair',
                'Current single RTMO: no assigned owner','Current single RTMW: no assigned owner']
        sheet=Image.new('RGB',(1280,880),'white');draw=ImageDraw.Draw(sheet)
        for i,(img,title) in enumerate(zip(panels,titles)):
            x,y=(i%2)*640,(i//2)*415
            draw.text((x+8,y+7),title,fill='black');draw.text((x+8,y+25),'K=knee; N=ankle; ?=unknown athlete owner. No second person invented.',fill='black')
            sheet.paste(Image.fromarray(img),(x,y+47))
        draw.text((8,840),frame['key']+' | '+', '.join(f"{m}:{row['methods'][m]['geometry']['hits']}/{len(row['reference']['points'])}" for m in ('baseline_rtmw','partial_native','partial_rtmw')),fill='black')
        draw.text((8,861),'Single-review development comparison; additional location candidates are not two-athlete recognition.',fill='black')
        name=frame['key']+'.png';save_image(folder/name,sheet);illustrations.append(dict(file=name,sha256=sha(folder/name)))
    methods=summary['methods'];lines=['# 단일 후보 보존형 하체 관절 위치 복구 v17','',
        '## 결론','',
        '**검토자1의 개발 답지에서 하체 위치 일치가10/26→19/26으로 늘었다. 그러나 두 선수 소유권 일치는3/10으로 그대로다.** 쌍이없다는이유로현재단일후보의관절까지버리지않도록분석파이프라인을분리했다. 새모델학습이나두선수인식성공은아니다.','',
        '## 실패 원인','',
        'v16에서출력없었던4장모두native RTMO raw1명/retained1명이었다. 중복제거에서두번째후보가삭제된상황이아니며,여러후보중선수쌍을고를수없어보류한것도아니다. 검출기가하나의골격후보만제공했고2명쌍이없는상태에서기존RTMW는실행되지않았다. 단일검출이실제한사람만포함하는지,두사람이합쳐진골격인지는확정하지않는다.','',
        '## 구현','',
        'v16 RTMW기준선의8선택쌍프레임출력·GT매칭·소유권매칭은exact보존한다. v12scope unknown이고native retained1일때만현재검출box로RTMW133을한번실행한다. 최대4개의무릎·발목후보에frame별aux_single namespace/owner=None/identityFalse/measurementFalse/velocityNone을부여한다. 강제두명·GT수동crop·좌표평균·숨은관절생성·과거관절복사·최상위2명선택은없다.','',
        'baseline RTMW vs baseline+single native RTMO vs baseline+single RTMW를같은12장/26하체정답/10owner정답에비교한다. 기존rawpositive유한영상내좌표/sidefree종류별일대일10px매칭을유지한다. primaryowner분모가있는4장의관측은그대로이며보조후보는주선수ID에연결하지않는다.','',
        '## 결과','',
        '| 방법 | 위치10px일치 /26 | 보조20px위치 /26 | 소유권+위치10px /10 | 출력후보 | 포즈후보있는프레임 /12 |',
        '|---|---:|---:|---:|---:|---:|']
    labels={'baseline_rtmw':'기존 RTMW 쌍 조건','partial_native':'기존 + 단일 RTMO','partial_rtmw':'기존 + 단일 RTMW'}
    for m,s in methods.items():lines.append(f"| {labels[m]} | {s['geometry_hits_10px']} | {s['geometry_hits_20px']} | {s['owner_hits_10px']} | {s['predicted_lower_candidates']} | {s['pose_output_frames']} |")
    lines.extend(['','| 이전 미출력 사진 | 사람 하체표시 | 단일 RTMO위치일치 | 단일 RTMW위치일치 |','|---|---:|---:|---:|'])
    for r in summary['singleton_recovery']:lines.append(f"| {r['key']} | {r['visible_references']} | {r['native_hits']} | {r['rtmw_hits']} |")
    lines.extend(['',
        '이전에미출력이던12개하체정답중native6개,RTMW9개의위치가10px내일치했다. 모델refine의추가이득은이자료에서3개다. 기존위치일치10개는일치reference목록까지유지됐고paired8프레임의전체후보·geometry/owner결과를검증했다. 단일RTMW출력4개씩총16후보추가라총후보64→80으로증가한다. 가려짐/미확정위치의정답이없어추가후보의precision/전체오탐율은산출하지않았다.','',
        '19/26은선수를무시한위치일치이며신뢰할선수별관절19개나인식률73.1%를뜻하지않는다. 두선수복구0/보조소유권확정0/주owner일치3/10이다. 보이지않는몸통을사용자에게추정하게하지않고현재owner분모도늘리지않았다.','',
        '## 실제 실행과 검증','',
        '실제신규RTMW4call,신규RTMO0/새영상0/학습0/AI라벨0. raw검출cache재사용과RTMW현재RGB BGR→RGB변환/자동bbox/288x384공식ONNX를사용했다. 원RTMWmodelSHA bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054와rtmlib원commit확인. backend CPU/4threads. crop구간시간은전체앱FPS/실시간경고지연이아니다.','',
        '최초추론core가4개관절ID를읽으려고평가SciPy를import해topdown런타임에서import실패했다. 이시도는forward0이다. 실패plan을보존하고관절ID만독립상수로분리해새verified plan에서정상4call을실행했다. 기존venv패키지를설치/변경하지않았다. C/D관련tests및완성cache추가call0/analysis·그림byte재현을검증한다.','',
        '## 문헌과 기여 범위','',
        '[RTMO, CVPR2024](https://arxiv.org/abs/2312.07526)의공개현재검출과[RTMW](https://arxiv.org/abs/2407.08634)의공개wholebody모델을사용했다. 원논문COCO AP/FPS를BJJ결과로옮기지않는다. 이번자체변경은모델구조/훈련손실이아니라원래쌍선택게이트가부분관측까지막는문제를분리한후처리·추론정책이다. 기존v12는complete2후보fallback이었고이번은단일관측/ownerunknown을별도로유지한다.','',
        '## 한계와 다음','',
        '단일검토자·재사용개발자료·소수12장이라독립일반화/최종논문정확도미검증이다. 입력검출box에상대신체가겹치면RTMW도혼합골격을만들수있다. 모든single관절을임의선수A/B로연결하면오류를확신하게될수있어별도unknown으로둔다. 원검토UI·학습/평가답안·기본운영모델·부상경고는변경하지않았다.','',
        '다음실질문제는관측가능관절의선수귀속이다. 현재owner평가가능4장의입력상체-RTMW하체연결오류를먼저분석하고,이번보조후보를선수ID에연결하는기준을독립적으로비교해야한다. 새partial위치결과만으로관절각/ROM/힐그립/탭/위험판정을계산하지않는다.'])
    path=folder/'report.md';raw=('\n'.join(lines)+'\n').encode('utf-8')
    if path.exists() and path.read_bytes()!=raw:raise ValueError('Frozen report changed')
    if not path.exists():path.write_bytes(raw)
    write(folder/'receipt.json',dict(illustrations=illustrations,report_sha256=sha(path)))
    print(dict(figures=len(illustrations),report=str(path)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);report(p.parse_args().phase)
