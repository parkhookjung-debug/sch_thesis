"""Single-review comparison figures and explicit limits; no labels changed."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_condition_report_v13 import save_image

LABELS={'rtmo_selected':'RTMO selected pair','rtmw_selected':'RTMW selected pair',
        'prenet_raw':'BUCTD preNet raw','coam_raw':'BUCTD CoAM raw',
        'prenet_mode_gate':'preNet raw + mode withholding','coam_mode_gate':'CoAM raw + mode withholding'}
COLORS={'A':(250,195,25),'B':(30,210,225),'?':(180,180,180)}


def markers(rgb,points,owners=None,gt=False):
    img=rgb.copy()
    for p in points:
        owner=p['owner'] if gt else (owners or {}).get(p['slot'],'?')
        xy=tuple(np.rint(p['xy']).astype(int));color=COLORS[owner]
        cv2.circle(img,xy,6,color,2 if gt else -1)
        kind='K' if p['kind']=='knee' else 'N'
        label=owner+kind if gt or owner!='?' else 's'+str(p['slot'])+kind
        x=max(2,min(590,xy[0]+8));y=max(15,min(352,xy[1]-6))
        cv2.putText(img,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.45,(20,20,20),3)
        cv2.putText(img,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
    return img


def report(phase):
    plan=read(phase/'plan.json');summary=read(phase/'analysis/summary.json');rows=read(phase/'analysis/frames.json')
    folder=phase/'report';folder.mkdir(exist_ok=True)
    comparison={};geometry_owner_diagnostics={}
    for m in summary['methods']:
        potential=sum(len(r['reference']['points']) for r in rows if r['pair_scope']=='unknown')
        known_geom=sum(r['methods'][m]['geometry']['hits'] for r in rows if r['reference']['owner_reference_eligible'])
        crossing=0
        for r in rows:
            if not r['reference']['owner_reference_eligible']:continue
            mapping=r['owner_association']['60.0']['mapping']
            if mapping is None:continue
            pred=r['methods'][m]['predictions'];gt=r['reference']['points']
            for match in r['methods'][m]['geometry']['matches']:
                slot=pred[match['prediction']]['slot']
                if mapping[str(slot)]!=gt[match['reference']]['owner']:crossing+=1
        geometry_owner_diagnostics[m]=dict(owner_eligible_geometry_hits=known_geom,
             spatial_match_assigned_other_owner=crossing,selected_pair_unavailable_reference_points=potential,
             not_full_owner_error_rate=True)
    for row in rows:
        frame=row['frame'];entry=next(e for e in plan['frames'] if e['frame']==frame)
        if sha(Path(entry['image']))!=frame['image_sha256']:raise ValueError('Reference image changed')
        with Image.open(entry['image']) as image:rgb=np.array(image.convert('RGB'))
        sheet=Image.new('RGB',(1280,1270),'white');draw=ImageDraw.Draw(sheet)
        panels=[markers(rgb,row['reference']['points'],gt=True)]
        titles=['Human reviewer 1: visible knee/ankle only']
        mapping=row['owner_association']['60.0']['mapping']
        mapping={int(k):v for k,v in mapping.items()} if mapping else None
        for m in ('rtmo_selected','rtmw_selected','prenet_raw','coam_raw'):
            panels.append(markers(rgb,row['methods'][m]['predictions'],mapping));titles.append(LABELS[m])
        for i,(panel,title) in enumerate(zip(panels,titles)):
            x,y=(i%2)*640,(i//2)*415
            draw.text((x+8,y+7),title,fill='black');draw.text((x+8,y+25),'Yellow=A; cyan=B; gray=unmapped input slot. K=knee; N=ankle.',fill='black')
            sheet.paste(Image.fromarray(panel),(x,y+47))
        x,y=648,846
        draw.text((x,y),frame['key']+' | '+frame['source_task_key'],fill='black');y+=28
        draw.text((x,y),f"Visible lower references: {len(row['reference']['points'])}",fill='black');y+=25
        draw.text((x,y),f"Both human torso anchors: {row['reference']['owner_reference_eligible']}",fill='black');y+=25
        draw.text((x,y),'Input pair: '+row['pair_scope'],fill='black');y+=25
        for m in ('rtmo_selected','rtmw_selected','prenet_raw','coam_raw'):
            r=row['methods'][m];own='not evaluable' if r['owner'] is None else str(r['owner']['hits'])+'/'+str(r['owner']['reference_points'])
            draw.text((x,y),f"{LABELS[m]}: location {r['geometry']['hits']}/{r['geometry']['reference_points']}; owner+location {own}",fill='black');y+=29
        draw.text((x,y+8),'Single-review development data. No left/right leg pairing.',fill='black')
        draw.text((8,1252),'Human labels unchanged. Not independent test, injury risk, or trained new classifier.',fill='black')
        name=frame['key']+'.png';save_image(folder/name,sheet);comparison[name]=sha(folder/name)
    lines=['# 검토자 1 기준 선수별 하체 관절 비교 v16','',
        '## 결론','',
        '**이 답지에서 RTMW 선택쌍 파이프라인의 위치·소유권 일치가 가장 많았지만, 성능은 아직 낮고 새로운 학습 모델의 우월성은 입증되지 않았다.** 단일 검토자의 잠정 개발 평가이며 학습·모델 변경은 없다.','',
        '## 답지와 분모','',
        '120항목 중 visible37=몸통11+무릎·발목26, 가려짐48, 소유권불확실35다. 양쪽 몸통 기준점이 보이는 case03/case04 각2장, 총4장의 하체10점을 소유권+위치 기본분모로 삼았다. 나머지16개 하체점도 위치 비교에는 포함하지만, 숨은 몸통을 추정해서 선수 대응 정답으로 쓰지 않았다.','',
        '전체12장은 이미 사용한6클립/5출처다. 26개 관절을26명의 독립 피험자 또는 독립 실험으로 세지 않는다. 검토자1의 제출revision을 private에 고정하고 실제 이름은 보고서에 쓰지 않는다. 전문가·AI미노출은 자기보고이며 별도 검증되지 않았다. 검토자2 없이 진행한 만큼 합의 정답·독립 벤치마크로 주장하지 않는다.','',
        '## 비교 방법','',
        '같은 v12의 현재 선택선수 슬롯을 RTMO/RTMW/공식preNet/CoAM에 공통 사용했다. 모델 소유권 슬롯은 현재 입력 RTMO의 유효 어깨 중심과 골반 중심 사이 중앙점을 사람의 두 몸통 표시와 대응시켰다. 거리60px·자기/상대 양방향여유12px를 기본 규칙으로 정했다. 하체 정답을 보고 슬롯을 바꾸지 않으며, BUCTD 출력상체로 별도 유리한 대응을 선택하지 않는다. 모델 대응에 실패하면 소유권 분모는 유지하고 해당 점은 미일치다.','',
        '무릎/발목 종류별 일대일 매칭이며 좌우는 무시한다. 640x360에서10px 이내를 기본 일치로,20px를 보조 진단으로 보고했다. dummy항목이 있는 [SciPy linear_sum_assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)로 허용반경 내 일치 수를 우선 최대화하고 거리로 동점을 구분한다. 하나의 예측을 두 정답에 중복 대응시키지 않는다.','',
        '하체는 모든 모델에서 영상 내 유한한 positive-response 좌표를 후보로 사용하는 미보정 raw-coordinate 진단이다. 모델별 confidence를 같은 가시성 확률이라고 가정하거나0.3 등 모델별 다른문턱으로 비교하지 않았다. 소유권 입력의 상체에만 기존0.3 기준을 사용했다. 저점수 잘못된 후보도 포함될 수 있어 이것은 운영 경고 정확도가 아니다. 입력쌍이 있으면 최대2개/종류/슬롯으로 예산이 같다.','',
        '모호도 보류 대조는 기존 preNet/CoAM 원 argmax 좌표를 그대로 두고 v14 single_region만 유지한다. 대표 영역 중심으로 좌표를 옮기거나 여러 peak 중 정답에 가까운 것을 고르지 않는다. 임계값은 결과 전에 코드/plan에 고정했지만, 라벨 가용성은 이미 확인했으므로 공개사전등록/맹검 설계가 아니다.','',
        '## 결과','',
        '| 파이프라인 | 전체 위치 일치 /26, 선수 무시 | 소유권+위치 일치 /10 | 보조20px 소유권+위치 /10 | 출력 후보 수 |',
        '|---|---:|---:|---:|---:|']
    for m,s in summary['methods'].items():
        lines.append(f"| {LABELS[m]} | {s['geometry_hits_10px']} | {s['owner_hits_10px']} | {s['owner_hits_20px']} | {s['predicted_lower_candidates']} |")
    lines.extend(['',
        '전체 위치 일치는 선수 소유권을 무시한 참고 수치이며 주 결과인 소유권+위치와 서로 다른분모다. 예를 들어 RTMW10/26을 선수 구분 정확도38.5%라고 부르면 안 된다. RTMW 소유권+위치는3/10이며 이 작은 개발 부분집합의 일치율30%다. 공식모델 일반 성능·부상 예방·최종 논문 성능으로 일반화하지 않는다.','',
        '## 실패 분리','',
        f"12장 중4장은 선택쌍이 없고, 그 안에 보이는 하체정답 {geometry_owner_diagnostics['rtmw_selected']['selected_pair_unavailable_reference_points']}개가 있다. 이12개는 모든후속 선택쌍 포즈모델에 동일한 미일치로 남긴다. 원 RTMO 전체검출에서 정말관절이없었는지와 쌍선택기에서제외됐는지는 별도시험이다. 이결과를 RTMW 모델자체의 누락12개로 단정하지 않는다.", '',
        '소유권평가가능4장에서는 RTMW가 선수를 무시하면 '+str(geometry_owner_diagnostics['rtmw_selected']['owner_eligible_geometry_hits'])+'/10 위치를 맞췄지만 소유권까지맞춘것은3/10이다. 공간매칭한후상대슬롯에해당하는것은 '+str(geometry_owner_diagnostics['rtmw_selected']['spatial_match_assigned_other_owner'])+'개였다. 이차이는 선수-하체 연결 문제를 점검할 개발진단이며 모든좌표의 소유권오류율/IDSW는 아니다.','',
        '모호도 보류는 preNet64→47,CoAM64→41로출력후보를줄였고 이자료의일치개수는원raw와같았다. 하지만 미주석/가림관절의 실제위치를모르므로 줄인후보를 전부오탐이라고할수없고 precision/오경보율 향상을 계산하지 않는다. 후보 감소만으로 전체정확도개선이나 실제안전성 향상을 주장하지 않는다.','',
        '## 몸통 대응 민감도','',
        '| 몸통 허용거리 | RTMO 소유권+위치 /10 | RTMW /10 | preNet /10 | CoAM /10 |','|---|---:|---:|---:|---:|'])
    for limit,methods in summary['owner_anchor_sensitivity'].items():
        lines.append('| '+limit+'px | '+' | '.join(str(methods[m]['hits']) for m in ('rtmo_selected','rtmw_selected','prenet_raw','coam_raw'))+' |')
    lines.extend(['','40/60/80px는감도확인이고 가장좋은설정을고른후같은답지에최종성능으로보고하지않는다. 몸통proxy와사람이찍은몸통중심은완전히같은해부학점이아니므로 대응검사자체도근사다.','',
        '## 다음 판단','',
        '이번단계는훈련된새분류기가아니라 선수별무릎·발목owner/kind/위치의고정기준선이다. RTMW를현재자료의비교기준으로유지하고, 먼저현재쌍선택실패12개와상대다리귀속오류를별도로다룬다. 기존preNet/CoAM/약한학습을무조건더오래돌리는우선순위는낮다.','',
        '답지는그대로보존한다. 이후이자료로설정이나모델을학습·선택하면개발자료사용이라고기록하고 다른원본·선수/세션의평가자료를따로마련한다. 몸통이안보였다고사용자에게추측좌표를추가하게하지않는다. 현재정답슬롯은좌우/다리pairing/시간ID정보가없어무릎각·발목각·힐그립·탭·부상위험평가로확장하지않는다.','',
        '새모델호출0·학습0·AI라벨생성0. unit/regression 및C/D cache분석·12그림 byte재현을검증한다. 그림은검토자1기준모델대조이며독립전문가검증그림이아니다.'])
    text=('\n'.join(lines)+'\n').encode('utf-8');path=folder/'report.md'
    if path.exists() and path.read_bytes()!=text:raise ValueError('Frozen report differs')
    if not path.exists():path.write_bytes(text)
    write(folder/'receipt.json',dict(figures=comparison,report_sha256=sha(path),failure_diagnostics=geometry_owner_diagnostics,
          developer_visual_review_required=True,not_independent_test=True))
    print(dict(figures=len(comparison),failure_diagnostics=geometry_owner_diagnostics))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);report(p.parse_args().phase)
