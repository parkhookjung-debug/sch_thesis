"""Distinguish surviving pixel queries from correct athlete-owned joint labels."""
import argparse
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from PIL import Image,ImageDraw
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_condition_report_v13 import save_image
from lower_owner_reassociate_report_v18 import predictions
from lower_owner_report_v16 import COLORS
from lower_owner_temporal_prepare_v19 import image
from lower_owner_temporal_v19 import METHODS

LABELS=dict(input_slot='기존 입력슬롯',lk_motion='LK 움직임 / 모호하면 기존 유지',
    lk_rgb='LK + RGB외형 / 모호하면 기존 유지',cotracker_rgb='CoTracker3 + RGB외형 / 기존 유지',
    cotracker_selective='CoTracker3 + RGB외형 / 모호하면 보류')


def seed_panel(rgb,queries):
    out=rgb.copy()
    for q in queries:
        if q['start']!=0 or q['kind']=='upper':continue
        xy=tuple(np.rint(q['xy']).astype(int));color=(255,95,180) if q['slot']==0 else (95,230,100)
        cv2.circle(out,xy,4,color,-1)
    return out


def track_panel(rgb,t,r,row,mapping):
    out=rgb.copy();count=0
    if r['cotracker'] is None:return out,count
    bridges={b['group']:b['mapping'] for b in row['proposals']['cotracker_rgb']['bridges']}
    for q,xy,valid in zip(t['queries'],r['cotracker']['xy'],r['cotracker']['valid']):
        if not valid or q['kind']=='upper':continue
        bridge=bridges.get(q['group']);slot=bridge[q['slot']] if bridge else None
        owner=(mapping or {}).get(slot,'?');color=COLORS[owner]
        cv2.circle(out,tuple(np.rint(xy).astype(int)),3,color,-1);count+=1
    return out,count


def report(strict,raw,output):
    summaries={'agreement':read(strict/'analysis/summary.json'),'raw':read(raw/'analysis/summary.json')}
    plan=read(raw/'plan.json');rows=read(raw/'analysis/frames.json');output.mkdir(parents=True,exist_ok=True);figures=[]
    for row in rows:
        if not row['reference']['owner_reference_eligible']:continue
        key=row['frame']['key'];t=next(t for t in plan['tasks'] if t['frame']['key']==key)
        if sha(Path(row['image']))!=row['frame']['image_sha256']:raise ValueError('Current image changed')
        rgb=cv2.cvtColor(image(Path(row['image'])),cv2.COLOR_BGR2RGB)
        old=cv2.cvtColor(image(Path(t['prefix'][0]['path'])),cv2.COLOR_BGR2RGB)
        mapping={int(k):v for k,v in row['fixed_input_owner_mapping'].items()} if row['fixed_input_owner_mapping'] else None
        track=read(raw/'tracks'/(key+'.json'));pixel,count=track_panel(rgb,t,track,row,mapping)
        panels=[predictions(rgb,row['reference']['points'],None,gt=True),seed_panel(old,t['queries']),
                predictions(rgb,row['methods']['input_slot']['predictions'],mapping),pixel,
                predictions(rgb,row['methods']['lk_rgb']['predictions'],mapping),
                predictions(rgb,row['methods']['cotracker_selective']['predictions'],mapping)]
        titles=['Reviewer 1: visible knee/ankle reference','Oldest prefix: raw model seeds, NOT verified joints',
                'Current input-slot baseline',f'Current CoTracker surviving pixels: {count} repeated queries',
                'Current LK + RGB, baseline on ambiguity','Current CoTracker + RGB, unknown on ambiguity']
        sheet=Image.new('RGB',(1280,1270),'white');d=ImageDraw.Draw(sheet)
        for i,(panel,title) in enumerate(zip(panels,titles)):
            x,y=(i%2)*640,(i//2)*415;d.text((x+8,y+7),title,fill='black')
            note='Pink/green=input seed slots s0/s1, not human A/B.' if i==1 else 'Yellow=A, cyan=B, gray=unknown. Pixel tracks are not anatomy labels.'
            d.text((x+8,y+25),note,fill='black');sheet.paste(Image.fromarray(panel),(x,y+47))
        d.text((8,1251),key+' | Same current coordinates/80 candidates. Past-only <=1s prefix; no injury prediction.',fill='black')
        name=key+'.png';save_image(output/name,sheet);figures.append(dict(file=name,sha256=sha(output/name)))
    total=lambda s,k:sum(c[k] for c in s['coverage'])
    lines=['# RGB 외형·시간적 하체 소유권 연결 v19','',
        '## 결론','',
        '**공식 CoTracker3를 실제 로컬 GPU에서 실행했지만, 이번 고정 개발 답지의 선수 소유권 일치는3/10으로 그대로다.** 추적 패치 수 증가를 관절 인식 정확도 개선으로 보고하지 않는다. 새 정책을 기본 분석이나 부상 경고에 적용하지 않았다.','',
        '## 연구 조건','',
        'v17과 같은12장/26개 visible하체점, 소유권4장10점, 현재 후보80개를 그대로 유지했다. 검토자1 단독 잠정 개발 답지이며 새 전문가 합의·새 영상·독립 평가·학습은 없다. 모든 방법에서 현재 관절 좌표/종류/raw response/순서를 정확히 보존하고 선수를 무시한10px 위치 일치19/26을 확인했다.','',
        '현재 영상 시점 이전의 최대1초에서 마지막3개의 자동 선택쌍을 시작점 후보로 삼았다. 동일 case의 RGB index/PTS/hash를 확인하고 현재 시점 이후 프레임을 제외했다. 숨은 몸통/가려진 관절을 답지나 추적 시작점으로 생성하지 않았다. 각 이전 입력슬롯은 현재 RTMO 상체 anchor와 모델끼리 대응시킨 가설이며 기존 물리ID를 병합하지 않는다.','',
        '## 구현','',
        '첫 대조는 같은 이전 입력슬롯의 RTMO/RTMW 하체 좌표12px 이내·response0.3 이상·상대 같은 종류 여유8px일 때만 시작점을 만든다. 두 모델의 합의는 정답 보장이 아니다. 실제 하체 시작점이 부족함을 추적 출력에서 확인한 뒤, 사람답지 채점 전에 원 RTMW의 유한·영상 내 positive-response 점을 모두 사용하는 별도 시작점 대조를 고정했다. 이는 개발 과정의 추가 ablation이지 공개 사전등록이 아니다.','',
        '두 대조의 시간구간/현재 후보/추적 및 연결 기준은 같다. 시작점의13x13 BGR패치를 HSV12x4x4 정규화 sqrt-histogram으로 보존했다. 피부·배경·의복의 실제 분할이 아니며 팔과 다리를 구분하는 semantic encoder도 아니다. RGB외형을 쓰는 방법은 현재 후보와 시작 패치의 Hellinger 거리≤0.35를 요구한다.','',
        'LK는 OpenCV21px/3단 pyramid/30iteration, patch오차≤20·왕복≤1.5px. CoTracker3는 공식 scaled_offline 체크포인트를 그대로 사용한 FP32 prefix 추론으로, forward와 prefix를 뒤집은 return을 각각1번 실행했다. visibility>0.9, confidence≥0.6, 시작시점 return거리≤1.5px를 요구한다. visibility/confidence는 해부학적 가시성이나 소유권 확률이 아니다.','',
        '최대32 RGB프레임/48 query로 제한했다. prefix 내 native간격>0.15초 또는 평균gray차이>40이면 보류한다. gray변화는 검증된 컷 정답이 아니다. 현재 target은 모든 query시점보다 뒤이므로 predictor의 query프레임 좌표/가시성 덮어쓰기를 정확도에 포함하지 않았다. support grid도 사용자 관절/query수에 포함하지 않았다.','',
        '이동한 상체는 v18의 고정 anchor규칙으로 현재 두 입력슬롯에 대응시킨다. 하체 후보는 같은 종류의 과거 패치가 양쪽 선수 슬롯에 있어야 연결을 제안한다. 현재 후보와 이동점≤12px, 비용 상대여유≥0.25가 필요하다. RGB비용은 distance/12 + 0.5*appearance/0.35, 움직임 대조는 distance/12만 사용한다. 한 선수·종류에2개를 넘는 연결은 fallback군에서 해당종류 전체를 기존슬롯으로 복원하고 selective군에서는 충돌슬롯을 보류한다.','',
        '이동된 점을 현재 관절 측정값으로 채우지 않고 소유권 제안에만 사용한다. 포즈쌍 없는4장 보조16점은 unknown 그대로다. 좌우·같은 다리 pairing·연속 물리ID·관절각·ROM·탭·그립·임상위험은 검증하지 않는다. Offline 모델에 과거 prefix만 준 것이며 공식 online 모델 실행이나 실시간 FPS 측정은 아니다.','',
        '## 같은 답지의 결과','',
        '| 시작점 | 방법 | 위치10px /26 | 소유권10px /10 | 소유권20px /10 | 재귀속 | 소유권 보류 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for cohort,s in summaries.items():
        for m in METHODS:
            v=s['methods'][m];lines.append(f"| {'두 모델 합의' if cohort=='agreement' else '원 RTMW'} | {LABELS[m]} | {v['geometry_hits_10px']} | {v['owner_hits_10px']} | {v['owner_hits_20px']} | {v['reassigned']} | {v['withheld']} |")
    lines.extend(['','입력슬롯을 실제로 바꾼 점은 두 대조 모두0개다. fallback 방법은 기존3/10을 유지했을 뿐 새 성공이 아니다. CoTracker선택적 보류는 합의시작점0/10, 원후보1/10으로 기존보다 낮았다. 보류점도 현재 위치 후보로 남아 위치 일치는 유지된다. 보이지않는/미확정 정답 때문에 전체precision·오탐율은 산출하지 않았다.','',
        '## 실패 단계 분해','',
        '| 시작점 | 과거 하체 query | LK왕복검사 생존 | CoTracker왕복검사 생존 | CoTracker모델 calls | LK calls |',
        '|---|---:|---:|---:|---:|---:|'])
    for c,s in summaries.items():lines.append(f"| {c} | {total(s,'lower_queries')} | {total(s,'lk_surviving_lower')} | {total(s,'cotracker_surviving_lower')} | {s['original_model_calls']} | {s['original_lk_calls']} |")
    lines.extend(['','query는 프레임마다 반복되는 동일 패치를 포함한다. 독립 관절수·피험자수·정답수·recall로 해석하지 않는다. 원 RTMW시작점152개 중 LK97/CoTracker104개가 왕복검사를 통과했지만 이는 추적 검사 결과다. 정답이 없는 query를 모두 맞았다고 채점하지 않았다.','',
        '| 원후보 평가 프레임 | 현재 CoTracker 하체생존 | 상체대응 후 사용가능 | 현재소유권 제안 | 기존 소유권일치 | 선택적 소유권일치 |','|---|---:|---:|---:|---:|---:|'])
    for row in rows:
        if not row['reference']['owner_reference_eligible']:continue
        c=next(c for c in summaries['raw']['coverage'] if c['frame']==row['frame']['key'])
        lines.append(f"| {row['frame']['key']} | {c['cotracker_surviving_lower']} | {c['usable_queries'].get('cotracker_rgb',0)} | {c['supported_current_points'].get('cotracker_rgb',0)} | {row['methods']['input_slot']['owner']['hits']} | {row['methods']['cotracker_selective']['owner']['hits']} |")
    lines.extend(['','case03의2장에서는 하체 패치 일부가 살아도 양쪽 상체 anchor 대응을 만들지 못해 소유권 연결에 쓰지 못했다. case04에서는8개·20개의 이동 하체query가 대응 후 남았으나 현재2개·5개 소유권 제안은 모두 기존 슬롯을 지지했다. 원후보시작점은 많이 추적할 수 있지만 시작 관절의 의미/소유권이 맞다는 보장은 없다.','',
        '**이번 결과의 병목 후보는 상체 대응 실패와 잘못된 시작 관절의 의미다.** 인과적으로 어느 하나만 원인이라고 증명한 실험은 아니며 모든 시간적 방법이 불가능하다는 결과도 아니다. 상체 대응문턱을 이10개 답지에 맞춰 낮추거나 틀린 query를 GT좌표로 교체해서 개선이라고 보고하지 않았다.','',
        '## 문헌과 다음 결정','',
        '[CoTracker3, ICCV2025](https://openaccess.thecvf.com/content/ICCV2025/html/Karaev_CoTracker3_Simpler_and_Better_Point_Tracking_by_Pseudo-Labelling_Real_Videos_ICCV_2025_paper.html)와 [공식 구현](https://github.com/facebookresearch/co-tracker)은 영상의 픽셀 점 추적 모델이다. 본 실험은 기존 공개 모델의 추론만 이용했으며 논문의 pseudo-label 학습이나 TAP-Vid 성능을 BJJ 선수 소유권 성능으로 옮기지 않는다. [OpenCV LK](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)는 그에 대한 기존 비학습 추적 대조다.','',
        '소유권 개선 없이 더 많은 패치를 추적하는 방향만 반복하지 않는다. 다음 개발은 관절 위치/의미와 선수 소유권을 분리한 작은 감독자료 및 소유권 표현을 먼저 마련하는 것이 타당하다. 현재 답지를 학습에 쓰면 개발학습으로 명시하고 다른 원본·선수/세션의 holdout을 별도로 확보해야 한다. 이번 답지를 그대로 학습한 뒤 같은 답지 점수를 최종 논문 성능이라고 쓰지 않는다.','',
        '## 실행·검증','',
        '본 실험 실제 CoTrackerforward14+16=30calls, LK144+152=296calls, RTMO/RTMW신규0, optimizer0, 영상추가0, human수정0. CoTracker modelSHA2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834 / vendorcommit82e02e8029753ad4ef13cf06be7f4fc5facdda4d. 환경·모델입력은 각runtime.json에 기록했다. model/vendor/캐시/프레임과humanheads를hash로 보호했다.','',
        '원본 유튜브 영상의 새 학습·재배포 권한은 확보한 것으로 간주하지 않으며 로컬 개발 추론 자료만 재사용했다. 검증기록과 그림은 기존 답지 및 모델 출력 비교이고 독립 전문가 추가 검증이 아니다. 새 운영모델 승격/부상경고는0이다.'])
    p=output/'report.md';text=('\n'.join(lines)+'\n').encode('utf-8')
    if p.exists() and p.read_bytes()!=text:raise ValueError('Frozen report changed')
    if not p.exists():p.write_bytes(text)
    write(output/'receipt.json',dict(figures=figures,report_sha256=sha(p),code_sha256=sha(Path(__file__)),
        strict_summary_sha256=sha(strict/'analysis/summary.json'),raw_summary_sha256=sha(raw/'analysis/summary.json')))
    print(dict(figures=len(figures),owner_improvement=False,actual_model_calls=30,report=str(p)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--strict',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();report(a.strict,a.raw,a.output)
