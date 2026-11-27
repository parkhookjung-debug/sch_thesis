"""Show accepted AI drafts and exclusions, not an independent accuracy benchmark."""
import argparse
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from heel_setup_geometry_probe_v1 import read,sha,write

COLORS={'A':'#de9800','B':'#00a2bd','unknown':'#b6b6b6',None:'#dc6464'}
NAMES={'knee':'무릎','ankle':'발목','uncertain':'제외','nonjoint':'비관절'}


def overlay(raw,points,scale=1.25):
    image=raw.resize((800,450));draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',16)
    boxes=[]
    for i,p in enumerate(points,1):
        x,y=(v*scale for v in p['xy']);color=COLORS.get(p.get('owner'),'#b6b6b6')
        if p['kind']=='uncertain':color='#d55757'
        draw.ellipse((x-5,y-5,x+5,y+5),fill=color,outline='white',width=2)
        owner=p.get('owner') if p.get('owner') in ('A','B') else '?'
        kind={'knee':'무','ankle':'발','uncertain':'제외','nonjoint':'비관절'}[p['kind']]
        text=f"{i} {owner} {kind}";box=draw.textbbox((0,0),text,font=font)
        w,h=box[2]-box[0]+10,25
        placements=[(10,-25),(10,6),(-w-10,-25),(-w-10,6)]
        placements += [(dx,dy) for radius in (35,60,85,110,140) for dx,dy in
                       ((radius,-radius),(-radius-w,-radius),(radius,radius),(-radius-w,radius),
                        (0,-radius),(0,radius),(radius,0),(-radius-w,0))]
        for dx,dy in placements:
            lx,ly=max(1,min(799-w,x+dx)),max(1,min(449-h,y+dy))
            if not any(lx<b[0]+b[2]+3 and lx+w+3>b[0] and ly<b[1]+b[3]+3 and ly+h+3>b[1] for b in boxes):break
        boxes.append((lx,ly,w,h));draw.line((x,y,lx+w/2,ly+h/2),fill=color,width=1)
        draw.rectangle((lx,ly,lx+w,ly+h),fill='#182521');draw.text((lx+5,ly),text,font=font,fill='white')
    return image


def report(phase,packet_path):
    snap=read(phase/'snapshot.json');packet=snap['packet'];audit=read(phase/'analysis.json');s=audit['summary']
    out=phase/'report_readable';out.mkdir(exist_ok=True);font=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',19)
    bold=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',22);figures=[]
    for index,f in enumerate(packet['frames'],1):
        path=packet_path/'frames'/(f['key']+'.png')
        if sha(path)!=f['image_sha256']:raise ValueError('Report raw image changed')
        raw=Image.open(path).convert('RGB');r=next(ff for ff in audit['frames'] if ff['key']==f['key'])
        canvas=Image.new('RGB',(1640,590),'#ffffff');d=ImageDraw.Draw(canvas)
        d.text((20,12),f'{index}번 화면 · {f["source_time_s"]:.3f}초 · 모델 보조 검토 / 독립 성능 평가 아님',font=bold,fill='#202a26')
        d.text((20,51),'원래 AI 초안 · 무=무릎 / 발=발목 / ?=소유권 불명',font=font,fill='#202a26');d.text((840,51),'사람 수용 및 제외 결과',font=font,fill='#202a26')
        canvas.paste(overlay(raw,[p['auto_draft'] for p in f['proposals']]),(20,85))
        canvas.paste(overlay(raw,r['labels']),(840,85))
        footer=(f'관절 표시 {r["positive"]}개 · ' + ('품질 경고: 두 선수의 관절 개수 한도 / 중복 후보 확인 필요' if r['warnings'] else '자동 품질 경고 없음: 정답 정확성을 보증하지 않음'))
        d.text((20,548),footer,font=font,fill='#a74628' if r['warnings'] else '#315643')
        target=out/f'{index:02d}_{f["key"]}.png';canvas.save(target);figures.append(dict(file=target.name,sha256=sha(target)))
    text=f'''# 검토 완료 결과 v23

검토자1의 제출 리비전 `{snap['revision']}`을 고정했다. 원본 사람 판정과 AI 좌표는 수정하지 않았다. 이 자료는 AI 표시를 보고 확인한 단일 검토 결과이며 맹검·전문가 합의·독립 최종 평가가 아니다.

## 저장 내용

- 화면 6장, 원본 영상 1편, 판정 52개.
- 무릎 26개, 발목 21개, 제외/보류 5개.
- 관절 47개 중 A/B 확인 36개, 소유권 불명 11개.
- 남은 관절 47개는 AI 제안의 종류·소유권·좌표와 모두 동일하다. 관절 위치/종류/소유권 수정 0, 수동 추가 0. 제외 5개는 별도 기록이다.
- 명시적 비관절 정답 0. 제외를 비관절로 바꾸거나, 이동 전 위치·가린 위치를 음성으로 만들지 않았다.

## 품질 점검

**3번 화면(220초)**에 두 선수인데 무릎 표시 6개와 발목 표시 4개, 총 관절 표시 10개가 남아 있다. 한 화면에서 두 선수의 무릎은 최대 4개이므로 중복 또는 잘못된 관절 종류가 포함됐을 가능성을 확인해야 한다. 어느 점이 잘못됐는지 자동 판정하거나 특정 점을 삭제하지 않았다.

3번의 관절 표시 10개는 임시 학습 준비 목록에서 프레임 단위로 분리 보관했다. 나머지 5장의 37개를 경고 없는 준비 후보로 저장했다. 이 중 소유권 확인은 33개다. 경고가 없다고 실제 정답이 보증되는 것은 아니며, 이 부분집합을 골라 성능 분모를 높이는 데 사용하지 않는다.

## 학습과 평가

47개를 수용했다는 사실은 AI의 관절 인식 정확도나 100% 성능이 아니다. 대부분의 위치·종류가 AI 원본과 같으므로 같은 답지로 AI를 평가하면 자기 일치가 된다. 이번 단계에서 그런 점수나 학습 전후 개선률을 계산하지 않았다.

즉시 새 학습을 시작하지 않았다. 이유는 중복 경고, 비관절 표본 0, 원본 한 편뿐인 점, 수정 대상 신호 부족, 아직 확인되지 않은 원본 학습 재사용 권한과 optimizer 승인이다. `optimizer_approved=False`를 유지했다. 권한이나 보류 조건을 자동으로 승인하지 않았다.

다음 확인은 3번 화면만 대상으로 한다. 겹쳐 찍힌 동일 관절이나 손/팔 등의 잘못된 표시가 있으면 실제 관절 중심으로 옮기거나 종류를 바꾼다. 위치를 모르거나 중복 점을 남길 필요가 없으면 제외한다. 해당 위치가 분명히 무릎·발목이 아니라고 확인한 경우에만 비관절로 표시한다. 다른 화면을 처음부터 다시 작성할 필요는 없다.

## 산출물

`human_export.json`: 제출한 관절 47개와 AI 원본·수용 출처. `snapshot.json`: 제출 순간의 패킷·리뷰. `analysis.json`: 개수·소유권·품질 경고. `candidate_export.json`: 경고 없는 준비 후보 37개, optimizer 승인 False. `report_readable/*.png`: AI 원본과 사람이 수용·제외한 결과 6장 비교. 처음 만든 밀집 표시는 `report/`에 보존하고 표시 배치만 개선했다.

신규 영상 0, 모델 추론 0, 학습 업데이트 0, 실제 사람 답지 변경 0. 새로운 과신전/힐그립/탭 또는 임상 부상 예측 결과 없음. 처음 내보내기는 출력 폴더가 없어 실패했고 파일을 생성하지 않았으며, 폴더를 만든 뒤 같은 리비전을 정상 추출했다.
'''
    report_path=out/'report.md'
    if report_path.exists() and report_path.read_text(encoding='utf-8')!=text:raise ValueError('Existing report differs')
    if not report_path.exists():report_path.write_text(text,encoding='utf-8')
    write(out/'receipt.json',dict(figures=figures,report_sha256=sha(report_path),independent_accuracy=None,
        human_revision=snap['revision'],model_calls=0,training_steps=0,answers_changed=False))
    print(dict(figures=len(figures),quarantined=s['quarantine_frames'],training_steps=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);p.add_argument('--packet',type=Path,required=True)
    a=p.parse_args();report(a.phase,a.packet)
