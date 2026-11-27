"""Readable comparison figures, keeping original analysis immutable."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from heel_setup_geometry_probe_v1 import read, sha, write
from lower_candidate_review_report_v23 import overlay


def report(output):
    packet=read(output/'packet.json');analysis=read(output/'analysis.json');s=analysis['summary']
    if s['packet_sha256'] != sha(output/'packet.json'):
        raise ValueError('Report packet changed')
    rows={r['key']:r for r in packet['rows']};out=output/'report_readable';out.mkdir(exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',19)
    title=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',22)
    figures=[]
    for result in analysis['rows']:
        row=rows[result['key']];raw=Image.open(output/row['image']).convert('RGB')
        if sha(output/row['image']) != row['image_sha256']:
            raise ValueError('Report image changed')
        canvas=Image.new('RGB',(2460,600),'white');d=ImageDraw.Draw(canvas)
        d.text((20,10),f"보조 진단 {row['key']} · COCO 사람 주석 / 주짓수 성능 평가 아님",font=title,fill='#25332e')
        panels=[('사람 주석: 보이는 무릎·발목', [g for p in row['people'] for g in p['points'] if g['visibility']==2])]
        for method in ('rtmo','rtmw'):
            m=result['methods'][method];mapping=m['owner_mapping']['mapping'] or {}
            mapping={int(k):v for k,v in mapping.items()}
            points=[dict(p,owner=mapping.get(p['slot'])) for p in m['predictions']]
            score=m['scores']['visible_owner_10px']
            panels.append((f"{method.upper()}: 자동 검출 / 위치+귀속 {score['hits']}/{score['reference_points']}",points))
        for i,(name,points) in enumerate(panels):
            x=20+i*820;d.text((x,52),name,font=font,fill='#25332e');canvas.paste(overlay(raw,points),(x,88))
        d.text((20,553),'무=무릎 / 발=발목 · A/B는 이 사진의 주석 ID 대응이며 추적 ID가 아님 · 두 사람 검출 실패도 분모에 포함',font=font,fill='#485a51')
        path=out/(row['key']+'.png');canvas.save(path);figures.append(dict(file=path.name,sha256=sha(path)))
    a=s['all']['rtmo'];b=s['all']['rtmw']
    def fraction(r,key):
        v=r['scores'][key];return f"{v['hits']}/{v['reference_points']}"
    text=f'''# 사람 주석 기반 보조 진단 v25

## 이번 단계

사용자의 다음 단계 승인에 따라, 추가 수동 답지 작성 없이 기존 모델을 확인할 수 있는 공개 사람 주석을 확보했다. COCO 주석은 사람이 표시한 관절 기준이다. 기존 주짓수 답지 43개를 독립 정답으로 재평가하거나 자동으로 학습에 넣지 않았다.

원본 사진 8장을 고정 선택한 뒤 모델 실행 전 장면을 확인했다. 인쇄 광고 1장과 사진 합성 1장은 제외했다. 실제 비교는 6장이다. 겹침 층화는 사람 박스 IoU 기반이며 실제 밀착/가림 정답이 아니다. 주짓수 영상, 시간 추적, 힐훅 그립·탭·부상 예측 실험이 아니다.

## 결과

640×360 원본 전체 축소/패딩, 종류별 일대일 대응, 허용 오차 10픽셀 기준이다. 좌우 다리는 따로 채점하지 않았다. A/B는 사람이 표시한 상체 중심을 이용해 모델의 두 슬롯을 사진별로 대응시킨 진단용 표기이며 자동 실전 ID 유지 성능이 아니다.

| 항목 | RTMO | RTMW(자동 검출 박스) |
|---|---:|---:|
| 두 사람 모두 검출 | {a['two_person_pairs']}/6장 | {b['two_person_pairs']}/6장 |
| 보이는 관절 위치 일치 | {fraction(a,'visible_position_10px')} | {fraction(b,'visible_position_10px')} |
| 보이는 관절 위치+사람 귀속 일치 | {fraction(a,'visible_owner_10px')} | {fraction(b,'visible_owner_10px')} |
| 가렸지만 주석이 있는 관절 위치 일치 | {fraction(a,'occluded_annotated_position_10px')} | {fraction(b,'occluded_annotated_position_10px')} |
| 팔꿈치·손목 대리 음성 위치의 관절 오표시 | {a['proxy_negative_false_alarms']}/{a['proxy_negative_count']} | {b['proxy_negative_false_alarms']}/{b['proxy_negative_count']} |

한 장에서는 모델이 사람을 한 명만 찾았다. 이 장의 관절도 분모에 남겼으며 두 명으로 억지 선택하지 않았다. RTMW의 1개 차이는 이 작은 개발 표본의 관측일 뿐, 통계적 우월성이나 새 모델 학습 개선을 증명하지 않는다. 일반 장면 진단을 주짓수 인식률로 바꿔 보고하지 않는다.

## 답지 부담을 줄이는 방식

주석에서 보이는 팔꿈치/손목을 찾고, 두 사람의 무릎·발목 8개가 모두 보이며 해당 점이 모든 하체 관절과 40픽셀 넘게 떨어졌을 때만 대리 음성 예시를 만들었다. 선택 사진 전체는 19개, 원본 장면 제외 후 진단 표본은 16개다. 이는 사람이 직접 판정한 비관절 정답도, 전체 오탐률도 아니다. 미표시·가린 위치나 사용자가 보류한 9개를 비관절로 변환하지 않았다.

COCO val2017 사진과 대리 음성은 **진단 전용 / optimizer 승인 False**다. 현재 BJJ 검토 자료도 기존 승인 조건을 그대로 유지한다. 다음 보조 학습에는 별도 COCO train 원본과 독립된 그룹 구성이 필요하고, COCO 보조 학습만으로 주짓수 성능 향상을 주장할 수 없다. BJJ 영역에 대한 별도 평가가 필요하다.

## 재현과 제한

공식 252,907,541바이트 주석 ZIP 전체 대신 HTTP 범위 요청으로 9,516,513바이트만 읽어 주석 두 파일을 추출했다. ZIP CRC와 파일 SHA256을 보관했다. 공식 주석의 사진 주소, Flickr 출처, CC BY/CC BY-SA 2.0 라이선스 신호를 기록했다. 제공자 메타데이터가 개별 권리 관계를 보증하지 않으며, 외부 발표·사진 재배포 전 사진작가 표시와 개별 권리 확인이 필요하다. 공식 HTTP 배포를 이용했고 TLS 검증을 끄지 않았다.

기존 RTMO/RTMW의 COCO/body7 사전학습 중복 가능성 때문에 **독립 최종 시험이 아니다**. 원래 선택 목표 6+6장은 조건 만족 겹침 사진이 2장뿐이라, 모델 실행 전에 조건은 유지하고 최대 6장씩의 작은 진단으로 바꿨다. 원본 확인 후 1겹침/5분리 사진이 남았으므로 밀착 일반화 결론은 낼 수 없다. 가림 주석은 단 3개이므로 가림 해결을 증명하지 않는다.

실제 신규 RTMO 호출 6회, RTMW 사람 크롭 10회, 학습 업데이트 0회. 기존 모델·사용자 답지·이전 실험은 수정하지 않았다. 캐시를 재사용해 같은 분석과 그림을 재생성할 수 있도록 실행 계획·주석·이미지·코드 해시를 보관했다.

## 다음 단계

기존 RTMW를 기본 후보로 유지한다. 다음 사용자 승인 시 별도 학습용 사람 주석으로 무릎/발목/다른 부위의 보조 분류기를 준비하고, BJJ 개발 답지와 진단 표본은 분리한다. 실제 성능 향상은 학습 전·후 및 무학습 대조를 같은 분모에서 비교한 뒤 판단한다. 이번 단계에서는 새 검토 작업을 요청하지 않는다.

## 근거

- [COCO 공식 주석 형식](https://cocodataset.org/#format-data): v=0 미주석, v=1 가려졌지만 주석 있음, v=2 보이는 관절.
- [COCO 다운로드](https://cocodataset.org/#download), [이용 조건](https://cocodataset.org/#termsofuse): 주석과 사진의 권리를 구별.
- [RTMO 논문](https://arxiv.org/abs/2312.07526), [RTMW 논문](https://arxiv.org/abs/2407.08634): 강한 기존 모델 활용, 본 단계에서 새 논문 모델을 재현했다고 주장하지 않음.
- [ViCoS 주짓수 자료](https://www2.vicos.si/resources/jiujitsu/): 주짓수 관절 좌표는 자동 추정값이고 정확성을 보증하지 않아 사람 관절 정답으로 대체하지 않음.
- [Hi4D 공식 자료](https://yifeiyin04.github.io/Hi4D/), [OCHuman 공식 저장소](https://github.com/liruilong940607/OCHumanApi): 접근 신청이 필요한 자료는 계정/승인 없이 내려받지 않음.
'''
    path=out/'report.md'
    if path.exists() and path.read_text(encoding='utf-8')!=text:raise ValueError('Readable report changed')
    if not path.exists():path.write_text(text,encoding='utf-8')
    write(out/'receipt.json',dict(analysis_sha256=sha(output/'analysis.json'),figures=figures,
        report_sha256=sha(path),renderer_sha256=sha(Path(__file__)), human_answers_changed=False,
        model_improvement_proven=False,training_steps=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    report(p.parse_args().output)
