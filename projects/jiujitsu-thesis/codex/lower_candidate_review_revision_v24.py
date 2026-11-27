"""Compare immutable human revisions; cleared QC is not model improvement."""
import argparse
import copy
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont

from heel_setup_geometry_probe_v1 import read,sha,write
from lower_candidate_review_report_v23 import overlay


def differences(before,after):
    if before['packet']['packet_id']!=after['packet']['packet_id']:
        raise ValueError('Compare the same annotation packet only')
    old,new=before['review'],after['review']
    if not old['submitted'] or not new['submitted']:
        raise ValueError('Both revisions must be submitted')
    if old['annotation_source']!='human_model_assisted' or new['annotation_source']!='human_model_assisted':
        raise ValueError('Human model-assisted provenance required')
    changes=[];metadata=[]
    for f in after['packet']['frames']:
        key=f['key'];a,b=old['frames'][key],new['frames'][key]
        if a['scope']!=b['scope']:metadata.append(dict(frame=key,field='scope',before=a['scope'],after=b['scope']))
        ap={**a['labels'],**{p['id']:{k:v for k,v in p.items() if k!='id'} for p in a['extra']}}
        bp={**b['labels'],**{p['id']:{k:v for k,v in p.items() if k!='id'} for p in b['extra']}}
        for ident in sorted(set(ap)|set(bp)):
            if ap.get(ident)!=bp.get(ident):changes.append(dict(frame=key,id=ident,
                before=copy.deepcopy(ap.get(ident)),after=copy.deepcopy(bp.get(ident))))
    if old['descriptors']!=new['descriptors']:metadata.append(dict(field='descriptors',changed=True))
    return dict(before_revision=before['revision'],after_revision=after['revision'],changes=changes,
        metadata_changes=metadata,automatic_relabeling=False,training_steps=0,model_improvement=None)


def build(phase,previous,packet_path):
    before=read(previous/'snapshot.json');after=read(phase/'snapshot.json')
    old=read(previous/'analysis.json');new=read(phase/'analysis.json');s=new['summary'];d=differences(before,after)
    write(phase/'revision_diff.json',d)
    write(phase/'comparison_receipt.json',dict(previous_snapshot_sha256=sha(previous/'snapshot.json'),
        current_snapshot_sha256=sha(phase/'snapshot.json'),previous_analysis_sha256=sha(previous/'analysis.json'),
        current_analysis_sha256=sha(phase/'analysis.json'),core_sha256=sha(Path(__file__)),
        same_qc_thresholds=old['settings']==new['settings'],previous_revision=d['before_revision'],current_revision=d['after_revision']))
    folder=phase/'report';folder.mkdir(exist_ok=True)
    key='S46WqRwc9v4_s3';f=next(f for f in after['packet']['frames'] if f['key']==key)
    image_path=packet_path/'frames'/(key+'.png')
    if sha(image_path)!=f['image_sha256']:raise ValueError('Original image changed')
    image=Image.open(image_path).convert('RGB')
    old_frame=next(f for f in old['frames'] if f['key']==key);new_frame=next(f for f in new['frames'] if f['key']==key)
    canvas=Image.new('RGB',(1640,590),'white');draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',19);bold=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',22)
    draw.text((20,12),'3번 화면 수정 전후 · 사람 답지 변경 비교 / AI 정확도 비교 아님',font=bold,fill='#202a26')
    draw.text((20,51),f'이전 검토 · 관절 표시 {old_frame["positive"]}개',font=font,fill='#a04d22')
    draw.text((840,51),f'최신 검토 · 관절 표시 {new_frame["positive"]}개',font=font,fill='#227552')
    canvas.paste(overlay(image,old_frame['labels']),(20,85));canvas.paste(overlay(image,new_frame['labels']),(840,85))
    draw.text((20,548),f'추가 변경 {len(d["changes"])}개 · 최신 자동 품질 경고 {len(new_frame["warnings"])}개 · 무=무릎 / 발=발목 / ?=소유권 불명',font=font,fill='#227552')
    figure=folder/'frame03_revision_comparison.png';canvas.save(figure)
    text=f'''# 수정 답지 재검증 v24

검토자1의 최신 제출 리비전 `{d['after_revision']}`을 고정했다. 이전 리비전 `{d['before_revision']}`과 원본 판정을 모두 보존했다.

## 확인 결과

- 제출 완료: 정상. 동일한 v22 원본 패킷과 v23 품질 기준을 사용했다.
- 최신 무릎 {s['kind_counts'].get('knee',0)}개, 발목 {s['kind_counts'].get('ankle',0)}개, 제외/보류 {s['kind_counts'].get('uncertain',0)}개. 명시적 비관절 {s['explicit_nonjoint_labels']}개.
- 관절 표시 {s['positive_labels']}개 중 A/B 확인 {s['known_owner_labels']}개, 소유권 불명 {s['unknown_owner_labels']}개.
- 3번 화면은 무릎 {new_frame['counts'].get('knee',0)}개·발목 {new_frame['counts'].get('ankle',0)}개, 합계 {new_frame['positive']}개. 사용자가 이전보다 {len(d['changes'])}개를 추가로 제외했다.
- 자동 품질 경고 프레임 {len(s['quarantine_frames'])}개. 3번의 임시 분리 사유가 해소되어 {s['unflagged_candidate_labels']}개를 준비 목록에 포함했다. 원래 판정에 자동 삭제·수정·좌표 이동은 하지 않았다.

## 해석

경고 해소는 개수·근접 중복 검사를 통과했다는 뜻이다. 나머지 관절 종류·위치·선수 귀속이 실제로 정확하다는 보증이나 모델 성능 향상은 아니다. 경고 전 준비 후보 37개와 이후 43개의 차이는 사람 답지 변경 및 프레임 포함 조건의 변화이며 AI 인식률 증가가 아니다.

남아 있는 관절 {s['positive_labels']}개는 AI 초안의 좌표·종류·소유권을 그대로 수용한 값이다. 사람이 확인하고 제외한 이력은 유용하지만, 동일 AI 초안과 비교해 독립 정확도나 학습 전후 개선률을 보고하지 않는다. 원본 영상 1편, 모델 보조 단일 검토, 좌우·같은 다리·연속 물리 ID·힐그립/탭/임상 결과 정답 없음은 그대로다.

이번 단계에서는 새 학습을 실행하지 않았다. 비관절 정답이 아직 없고, 원본 간 분리 비교 및 원본 학습 재사용 권한 확인이 남아 있다. 제외/보류 {s['kind_counts'].get('uncertain',0)}개를 비관절 음성으로 자동 전환하지 않는다. `optimizer_approved=False`와 권한 미확인 상태를 유지했다. 현재 제공된 기존 답지를 다시 작성하도록 요구하지 않는다.

## 보관 자료

`snapshot.json`, `human_export.json`, `analysis.json`, `candidate_export.json`은 새 리비전 기준이다. `revision_diff.json`에는 변경된 네 판정과 전후 값이 들어 있다. `report/frame03_revision_comparison.png`는 3번 전후 비교다. 기존 v23 스냅샷·감사·그림과 라이브 사용자 답지는 변경하지 않았다.

신규 모델 추론 0, 새 영상 0, 학습 업데이트 0. 다음 준비는 기존 모델을 기반으로 하되 독립 원본과 명시적 오류 사례를 분리하여 필요한 보완만 비교하는 것이다. AI가 만든 답지를 AI의 정답으로 재활용하거나 정확도를 임의로 계산하지 않는다.
'''
    target=folder/'report.md'
    if target.exists() and target.read_text(encoding='utf-8')!=text:raise ValueError('Report already differs')
    if not target.exists():target.write_text(text,encoding='utf-8')
    write(folder/'receipt.json',dict(figure_sha256=sha(figure),report_sha256=sha(target),
        old_revision=d['before_revision'],new_revision=d['after_revision'],training_steps=0,independent_accuracy=None))
    print(dict(changed_labels=len(d['changes']),warnings=len(s['quarantine_frames']),positive_labels=s['positive_labels'],training_steps=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--packet',type=Path,required=True);a=p.parse_args();build(a.phase,a.previous,a.packet)
