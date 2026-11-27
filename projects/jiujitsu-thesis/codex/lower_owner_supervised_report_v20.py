"""Report conditional classification, automatic ownership, and zero-update control."""
import argparse
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_condition_report_v13 import save_image
from lower_owner_reassociate_report_v18 import predictions


def report(phase):
    summary=read(phase/'analysis/summary.json');control=read(phase/'zero_update_control/same_runtime/summary.json')
    rows=read(phase/'analysis/frames.json');initial={r['frame']['key']:r for r in read(phase/'zero_update_control/same_runtime/frames.json')}
    plan=read(phase/'plan.json');folder=phase/'report';folder.mkdir(exist_ok=True);figures=[]
    for r in rows:
        if sha(Path(r['image']))!=r['frame']['image_sha256']:raise ValueError('Raw frame changed')
        with Image.open(r['image']) as img:rgb=np.array(img.convert('RGB'))
        mapping={int(k):v for k,v in r['fixed_input_owner_mapping'].items()}
        panels=[predictions(rgb,r['reference']['points'],None,gt=True),rgb.copy()]
        titles=['Reviewer 1: visible reference','Original RGB: same detector crop/coordinates']
        for label,model in [('Input slot baseline',r['methods']['input_slot']),('Untrained local + same capacity',initial[r['frame']['key']]['methods']['local']),
                            ('Trained local, source held out',r['methods']['local']),('Trained upper route, source held out',r['methods']['upper_route'])]:
            panels.append(predictions(rgb,model['predictions'],mapping));titles.append(label+f" | hits {model['owner']['hits']}/{len(r['reference']['points'])}")
        sheet=Image.new('RGB',(1280,1270),'white');d=ImageDraw.Draw(sheet)
        for i,(img,title) in enumerate(zip(panels,titles)):
            x,y=(i%2)*640,(i//2)*415;d.text((x+8,y+7),title,fill='black')
            d.text((x+8,y+25),'Yellow=A, cyan=B; K=knee, N=ankle. Ownership hypotheses, not verified IDs.',fill='black')
            sheet.paste(Image.fromarray(img),(x,y+47))
        d.text((8,1251),r['frame']['key']+' | Same current positions/kinds. Reused development media; no clinical risk claim.',fill='black')
        name=r['frame']['key']+'.png';save_image(folder/name,sheet);figures.append(dict(file=name,sha256=sha(folder/name)))
    lines=['# 사람 답지 기반 소유권·관절 종류 학습 v20','',
        '## 결론','',
        '**실제 사람 답지로 학습하는 파이프라인을 구현했지만, 학습의 우월성은 입증되지 않았다.** 자동후보 소유권 일치는 기존3/10→학습4/10이었지만, 같은 배정 제약을 쓴 무학습 local초기모델은5/10이었다. 하나 늘어난 결과만으로 성공이라고 보고하지 않는다.','',
        '## 데이터와 사용 변경','',
        '검토자1 답지에서 양쪽 몸통을 확인할 수 있는4장/무릎·발목10점만 이번 감독학습·분류 대조에 사용했다. 경기 원본 l1J-6468ffM의2장5점과 교육 원본 ezlxJG2AA4E의2장5점이다. 원본 hash/URL/source group을 기록하고 한 원본2장5점 학습→다른 원본2장5점 평가를 양방향으로 수행했다. 프레임 무작위 분할은 하지 않았다.','',
        '자료는 이미 여러 실험에서 관찰한 개발 자료다. Source-held-out은 해당 fold optimizer가 다른 원본을 사용했다는 뜻이며, 과거에 전혀 본 적 없는 최종 독립 시험이라는 뜻이 아니다. 선수·세션·사전학습 중복도 별도 인증하지 않았다. 단일검토자 자기보고·극소수2원본의 한계가 남는다.','',
        '원본 v15 annotation의 purpose=development_evaluation_not_training / training_approved=False를 바꾸지 않았다. 이번 사용자 학습 진행 승인에 따른 별도 derived_use=user_authorized_local_supervised_development_pilot을 새 plan에 기록했다. 기존 평가용 원본을 조용히 승인된 학습 정답으로 바꾸거나 expert consensus로 승격하지 않았다.','',
        '영상 source_rights는 기존 unverified_development_inference_only 또는 publisher_CC_signal_not_copyright_chain_certification을 그대로 보존했다. 이 단계는 로컬 소규모 개발학습이며 미디어 학습·재배포 권한이 확인됐다는 의미가 아니다. 최종 연구 데이터·모델의 배포/활용 전에 권한 검토가 필요하다. 원본 영상·사람 좌표·검토 헤드는 수정하지 않았다.','',
        '## 모델과 입력','',
        '[BUCTD, ICCV2023](https://arxiv.org/abs/2306.07879) 공식 preNet-W48 모델은 원본 가중치·BatchNorm까지 고정했다. 현재 RTMO 검출 두 박스의 union으로 동일 RGB crop을 만들고 현재 어깨·골반만 서로 다른 조건으로 넣었다. 사람 답지의 좌표·몸통·종류·선수 ID는 encoder 입력/자동crop에 들어가지 않는다. 무릎·발목 prompt도0이다.','',
        '4 paired RGB forwards로 final_layer 직전의2x48x96x72 특징을 새로 추출했다. 학습된 기존 BJJ weak adapter는 쓰지 않았다. 두 모델군은 query 주변3x3 평균 local48차원과 local+현재 모델 어깨 anchor+어깨-query 직선9샘플 평균의 upper_route144차원이다. 직선 route는 실제 신체 연결 관측이나 인대/뼈 추정이 아니다.','',
        '사람이 표시한 visible positive 좌표에서 각 선수조건 특징을 읽어 소유권 및 knee/ankle 종류를 감독한다. owner 공유선형점수 차는 입력슬롯 교환시 부호가 뒤집히며, 종류는 두 조건 특징 평균으로 판별한다. 소유권 숫자/이미지 이름/좌표를 분류기 숫자 입력으로 직접 주지 않는다. local146개/route434개 소형 파라미터만 학습한다.','',
        '평가 답지는 해당 fold의 optimizer·정규화 통계·checkpoint 선택에 포함하지 않는다. 학습5점×조건2의 train-only mean/std를 사용한다. AdamW lr0.01/weight_decay0.01/clip1, 고정100step, seeds10031/10032/10033이다. local/route×2fold×3seed=12개 모델, 본1200optimizer updates. 주결과는 미리 고정한3seed logit평균이며 최고seed를 골라 보고하지 않았다.','',
        '## 서로 다른 평가','',
        '**정답 위치 조건부 분류**: 사람이 찍은10개 관절 위치가 주어졌을 때 누구의 관절인지와 knee/ankle인지 판별한다. 이것은 관절 자동검출 정확도가 아니다. **자동후보 소유권 평가**: 기존 RTMW의 현재4장32후보 좌표·종류를 그대로 둔 채 학습owner점수로 같은 종류당 최대2개/선수 배정을 수행한다. 무학습 대조도 같은 용량 배정기를 쓴다.','',
        '용량 배정은 [SciPy linear_sum_assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)의 최소비용 일대일 배정이다. 학습 logit의 negative-log score를 사용하지만 보정된 의료/가시성 확률은 아니다. 종류를 자동후보에서 바꾸거나 정답에 가까운 다른 좌표를 고르지 않았다.','',
        '정답 위치 대조군은 그 위치에 가장 가까운 현재 RTMO 하체후보의 소유권·종류다. 사람의 관절 종류나 소유권을 그 최근접 검색 입력으로 사용하지 않는다. 이 대조 역시 사람 위치가 주어진 oracle-point 진단이다.','',
        '## 자동후보 결과','',
        '| 방법 | 소유권+위치10px /10 | 보조20px /10 | 현재 후보 | 입력슬롯 변경 |','|---|---:|---:|---:|---:|']
    auto=summary['automatic_candidate_owner_evaluation']
    lines.append(f"| 기존 입력슬롯 | {auto['input_slot']['owner_hits']} | {auto['input_slot']['owner_hits_20px']} | 32 | 0 |")
    for arm in ('local','upper_route'):
        v=control['automatic'][arm];lines.append(f"| 무학습 {arm}, 동일 배정 | {v['owner_hits']} | 별도 미산출 | 32 | {v['reassigned']} |")
        v=auto[arm];lines.append(f"| 감독학습 {arm} | {v['owner_hits']} | {v['owner_hits_20px']} | 32 | {v['reassigned']} |")
    lines.extend(['','4장 내 선수를 무시한 위치 일치는6/10으로 모두 동일하다. 전체12장26점의 기존 위치19/26도 바꾸지 않았으나, 이번 분류기를 적용한 것은4장32후보뿐이다. 나머지8장48후보와 단일보조16점의 소유권은 학습모델로 처리/승격하지 않았다.','',
        '학습 local/route는 각각16/32개 슬롯을 바꿨고 무학습모델은18/32개를 바꿨다. 가려짐/미확정점의 위치·소유권 정답이 없어 이 변경점의 전체precision/오탐율은 계산하지 않는다. 이10점에서local은무학습보다1개낮고route는무학습보다1개높지만, 서로 다른 특징과원본2개/10점이라학습의일반우월성·통계유의성을주장하지않는다.','',
        '## 정답 위치 조건부 결과','',
        '| 방법 | 소유권 /10 | knee-ankle 종류 /10 | 소유권+종류 /10 |','|---|---:|---:|---:|'])
    for m,v in summary['conditional_oracle_point_classification'].items():lines.append(f"| {m} | {v['owner_correct']} | {v['kind_correct']} | {v['owner_kind_correct']} |")
    for a,v in control['conditional'].items():lines.append(f"| 무학습 {a} | {v['owner_correct']} | {v['kind_correct']} | 별도 미산출 |")
    lines.extend(['','무학습 대조는 학습결과를 본 뒤 추가한 후속 진단이며 사전등록 대조라고 하지 않는다. 추가optimizer0, 같은step000초기weights·같은train-only정규화·같은3seed·같은용량배정으로 비교했다. 최초Torch2.1CPU대조와학습/예측Torch2.11CPU의숫자차이는별도기록하고, 주대조표는초기logit도Torch2.11CPU에서다시계산해같은추론런타임으로비교했다. 최초수치동일성검사와보고서parse실패는기술기록에보존했고학습/답지/임계값은변경하지않았다.','',
        '## 고정 seed별 조건부 결과','',
        '| 특징 | seed | 소유권 /10 | 종류 /10 |','|---|---:|---:|---:|'])
    for a,seeds in summary['conditional_fixed_seed_results'].items():
        for s,v in seeds.items():lines.append(f"| {a} | {s} | {v['owner_correct']} | {v['kind_correct']} |")
    lines.extend(['','세 seed의 평가점을 합쳐30개의 독립 정답으로 세지 않는다. route seed10032의7/10만 골라 ‘70%인식률’이라고 보고하지 않는다. 앙상블주결과는5/10이며 oracle 위치 조건부다.','',
        '## 과적합과 다음','',
        '12개학습모델모두자기학습5점의owner와kind를5/5맞췄다. 그러나다른원본에서local은4/10,route는5/10 조건부owner/kind로낮아졌고단순근접7/10보다낮았다. 이는이번고정표현·소형head·5점학습설정에서학습자료fit이일반화로이어지지않는양상이다. 라벨수만이유일원인이라고인과적으로증명한것은아니다.','',
        '현재모델은visible 관절에서knee와ankle을구분하도록학습했을뿐관절/비관절검출기는아니다. 가려진곳·미표시배경·다른선수팔을임의nonjoint negative로만들지않았다. 얼굴이나손을진짜무릎·발목후보로잘못검출하는문제는아직해결되지않는다.','',
        '다음우선순위는감독자료를원본별로확장하고visible lower관절의종류·소유권에더해명시적으로확인한비관절/소유권모호후보를분리하는것이다. 이번최종평가자료가각fold에서상대fold학습에쓰이는개발교차검증자료라는점을유지하고, 최종논문에는새원본/선수세션평가를별도로마련해야한다. [그룹 교차검증 원칙](https://scikit-learn.org/stable/modules/cross_validation.html)을참고했으나본코드는원본hash분리를직접검증한고정2fold이며무작위/중첩교차검증/SOTA벤치마크가아니다.','',
        '## 검증','',
        '초기20step→100step재개를실행했고, 각12모델을초기화부터100step연속학습하여model/AdamW/history/train-only정규화가정확히일치하는지확인했다. 본1200updates와검증용추가updates는별도로기록한다. C/D회귀테스트·완성checkpoint추가updates0·encodercache추가forward0·prediction/scoring/4PNG재현을검증한다.','',
        '기존모델·사람답지·sourceRGB·media 및기존v16/v17/v18/v19결과hash를보호한다. 기본운영모델교체0/각도ROM0/힐그립·탭분류0/임상부상경고0다. 새학습파이프라인은개발용으로준비됐지만아직최선성능이나부상예방효과를입증하지않았다.'])
    path=folder/'report.md';text=('\n'.join(lines)+'\n').encode('utf-8')
    if path.exists() and path.read_bytes()!=text:raise ValueError('Frozen report changed')
    if not path.exists():path.write_bytes(text)
    write(folder/'receipt.json',dict(figures=figures,report_sha256=sha(path),reporter_sha256=sha(Path(__file__))))
    print(dict(figures=len(figures),learning_superiority_established=False,report=str(path)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);report(p.parse_args().phase)
