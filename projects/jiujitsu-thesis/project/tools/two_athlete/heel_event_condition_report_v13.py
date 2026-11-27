"""Torso-conditioned generation figures and controlled-response research report."""
import argparse
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_condition_v13 import ARMS,ARCHITECTURES,TORSO,decoded
from heel_event_body_report_v8 import EDGES,COLORS


def draw_pose(rgb,prediction):
    image = rgb.copy()
    xy,use = decoded(prediction)
    for slot in (0,1):
        color = COLORS[slot]
        for a,b in EDGES:
            if use[slot,a] and use[slot,b]:
                cv2.line(image,tuple(np.rint(xy[slot,a]).astype(int)),tuple(np.rint(xy[slot,b]).astype(int)),color,2)
        for j in range(5,17):
            if use[slot,j]:
                loc = tuple(np.rint(xy[slot,j]).astype(int))
                cv2.circle(image,loc,3,color,-1)
                if j>=11:
                    cv2.putText(image,str(j),loc,cv2.FONT_HERSHEY_SIMPLEX,.35,(245,245,245),1)
    return image


def save_image(path,sheet):
    buffer = BytesIO()
    sheet.save(buffer,format='PNG')
    if path.exists() and path.read_bytes()!=buffer.getvalue():
        raise ValueError('Frozen scientific illustration differs')
    if not path.exists():
        path.write_bytes(buffer.getvalue())


def report(phase):
    plan = read(phase/'inference/plan.json')
    summary = read(phase/'analysis/summary.json')
    audit = read(phase/'numerical_audit/summary.json')
    folder = phase/'report'
    folder.mkdir(exist_ok=True)
    selected = []
    for case in sorted({e['task']['case'] for e in plan['tasks']}):
        rows = sorted((e for e in plan['tasks'] if e['task']['case']==case),key=lambda e:e['task']['available_s'])
        selected.append((rows[len(rows)//2],'selected_pair_middle'))
        extras = [e for e in rows if e['source_scope']=='current_roi_fallback']
        if extras:
            selected.append((extras[0],'first_supplementary'))
    illustrations = []
    for entry,rule in selected:
        task = entry['task']
        if sha(Path(task['image']))!=task['image_sha256']:
            raise ValueError('Original image changed')
        with Image.open(task['image']) as original:
            rgb = np.asarray(original.convert('RGB')).copy()
        source = rgb.copy()
        for slot in (0,1):
            xy = np.asarray(entry['current_torso_xy'][slot])
            valid = entry['current_torso_valid'][slot]
            for j in TORSO:
                if valid[j]:
                    loc = tuple(np.rint(xy[j]).astype(int))
                    cv2.circle(source,loc,5,COLORS[slot],2)
        box = np.rint(entry['shared_box']).astype(int)
        cv2.rectangle(source,tuple(box[:2]),tuple(box[2:]),(180,180,180),1)
        for arch in ARCHITECTURES:
            records = {arm:read(phase/'inference/cache'/arch/(task['key']+'_'+arm+'.json')) for arm in ARMS}
            panels = [source]+[draw_pose(rgb,records[a]['prediction']) for a in ARMS]
            titles = ['Current torso prompts + shared RGB extent',arch+' | blank condition',
                      arch+' | own torso condition',arch+' | swapped person torso condition']
            sheet = Image.new('RGB',(1280,850),'white')
            draw = ImageDraw.Draw(sheet)
            for i,(panel,title) in enumerate(zip(panels,titles)):
                x,y = (i%2)*640,(i//2)*418
                draw.text((x+8,y+7),title,fill='black')
                draw.text((x+8,y+24),'Cyan/pink=slots, NOT identity; positive-peak candidates, NOT confidence',fill='black')
                sheet.paste(Image.fromarray(panel),(x,y+48))
            draw.text((8,836),f"{task['key']} | source {task['source_time_s']:.3f}s | {rule}; nonblind illustration NOT ground truth",fill='black')
            path = folder/(task['case']+'_'+rule+'_'+arch+'.png')
            save_image(path,sheet)
            illustrations.append(dict(key=task['key'],architecture=arch,rule=rule,file=path.name,sha256=sha(path),not_ground_truth=True))
    arrays = np.load(phase/'numerical_audit/raw_heatmaps_joint14.npz')['averaged']
    low,high = float(arrays.min()),float(arrays.max())
    heatmaps = Image.new('RGB',(960,390),'white')
    draw = ImageDraw.Draw(heatmaps)
    for slot,h in enumerate(arrays):
        scaled = np.uint8(np.rint(np.clip((h-low)/max(high-low,1e-12),0,1)*255))
        color = cv2.cvtColor(cv2.applyColorMap(scaled,cv2.COLORMAP_VIRIDIS),cv2.COLOR_BGR2RGB)
        tile = Image.fromarray(color).resize((288,384),Image.Resampling.NEAREST)
        heatmaps.paste(tile,(slot*480+90,6))
        draw.text((slot*480+8,8),f'Slot {slot}: identical input',fill='black')
        y,x = audit['argmax_yx'][slot]
        draw.ellipse((slot*480+90+x*4-6,6+y*4-6,slot*480+90+x*4+6,6+y*4+6),outline='white',width=2)
        draw.text((slot*480+8,365),f'Joint14 argmax: y={y}, x={x}',fill='black')
    path = folder/'identical_input_argmax_exception.png'
    save_image(path,heatmaps)
    illustrations.append(dict(key=audit['key'],file=path.name,sha256=sha(path),posthoc_numerical_audit=True,not_ground_truth=True))
    metrics = {(r['architecture'],r['arm']):r for r in summary['arms']}
    lines = ['# 동일 RGB에서 선수 상체 조건에 따른 하체 생성 비교 v13','', '## 핵심 결론','',
        '**상체 조건을 바꾸면 두 공개 조건부 모델의 하체 출력도 바뀌었다. 하지만 정확한 선수별 하체 복구를 입증하지 못했다. 기본 모델·측정·경고는 변경하지 않는다.** 단순 쌍 후보 통합이 아니라 포즈 생성 신경망에 실제 조건을 입력한 비교다. 새 학습은 아니다.', '',
        '## 기존 실험과 차이','',
        '이전BUCTD 비교는 개별선수 검출박스와0~10상체 또는전신조건을 사용했다. 이전도메인학습은 같은합집합 RGB에서0~10조건/약한관절·소유권손실을 학습했다. 이번에는 공식 원본preNet/CoAM을 고정하고, 두슬롯에 완전히동일한합집합RGB를 주며 어깨5/6·골반11/12만 입력한다. 조건없음/자기상체/상대상체교환을 통해 박스차이와 조건차이를 분리한다. 이전훈련자료·학습head를 재사용하거나 다시학습하지 않는다.', '',
        '기존112프레임 중 현재선택쌍61개 모두를 사용했다(5선택사례/5출처). 나머지51프레임은현재쌍이없어모델시험에서제외됐고, case02는전체미검출복구를 시험하지 못했다. 새영상·수동박스·전문가관절정답0이며 이미개발에사용한자료다. 조건·코드SHA는새출력전에고정했지만 독립시험/공개사전등록은아니다.', '',
        '두슬롯의RGB정규화tensor가동일하고, 세조건에서도RGB가동일함을 SHA로검사했다. 상대조건은오직사람row를교환하므로같은이름관절의좌우를뒤집지않는다. 무릎13/14·발목15/16과얼굴/손관절은 조건 및flip정보에서제외했다. 골반은입력앵커이므로 골반출력일치를독립정확도지표로쓰지않는다.', '',
        '공식3채널 색조건+3채널RGB 입력, 공식crop/좌표변환/fliptest/decoder를재사용했다. 원본weights MD5·크기·SHA, vendorcommit·tracked source SHA와strict state dict를확인했다. 공개COCO가중치의부분상체조건/공유crop은 원OCHumanbenchmark의완전재현이나BJJ조건에최적학습된모델이아니다.', '',
        '## 조건 반응 결과','',
        '| 모델 | 조건 | 자기상체근접 선호 /122슬롯 | 하체두슬롯 평균거리 px | 같은이름하체6px미만 /244관절쌍 | 현재무릎발목일치 /244다리 |',
        '|---|---|---:|---:|---:|---:|']
    for arch in ARCHITECTURES:
        for arm in ARMS:
            r = metrics[(arch,arm)]
            lines.append(f"| {arch} | {arm} | {r['upper_prefers_own']} | {r['mean_lower_pair_distance_px']:.3f} | {r['same_named_lower_within_6px']} | {r['source_knee_ankle_agreement_samples']} |")
    lines.extend(['',
        '자기상체근접 선호는 이름별상체의자기-상대평균거리 여유8px 조건이며, 입력상체를따르는기능진단이다. 조건으로넣은앵커가출력에반영돼도 물리선수ID정확도는아니다. 상체교환시출력도교환돼두모델 각각61/61프레임에서원출력row반전과좌표가완전히같았다.', '',
        '무릎·발목출력은 자기조건→상대조건에서preNet 평균59.668px,CoAM99.491px변했다. 같은하체출력반복이줄었지만, 거리가크다는것이나 같은관절근접감소는 정확한두선수분리/오류율감소가아니다. 실제BJJ에서도다른선수의같은관절이투영평면에서가까울수있다.', '',
        '현재무릎발목일치는 RTMO의현재고관절·무릎·발목체인이있고두출력무릎/발목최대차이가max(8px,0.2몸통길이)인개발진단이다. preNet자기조건3/244,CoAM2/244만통과했다. RTMO자체도오류가있으므로 이것은관절정답정확도나PCK가아니다. 출력과조건이반응한다고 해서 올바른다리를얻었다고결론내리지않는다.', '',
        '## 동일입력 예외의 실제 수치 감사','',
        'CoAM blank조건은61/61프레임에서두슬롯좌표가동일했다. preNet은60/61이동일했지만 case03_w_0016의14번관절(모델상right knee 후보)에예외가있었다. 두슬롯의전체6채널입력SHA도동일했으므로추가선수조건의효과로볼수없다.', '',
        f"이1사례를결과후선택해같은GPU/공식가중치/입력으로추가원본+flip2forward를실행하고rawheatmap을저장했다. 평균heatmap의두슬롯최대차이는 {audit['averaged_joint_pair_max_difference']:.9g}, 거의같은두peak에서argmax가 {audit['argmax_yx']}로갈라져원좌표의관절위치차이는 {audit['decoded_slot_joint_difference_px']:.3f}px였다. 반복decoded는원결과와동일했다. near_tied_argmax={audit['near_tied_argmax_observed']}.", '',
        '이는아주작은부동소수점출력차이가거의동일한peak사이의최대위치선택을바꿔큰좌표차이를만들수있다는이사례의수치관측이다. 실제선수분리를증명하지않으며 모든가림오류의원인을설명하지않는다. 원cache는수정하지않았다. 단순좌표분리율을성공률로세면이예외도잘못된개선으로셀수있다.', '',
        f"모든대조검사까지포함한엄격한총통과flag는 {summary['condition_response_observed']}다. preNet의blank예외때문에전체대조의완전일관성까지주장하지않는다. 상대조건교환에따른반응자체와이수치예외를별도로보고한다.", '',
        '## 실제 실행량과 검증','',
        f"본비교 {summary['actual_model_forwards']} pairedmodelforward/ {summary['actual_person_rgb_examples']} RGBpersonexamples(61*2모델*3조건*2flip*2슬롯), 예외감사2forward/4examples 추가:총734forward/1468examples다. 모델실제호출hook으로계수했다. 학습·optimizer0,새다운로드0,독립정답0이다.", '',
        f"같은RGB슬롯검사 {summary['control_checks']['same_rgb_slot_checks']}개, 조건간RGB검사 {summary['control_checks']['cross_arm_same_rgb_checks']}개, 조건교환전체입력검사 {summary['control_checks']['input_slot_swap_checks']}개, 하체입력제외검사 {summary['control_checks']['lower_input_exclusion_checks']}개. GPU는기존RTX5070 Laptop/torch2.11cu128/float32/TF32off/cudnn deterministic이며runtime영수증을보존했다.", '',
        'C/D 관련회귀테스트와cache재실행/분석·그림byte재현으로설치를확인한다. 완성cache의재실행은추가modelforward0이다. 재현성/입력조건검사는실제관절소유권정답검사가아니다. GPU처리시간은모델구간일뿐전체스트림FPS나경고지연으로해석하지않는다.', '',
        '## 시각 자료와 연구 한계','',
        '각선택사례의중앙선택프레임과첫보조후보프레임을두아키텍처모두원본+상체앵커/blank/own/swap으로보관했다. 좋은결과를보고프레임을추가선별하지않았다. 수치예외heatmap그림은사후진단임을구분했다. 그림은개발자비맹검/정답X이며원맹검화면·전문가답안·기본v9/v12출력을바꾸지않았다.', '',
        '조건이잘못된상체소유권이면모델도그조건을따라잘못된다리를만들수있다. 공개모델은부분상체조건·심한BJJ접촉·공유ROI에최적화됐다는보장이없고COCO17만출력하므로heel/toes/손21관절을이모델에서직접얻을수없다. 실제그립·탭·관절각·ROM·과신전·부상예방검증이아니다. 각도/속도측정·운영알림은활성화하지않았다.', '',
        '## 논문 연결과 후속 판단','',
        '[Zhou 등, Rethinking Pose Estimation in Crowds, ICCV2023](https://arxiv.org/abs/2306.07879)와[공식BUCTD저장소](https://github.com/amathislab/BUCTD)의조건부포즈생성모델/공개COCO가중치를활용했다. 원논문의crowd benchmark수치를BJJ성능으로적용하지않는다. 이번기여후보는공유RGB의통제조건·교환반응·수치예외를구분한모델기능검증이지새최고성능모델이아니다.', '',
        '현재상체조건이하체출력에실제로영향을주는통로는확인했으므로, 다음핵심은출력heatmap의복수후보와모호도를보존한채신체체인/소유권을비교하는방법이다. argmax하나로모호한관절을확정하거나조건반응수를정확도로보고하지않는다. 기존공동shank/bodychain decoder실험과중복되지않도록먼저검토하고, 독립하체기준이없다는제한을유지한다.'])
    text = '\n'.join(lines)+'\n'
    path = folder/'report.md'
    if path.exists() and path.read_text(encoding='utf-8')!=text:
        raise ValueError('Frozen report changed')
    if not path.exists():
        path.write_text(text,encoding='utf-8')
    write(folder/'receipt.json',dict(illustrations=illustrations,report_sha256=sha(path),code_sha256=sha(Path(__file__)),
          measurements_enabled=False,pose_model_promoted=False,independent_accuracy=None))
    print(f'Conditional generation report ready: {len(illustrations)} illustrations; model responsiveness is not accuracy')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',type=Path,required=True)
    report(parser.parse_args().phase)
