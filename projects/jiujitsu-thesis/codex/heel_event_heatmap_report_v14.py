"""Show alternative regions without claiming they are observed knees or ankles."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from heel_setup_geometry_probe_v1 import read,sha
from heel_event_condition_report_v13 import save_image

COLORS=((0,210,210),(245,60,155))


def report(phase):
    plan=read(phase/'plan.json');summary=read(phase/'analysis/summary.json');rows=read(phase/'analysis/samples.json')
    folder=phase/'report';folder.mkdir(exist_ok=True)
    selected=[]
    for case in sorted({e['task']['case'] for e in plan['tasks']}):
        ts=sorted((e['task'] for e in plan['tasks'] if e['task']['case']==case),key=lambda t:t['available_s'])
        selected.append(ts[len(ts)//2])
    for t in selected:
        if sha(Path(t['image']))!=t['image_sha256']:raise ValueError('Image changed')
        with Image.open(t['image']) as img:rgb=np.asarray(img.convert('RGB')).copy()
        for arch in plan['architectures']:
            r=next(r for r in rows if r['task']==t and r['architecture']==arch)
            original=rgb.copy();alternative=rgb.copy()
            for d in r['lower']:
                color=COLORS[d['slot']];xy=np.rint(d['official_argmax_image_xy']).astype(int)
                cv2.circle(original,tuple(xy),5,color,-1)
                cv2.putText(original,str(d['joint']),tuple(xy),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
                for q in d['regions']:
                    if not q['in_image']:continue
                    point=tuple(np.rint(q['image_xy']).astype(int))
                    cv2.circle(alternative,point,6,color,2)
                    cv2.putText(alternative,str(d['joint']),point,cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
            sheet=Image.new('RGB',(1280,456),'white');draw=ImageDraw.Draw(sheet)
            draw.text((8,8),f'{arch} | Original official argmax lower candidates',fill='black')
            draw.text((648,8),'Retained high-response regions (NOT ground truth)',fill='black')
            draw.text((8,25),'Cyan/pink are input slots, not verified athletes; no connecting limb lines',fill='black')
            sheet.paste(Image.fromarray(original),(0,48));sheet.paste(Image.fromarray(alternative),(640,48))
            draw.text((8,418),t['key']+' | '+', '.join(f"s{d['slot']}j{d['joint']}:{d['status']}" for d in r['lower'][:4]),fill='black')
            draw.text((8,435),'One region is NOT anatomical correctness. Multiple regions -> no unique coordinate.',fill='black')
            save_image(folder/(t['case']+'_'+arch+'.png'),sheet)
    numerical=summary['numerical_exception'];sheet=Image.new('RGB',(1050,360),'white');draw=ImageDraw.Draw(sheet)
    draw.text((12,12),'Identical input numeric exception: argmax coordinate vs retained alternatives',fill='black')
    draw.text((12,35),f"{numerical['source_case']} joint14; original separation {numerical['original_pair_argmax_separation_px']:.3f}px",fill='black')
    for slot,s in enumerate(numerical['slots']):
        for i,v in enumerate(s['variants']):
            y=70+slot*135+i*36
            xy=v['official_argmax_xy'];d=v['diagnostic']
            sites=[q['xy'] for q in d['regions']]
            draw.text((12,y),f"slot {slot}, perturb {v['checkerboard_amplitude']:+.1e}: argmax ({xy[0]:.2f}, {xy[1]:.2f})",fill='black')
            draw.text((520,y),f"regions {sites}; {d['status']}; unique={d['selected_image_xy']}",fill='black')
    draw.text((12,341),'Post-hoc numerical diagnostic, not real-video motion, not pose accuracy or physical ID.',fill='black')
    save_image(folder/'numerical_comparison.png',sheet)
    lines=['# 복수 히트맵 영역 보존 및 수치 모호도 감사 v14','',
        '## 결론','',
        '**거의 동점인 두 위치를 한 무릎 좌표로 확정하는 문제를 발견하고, 복수 후보와 보류 상태를 출력하는 디코더를 구현했다. 실제 선수별 하체 정확도 개선은 아직 입증하지 못했다.** 기존 추적·이벤트 경고에는 적용하지 않는다.','',
        '## 방법','',
        'v13에서 선택한 61프레임 전체에 공식 BUCTD preNet/CoAM을 자기 상체 조건으로 다시 실행했다. 동일 RGB/조건 입력 SHA를 확인하고, 실제 원본+flip 244 paired forward(488 person examples)로 122개의 전체 2x17x96x72 히트맵을 저장했다. 별도 학습·새 영상·정답 생성은 없다. 미선택 51프레임과 case02 검출 실패는 이번 시험에서 제외됐다.','',
        '각 무릎·발목의 최대 응답 95% 이상 영역을 8-connected components로 분리한다. 절대1e-6+상대1e-6 동점 허용 범위의 영역도 별도로 기록한다. 영역 대표점은 실제 해당 영역의 동점 근처 격자 중 중심에 가까운 점이며 서로 다른 영역의 좌표를 평균하지 않는다. 표시 최대4개지만 전체 영역 수·잘림 표시를 보관해 잘림을 단일 후보로 해석하지 않는다. 넓은 영역(격자 span>3)도 보류한다. 이 수치들은 불확실성 보정이나 가시성 확률이 아니라 고정된 개발 휴리스틱이다.','',
        '공식 BUCTD 역 affine을 저장해 후보를 원영상에 투영한다. 이전 MaskPose23/64x48의 변환이나 joint_shank/bodychain 소유권 배정기를 재사용하지 않았다. 이번 디코더는 후보를 배정해 관절을 강제로 정하지 않고 모호도를 남긴다. single_region도 해부학·가시성·선수 소유권 정답이 아니므로 모든 관절 measurement_eligible=False다.','',
        '## 결과','',
        '| 모델 | 관절 후보 | 단일 영역 | 수치 복수 | 일반 복수 | 넓은 영역 | 영상 밖 | 원 좌표 반복 exact 프레임 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary['architectures']:
        c=s['statuses'];lines.append(f"| {s['architecture']} | {s['joint_candidates']} | {c.get('single_region',0)} | {c.get('numeric_multimodal',0)} | {c.get('multimodal',0)} | {c.get('broad_support',0)} | {c.get('outside_image',0)} | {s['prior_repeated_frames_exact']}/61 |")
    lines.extend(['',
        '단일 영역의 수는 정확도나 사용 가능한 관절 수가 아니다. 보류율이 늘었다고 성능이 좋아졌다고 결론낼 수도 없다. 원 argmax를 복제한 진단 함수는 저장한 공식 역 affine과 원 decode 결과에 대해 전체 무릎·발목을 교차검사했다. 원 모델·캐시 좌표는 수정하지 않았다.','',
        '## 수치 예외','',
        f"v13 사후 발견 사례 {numerical['source_case']} joint14의 두 슬롯 argmax 간격은 {numerical['original_pair_argmax_separation_px']:.3f}px다. 저장된 동일 입력 heatmap 두 개와 +/-1e-7 checkerboard perturbation 6개 조건에서 unique 좌표 보류={numerical['no_unique_coordinate_all_variants']}, 유지 영역 집합 일치={numerical['retained_sets_consistent']}. 이는 해당 예외를 서로 다른 선수 무릎으로 단정하지 않게 한 절차적 개선이며, 올바른 무릎 선택·모델 정확도 개선이 아니다. 작은 perturbation은 부동소수점 스트레스 시험이지 실제 동작이나 새 영상 추론이 아니다.", '',
        '| 모델 | +/-1e-7에서 argmax >10px 변화 관절 | 대표 영역 좌표 집합 변화 관절 |','|---|---:|---:|'])
    for s in summary['architectures']:
        lines.append(f"| {s['architecture']} | {s['numeric_stress_argmax_gt10px_joints']} | {s['numeric_stress_region_set_changed_joints']} |")
    lines.extend(['','영역 경계·대표점 또한 수치에 민감할 수 있어 전체 자료에서 모든 후보 집합의 불변성을 보장하지 않는다. 95% 경계 근처 작은 변화는 별도로 기록한다. 후보가 하나라도 잘못된 팔·상대 관절일 수 있다.','',
        '## 논문 연결','',
        '[DARK, CVPR2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Zhang_Distribution-Aware_Coordinate_Representation_for_Human_Pose_Estimation_CVPR_2020_paper.html)는 heatmap decoding의 중요성을 보여준다. 이번 방법은 DARK의 Taylor refinement/훈련 label 재현이 아니라 분리된 고응답 영역을 유지하는 별도 휴리스틱이다. [UDP, CVPR2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Huang_The_Devil_Is_in_the_Details_Delving_Into_Unbiased_Data_CVPR_2020_paper.html)의 변환 문제의식을 참고하되 기존 가중치에 다른 codec을 임의 적용하지 않았다. [BUCTD, ICCV2023](https://arxiv.org/abs/2306.07879)의 공개 모델과 실제 공식 geometry를 사용했다. 논문의 COCO 성능을 BJJ 성능으로 옮기지 않는다.','',
        '## 한계와 다음 판단','',
        '관절/선수 소유권 독립 정답 없음, 이미 사용한 개발 영상이며 전문가 평가·PCK/IDF1/인식률 null. 검출 실패 복구·학습 모델 개선·실시간 latency·heelgrip/tap 검출 정확도·부상 예측은 검증하지 않았다. 단일 RGB로 보이지 않는 관절을 복원한 사실도 입증하지 않았다. 새로운 영상의 수집·재배포 동의는 별도 문제다.','',
        '다음은 후보를 확정하는 임계값을 조정하기보다 선수 상체와 후보 하체 사이의 현재 영상 근거를 평가하는 것이다. 독립적으로 확인할 수 없는 후보는 유지/보류하고, 실제 영상에서 단일 영역도 잘못되는 사례를 우선 비교한다. 논문의 결론은 정확도 향상과 수치 안정성/오류 통제 기여를 반드시 분리해야 한다.'])
    path=folder/'report.md';raw=('\n'.join(lines)+'\n').encode('utf-8')
    if path.exists() and path.read_bytes()!=raw:raise ValueError('Report differs')
    if not path.exists():path.write_bytes(raw)
    print(dict(figures=11,report=str(path)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);report(p.parse_args().phase)
