"""Post-training scoring-only repair: keep counts and availability flags in distinct fields."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_pose_refiner_probe_v72 import plan
from heel_pose_refiner_data_v72 import load_row
from heel_pose_refiner_v72 import SETTINGS, MODES, LOWER, PoseRefiner, example, coordinates, metrics


def record(row, item, refined, radii, mode):
    value = metrics(item['xy'].numpy(), item['baseline_xy'], item['baseline_available'], refined, radii)
    return dict(image_id=row['image']['id'], group=row['group'], overlap=row['overlap'], mode=mode,
                **value, radii_px=radii.tolist(), target_xy=item['xy'].tolist(),
                baseline_xy=item['baseline_xy'].tolist(),
                baseline_input_available=item['baseline_available'].tolist(), refined_xy=refined.tolist())


def score(output):
    packet, frozen = plan(output)
    cp = read(output/'training/progress.json')
    if cp['status'] != 'complete' or cp['step'] != SETTINGS['steps']:
        raise ValueError('Fixed completed checkpoint required')
    path = output/'training'/cp['checkpoint']
    if sha(path) != cp['checkpoint_sha256']:
        raise ValueError('Model changed')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['plan'] != frozen:
        raise ValueError('Training contract mismatch')
    validation = [r for r in packet['rows'] if r['split']=='validation']
    used = {i for r in state['history'] for i in r['train_image_ids']}
    if used & {r['image']['id'] for r in validation}:
        raise ValueError('Validation reached optimizer')
    torch.set_num_threads(SETTINGS['threads'])
    model = PoseRefiner(); model.load_state_dict(state['model']); model.eval()
    rows = []; previews = []
    for row in validation:
        rgb, xy, valid, radii = load_row(output, row)
        for mode in MODES:
            item = example(rgb, xy, valid, seed=800000+row['image']['id'], mode=mode)
            with torch.no_grad():
                refined = coordinates(model(item['x'][None], item['prior'][None]))[0].numpy()
            result = record(row, item, refined, radii, mode)
            rows.append(result)
            if mode=='swap' and len(previews)<4:
                previews.append((rgb, result))
    fields = ('reference_points','baseline_available','baseline_hits','refined_hits','recovered','damaged','net_hits')
    totals = {m:{k:sum(r[k] for r in rows if r['mode']==m) for k in fields} for m in MODES}
    overall = {k:sum(r[k] for r in rows) for k in fields}
    if overall['net_hits'] != overall['recovered']-overall['damaged']:
        raise ValueError('Recovery/harm accounting')
    write(output/'scored_examples.json', rows)
    result = dict(schema='heel-refiner-results-v72-scoring-r1', totals=totals, overall=overall,
        actual_optimizer_steps=state['step'], train_photos=32, validation_photos=16,
        synthetic_variants_per_validation_photo=5, validation_targets=overall['reference_points'],
        initial_mean_loss=float(np.mean([r['loss'] for r in state['history'][:20]])),
        final_mean_loss=float(np.mean([r['loss'] for r in state['history'][-20:]])),
        model_sha256=sha(path), scoring_code_sha256=sha(Path(__file__)),
        source_training_code_unchanged=True, score_repair='availability_count_and_array_name_collision_only',
        failed_original_scoring_pose_examples=1, successful_scoring_pose_examples=len(rows),
        input_upper_anchors='privileged_GT', actual_RTMW_comparison=False, validation_checkpoint_selection=False,
        independent_BJJ_test=False, persistent_ID_test=False, BJJ_training_steps=0,
        production_model_changed=False, clinical_results=None)
    write(output/'results.json', result)
    for index in range(2):
        canvas = Image.new('RGB', (1440, 624), 'white'); draw = ImageDraw.Draw(canvas)
        for local, (rgb, r) in enumerate(previews[index*2:index*2+2]):
            for col, (title, points, flags) in enumerate((
                ('human target', r['target_xy'], [True]*8),
                ('synthetic SWAP input', r['baseline_xy'], r['baseline_input_available']),
                ('refiner: NOT BJJ performance', r['refined_xy'], [True]*8))):
                image = Image.fromarray(rgb).resize((480, 288)); marks=ImageDraw.Draw(image)
                for j, (xy, known) in enumerate(zip(points, flags)):
                    if known:
                        x,y=np.asarray(xy)*1.5; color='#ee3344' if j<4 else '#00b7ea'
                        marks.ellipse((x-4,y-4,x+4,y+4),fill=color,outline='white')
                        marks.text((x+5,y),str(LOWER[j%4]),fill=color)
                canvas.paste(image,(col*480,local*312+24))
                draw.text((col*480+8,local*312+6),f"{r['image_id']} | {title}",fill='black')
        image_path=output/f'preview_{index+1:02d}.png'
        if not image_path.exists(): canvas.save(image_path)
    lines = ['# v72: RGB+포즈 관절 보정기 학습 파일럿', '',
        'COCO train2017에서 학습 사진 32개, 검증 사진 16개를 사전 분리했다. BJJ 학습·독립 시험이 아니다.',
        '두 주석 인스턴스의 보이는 관절을 사용했다. 실제 화면에 두 사람만 있다는 수동 검증은 하지 않았다.',
        'Flickr 사진 그룹과 동일 이미지 해시의 교차 중복은 없다. 촬영 세션/선수 독립성은 미확인이다.', '',
        '## 실제 실행', '',
        f"- 고정 240회 학습: 60회에서 중단 후 180회를 재개했다. 최종 스텝만 평가했다.",
        f"- 첫 20스텝 평균 손실 {result['initial_mean_loss']:.4f}, 마지막 20스텝 {result['final_mean_loss']:.4f}.",
        '- 작은 RGB+두 전신 히트맵+전신 위치 요약 보정기이며, 기존 RTMO/RTMW는 변경하지 않았다.',
        '- 출력은 원래 주석 슬롯·해부학적 좌우별 관절이다. 지속 ID, 검출 실패 복원, 선택기는 아직 미구현이다.',
        '- 기존 BJJ 관절 답지와 COCO val2017 진단 사진은 optimizer에 사용하지 않았다.', '',
        '## 합성 검증 결과', '',
        '| 입력 오류 | 기준 일치 | 보정 일치 | 회복 | 훼손 | 순증 | 정답 수 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for mode, v in totals.items():
        lines.append(f"| {mode} | {v['baseline_hits']} | {v['refined_hits']} | {v['recovered']} | {v['damaged']} | {v['net_hits']} | {v['reference_points']} |")
    lines += ['', f"합계 {overall['baseline_hits']}→{overall['refined_hits']}/{overall['reference_points']}; 회복 {overall['recovered']}, 훼손 {overall['damaged']}, 순증 {overall['net_hits']}.",
        '거리 문턱은 GT 사람 박스 대각선 5%, 좌표는 320×192다. 누락 입력도 분모에 포함한다.',
        '16사진×5변형×8관절=640개 대상이며 독립 표본이 640개라는 뜻은 아니다.', '',
        '## 해석 제한', '',
        '상체는 사람 정답에서 가져온 유리한 조건이며, 하체 오류도 정답에서 합성했다.',
        '따라서 이 표의 기준은 실제 RTMW가 아니다. BJJ 가림·소유권 일반화와 부상 예방을 입증하지 않는다.',
        'good 입력의 훼손은 원래 맞던 관절을 보정기가 유지하지 못한 것이다.',
        '학습 손실 감소를 실제 영상 성능 개선으로 읽지 않는다. 합성 검증 자료로 임계값/스텝을 선택하지 않았다.',
        '5종 균등 오류는 구현용 설정이며 PoseFix 공식 분포·전체 학습의 재현이 아니다.',
        'miss는 입력 누락이다. 보이지 않는 실제 관절을 복원했다는 의미가 아니다.', '',
        '## 실행 오류 보존', '',
        '공식 주석 다운로드 전 용량 확인 실패를 preflight/에 보존했다.',
        '미완료 체크포인트의 평가는 게이트에서 거부됐다. 이후 원래 scorer의 관측 개수/목록 이름 충돌로 첫 예제 뒤 종료했다.',
        '학습 코드와 가중치는 그대로 두고 별도 scoring-r1에서 필드 이름만 분리했다. 거리·오류·자료·학습 설정은 바꾸지 않았다.', '',
        '## 다음 단계', '',
        '새 BJJ 관절 학습/평가 그룹과 실제 기준 모델 출력을 확보한 뒤 동일 보정기의 전면/선택 적용을 비교한다.',
        '이번 모델은 운영 모델로 승격하지 않는다. 검증에서 훼손이 크면 기존 RTMW를 유지한다.', '',
        '근거: [PoseFix](https://arxiv.org/html/1812.03595v2), [COCO 형식](https://cocodataset.org/#format-data), [이용 조건](https://cocodataset.org/#termsofuse).',
        '사진별 출처와 라이선스는 packet.json에 있다. 공개 사진 재배포·사진가 표기는 별도 확인 사항이다.', '']
    report = '\n'.join(lines).encode('utf-8'); dest=output/'report.md'
    if dest.exists() and dest.read_bytes()!=report: raise ValueError('Frozen report changed')
    if not dest.exists(): dest.write_bytes(report)
    plan(output)
    write(output/'result_receipt.json',dict(files={n:sha(output/n) for n in
        ('results.json','scored_examples.json','report.md','preview_01.png','preview_02.png')},
        training_plan_sha256=sha(output/'training_plan.json'), optimizer_steps=state['step'],
        independent_test=False, model_promoted=False))
    print(overall,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True,type=Path); score(p.parse_args().output)
