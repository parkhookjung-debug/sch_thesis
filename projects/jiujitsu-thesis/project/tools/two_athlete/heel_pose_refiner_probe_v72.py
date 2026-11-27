"""Fixed-budget, resumable RGB/pose feasibility training with separate COCO photo splits."""
import argparse
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from heel_setup_geometry_probe_v1 import read, sha, write
from recovery_probe import atomic_json
from bjj_head_train import save_state, fingerprint
from heel_pose_refiner_data_v72 import POLICY, validate_split, load_row
from heel_pose_refiner_v72 import SETTINGS, MODES, LOWER, SIZE, PoseRefiner, example, loss, coordinates, metrics


def verify(output):
    packet = read(output/'packet.json')
    if packet['policy'] != POLICY:
        raise ValueError('Data policy changed')
    validate_split(packet['rows'])
    if len({r['image_sha256'] for r in packet['rows']}) != len(packet['rows']):
        raise ValueError('Duplicate photo content across packet')
    for split, count in (('train', 32), ('validation', 16)):
        if sum(r['split'] == split for r in packet['rows']) != count:
            raise ValueError('Split count changed')
    selection = read(output/'selection_plan.json')
    if sha(output/'selection_plan.json') != packet['selection_plan_sha256']:
        raise ValueError('Selection changed')
    if selection['selected'] != [{k:v for k,v in row.items() if k not in ('original','image_sha256')} for row in packet['rows']]:
        raise ValueError('Packet targets changed from frozen source selection')
    official = output/'official'
    if sha(official/'acquisition.json') != packet['acquisition_sha256']:
        raise ValueError('Acquisition changed')
    acquisition = read(official/'acquisition.json')
    for name, digest in acquisition['files'].items():
        if sha(official/name) != digest:
            raise ValueError('Official training annotation changed')
    for row in packet['rows']:
        if sha(output/row['original']) != row['image_sha256']:
            raise ValueError('Source pixels changed')
    return packet


def plan(output):
    packet = verify(output)
    evidence = read(Path(__file__).with_name('heel_research_evidence_v71.json'))
    protected = {str(Path(evidence['source_directory'])/n):h for n,h in evidence['source_sha256'].items()}
    v25 = Path(evidence['source_directory']).parent/'lower_aux_diagnostic_v25'
    for name in ('packet.json','selection_plan.json','official/acquisition.json'):
        protected[str(v25/name)] = sha(v25/name)
    for name, digest in protected.items():
        if sha(Path(name)) != digest:
            raise ValueError('Prior research artifacts changed')
    code = {n:sha(Path(__file__).with_name(n)) for n in
            ('heel_pose_refiner_v72.py','heel_pose_refiner_data_v72.py','heel_pose_refiner_probe_v72.py')}
    frozen = dict(schema='heel-refiner-training-v72', packet_sha256=sha(output/'packet.json'),
                  code=code, protected=protected, settings=SETTINGS, baseline='synthetic human-pose corruption',
                  ground_truth_upper_inputs=True, independent_test=False, bjj_optimizer_steps=0,
                  production_model_modified=False, validation_checkpoint_selection=False)
    write(output/'training_plan.json', frozen)
    return packet, frozen


def batch(items):
    return {name:torch.stack([s[name] for s in items]) for name in ('x','prior','target','xy')}


def step(model, optimizer, rows, loaded, index):
    samples = []
    rng = np.random.default_rng(SETTINGS['seed']+index)
    ids = rng.choice(len(rows), SETTINGS['batch'], replace=False)
    for i in ids:
        rgb, xy, valid, _ = loaded[rows[i]['image']['id']]
        samples.append(example(rgb, xy, valid, seed=100000+index*100+int(i)))
    optimizer.zero_grad(set_to_none=True)
    value, details = loss(model, batch(samples))
    value.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS['grad_clip'])
    if not torch.isfinite(value) or not torch.isfinite(norm):
        raise ValueError('Nonfinite loss/gradient')
    optimizer.step()
    return dict(step=index+1, loss=float(value.detach()), **details,
                train_image_ids=[rows[int(i)]['image']['id'] for i in ids])


def train(output, limit):
    packet, frozen = plan(output)
    if type(limit) is not int or limit < 0 or limit > SETTINGS['steps']:
        raise ValueError('Limit outside fixed budget')
    torch.set_num_threads(SETTINGS['threads']); torch.use_deterministic_algorithms(True)
    torch.manual_seed(SETTINGS['seed'])
    model = PoseRefiner()
    opt = torch.optim.AdamW(model.parameters(), lr=SETTINGS['lr'], weight_decay=SETTINGS['weight_decay'])
    train_rows = [r for r in packet['rows'] if r['split'] == 'train']
    # Only optimizer-eligible photos enter this cache. Validation images are not loaded here.
    loaded = {r['image']['id']:load_row(output, r) for r in train_rows}
    folder = output/'training'; folder.mkdir(exist_ok=True)
    cp_path = folder/'progress.json'
    history = []; start = 0
    initial = fingerprint(model.state_dict())
    if cp_path.exists():
        cp = read(cp_path)
        path = folder/cp['checkpoint']
        if cp['plan_sha256'] != sha(output/'training_plan.json') or sha(path) != cp['checkpoint_sha256']:
            raise ValueError('Resume contract changed')
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['plan'] != frozen or state['step'] != cp['step'] or cp['initial_fingerprint'] != initial:
            raise ValueError('Resume metadata mismatch')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        start = state['step']; history = state['history']
        if start > limit:
            raise ValueError('Cannot rewind training')
    else:
        save_state(folder/'state_000.pt', dict(model=model.state_dict(), optimizer=opt.state_dict(),
                   step=0, history=[], plan=frozen))
        atomic_json(cp_path, dict(plan_sha256=sha(output/'training_plan.json'), step=0,
                    checkpoint='state_000.pt', checkpoint_sha256=sha(folder/'state_000.pt'),
                    initial_fingerprint=initial, status='in_progress'))
    before = fingerprint(model.state_dict()); started = time.perf_counter()
    for index in range(start, limit):
        history.append(step(model, opt, train_rows, loaded, index))
        if (index+1)%SETTINGS['checkpoint_every'] == 0 or index+1 == limit:
            path = folder/f'state_{index+1:03d}.pt'
            if path.exists():
                raise ValueError('Never replace a checkpoint')
            save_state(path, dict(model=model.state_dict(), optimizer=opt.state_dict(),
                       step=index+1, history=history, plan=frozen))
            atomic_json(cp_path, dict(plan_sha256=sha(output/'training_plan.json'), step=index+1,
                        checkpoint=path.name, checkpoint_sha256=sha(path), initial_fingerprint=initial,
                        final_fingerprint=fingerprint(model.state_dict()),
                        status='complete' if index+1 == SETTINGS['steps'] else 'in_progress',
                        validation_labels_in_optimizer=False, train_images=len(train_rows),
                        parameters=sum(p.numel() for p in model.parameters())))
            print(dict(step=index+1, loss=history[-1]['loss'], checkpoint=path.name), flush=True)
    plan(output)
    print(dict(new_optimizer_steps=limit-start, prior_step=start, step=limit,
               weight_changed=before != fingerprint(model.state_dict()),
               seconds=time.perf_counter()-started), flush=True)


def score(output):
    packet, frozen = plan(output)
    cp = read(output/'training/progress.json')
    if cp['status'] != 'complete' or cp['step'] != SETTINGS['steps']:
        raise ValueError('No incomplete or validation-selected checkpoint scores')
    path = output/'training'/cp['checkpoint']
    if sha(path) != cp['checkpoint_sha256']:
        raise ValueError('Final model changed')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['plan'] != frozen:
        raise ValueError('Scoring contract mismatch')
    torch.set_num_threads(SETTINGS['threads']); model = PoseRefiner(); model.load_state_dict(state['model']); model.eval()
    validation = [r for r in packet['rows'] if r['split'] == 'validation']
    records = []; previews = []
    for row in validation:
        rgb, xy, valid, radii = load_row(output, row)
        for mode in MODES:
            item = example(rgb, xy, valid, seed=800000+row['image']['id'], mode=mode)
            with torch.no_grad():
                logits = model(item['x'][None], item['prior'][None])
                refined = coordinates(logits)[0].numpy()
            value = metrics(item['xy'].numpy(), item['baseline_xy'], item['baseline_available'], refined, radii)
            records.append(dict(image_id=row['image']['id'], group=row['group'], overlap=row['overlap'], mode=mode,
                                **value, radii_px=radii.tolist(), target_xy=item['xy'].tolist(),
                                baseline_xy=item['baseline_xy'].tolist(),
                                baseline_available=item['baseline_available'].tolist(), refined_xy=refined.tolist()))
            if mode == 'swap' and len(previews) < 4:
                previews.append((rgb, records[-1]))
    fields = ('reference_points','baseline_available','baseline_hits','refined_hits','recovered','damaged','net_hits')
    totals = {mode:{k:sum(r[k] for r in records if r['mode']==mode) for k in fields} for mode in MODES}
    overall = {k:sum(r[k] for r in records) for k in fields}
    if overall['net_hits'] != overall['recovered']-overall['damaged']:
        raise ValueError('Recovery/harm accounting')
    training_ids = {ident for r in state['history'] for ident in r['train_image_ids']}
    if training_ids & {r['image']['id'] for r in validation}:
        raise ValueError('Validation photo reached optimizer')
    write(output/'scored_examples.json', records)
    write(output/'results.json', dict(schema='heel-refiner-results-v72', totals=totals, overall=overall,
             actual_optimizer_steps=state['step'], train_photos=32, validation_photos=16,
             synthetic_variants_per_validation_photo=5, validation_targets=overall['reference_points'],
             initial_mean_loss=float(np.mean([r['loss'] for r in state['history'][:20]])),
             final_mean_loss=float(np.mean([r['loss'] for r in state['history'][-20:]])),
             model_sha256=sha(path), input_upper_anchors='privileged_GT', actual_RTMW_comparison=False,
             validation_checkpoint_selection=False, independent_BJJ_test=False, persistent_ID_test=False,
             BJJ_training_steps=0, production_model_changed=False, clinical_results=None))
    for index in range(2):
        canvas = Image.new('RGB', (1440, 624), 'white'); draw = ImageDraw.Draw(canvas)
        for local, (rgb, record) in enumerate(previews[index*2:index*2+2]):
            y = local*312
            for column, (name, points, available) in enumerate((
                ('human target', record['target_xy'], [True]*8),
                ('synthetic SWAP input', record['baseline_xy'], record['baseline_available']),
                ('refiner (not BJJ result)', record['refined_xy'], [True]*8))):
                picture = Image.fromarray(rgb).resize((480, 288))
                marks = ImageDraw.Draw(picture)
                for j, (x, v) in enumerate(zip(points, available)):
                    if v:
                        px, py = x[0]*1.5, x[1]*1.5
                        color = '#ee3344' if j < 4 else '#00b7ea'
                        marks.ellipse((px-4, py-4, px+4, py+4), fill=color, outline='white')
                        marks.text((px+5, py), str(LOWER[j%4]), fill=color)
                canvas.paste(picture, (column*480, y+24))
                draw.text((column*480+8, y+6), f"{record['image_id']} | {name}", fill='black')
        dest = output/f'preview_{index+1:02d}.png'
        if not dest.exists():
            canvas.save(dest)
    result = read(output/'results.json')
    report = f"""# v72: RGB+포즈 관절 보정기 학습 파일럿

기존 모델 교체가 아닌 별도 보정기 학습 가능성 실험이다.
COCO train2017의 서로 다른 사진 32개로 학습하고, 별도 사진 16개에 5종 합성 오류를 적용했다.
이미지당 두 주석 인스턴스이며 실제 화면에 두 사람만 있다는 수동 검증은 하지 않았다.
사진 ID 단위 분리는 했지만 촬영 세션·선수 ID 독립성은 검증하지 않았다.
기존 COCO val2017 진단 자료와 BJJ 관절 답지는 optimizer에 넣지 않았다.

## 고정 학습 결과

- 실제 optimizer 업데이트: {state['step']}회. 최종 고정 스텝만 평가했다.
- 첫 20스텝 평균 손실: {result['initial_mean_loss']:.4f}; 마지막 20스텝: {result['final_mean_loss']:.4f}.
- 검증 대상: 16사진×5변형×8관절={overall['reference_points']}개. 독립 표본 640개라는 뜻은 아니다.
- RGB와 두 전신 히트맵, 전신 위치 요약을 입력한다. 출력 채널은 주석 슬롯별 해부학적 관절이다.
- 전체 자동 선수 검출·RTMW·지속 ID 추적·선택 적용기는 아직 이 실험에 포함하지 않았다.

| 합성 입력 | 기준 일치 | 보정 일치 | 회복 | 훼손 | 순증 | 정답 수 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for mode, value in totals.items():
        report += f"| {mode} | {value['baseline_hits']} | {value['refined_hits']} | {value['recovered']} | {value['damaged']} | {value['net_hits']} | {value['reference_points']} |\n"
    report += f"""
합계: {overall['baseline_hits']}→{overall['refined_hits']}/{overall['reference_points']}.
회복 {overall['recovered']}, 훼손 {overall['damaged']}, 순증 {overall['net_hits']}.
거리 문턱은 해당 GT 사람 박스 대각선의 5%이며 320×192 영상의 좌표를 사용했다.
누락 입력도 정답 분모에 포함했다. 위치+주석 슬롯+해부학적 좌우를 맞춘 지표다.

## 해석 제한

상체 조건은 가려지지 않은 사람 정답에서 왔고 하체 입력 오류도 사람이 만든 정답에서 합성했다.
따라서 실제 RTMW 오류나 주짓수 가림·소유권 일반화 성능은 아니다.
입력 good의 훼손이 있다면 보정기가 맞던 관절을 유지하지 못한다는 신호다.
학습 손실 감소나 합성 검증 증가는 실제 BJJ 개선의 증거로 쓰지 않는다.
가짜 정답을 사람 정답으로 승격하지 않았고 임상 부상/토크/예방 효과는 평가하지 않았다.
5종 오류의 균등 합성은 구현용 설정이며 PoseFix의 공식 오류 분포·학습을 재현한 것이 아니다.

## 다음 단계 조건

이 단계에서는 보정 적용 여부를 선택하지 않고 모든 관절을 재추정했다.
새 BJJ 학습/평가 그룹의 관절 답지와 실제 동결 모델 출력을 별도로 확보해야 한다.
그 자료에서 동일 보정기의 전면/선택 적용과 전신/하체 입력을 비교한다.
보정이 해로운 경우 기존 RTMW를 유지한다. 이번 모델은 운영 모델로 승격하지 않았다.

근거: [PoseFix](https://arxiv.org/html/1812.03595v2),
[COCO 주석 형식](https://cocodataset.org/#format-data),
[COCO 이용 조건](https://cocodataset.org/#termsofuse).
사진별 원본·Flickr·라이선스 출처는 packet.json에 있으며 공개 이미지 재배포 승인은 별도 확인 사항이다.
"""
    path = output/'report.md'
    raw = report.encode('utf-8')
    if path.exists() and path.read_bytes() != raw:
        raise ValueError('Do not rewrite frozen report')
    if not path.exists():
        path.write_bytes(raw)
    plan(output)
    write(output/'result_receipt.json', dict(files={n:sha(output/n) for n in
        ('results.json','scored_examples.json','report.md','preview_01.png','preview_02.png')},
        training_plan_sha256=sha(output/'training_plan.json'), optimizer_steps=state['step'],
        independent_test=False, model_promoted=False))
    print(overall, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--action', required=True, choices=('train','score'))
    parser.add_argument('--limit', default=SETTINGS['steps'], type=int); args = parser.parse_args()
    if args.action == 'train':
        lock = args.output/'.training.lock'
        with lock.open('x') as stream:
            stream.write('v72 bounded COCO training')
        try:
            train(args.output, args.limit)
        finally:
            lock.unlink()
    else:
        score(args.output)
