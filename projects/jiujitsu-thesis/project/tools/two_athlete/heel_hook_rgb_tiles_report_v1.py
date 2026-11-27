"""Audit full RGB tile retention, pooled inputs and representative previews."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from heel_hook_rgb_tiles_v1 import TILES, coverage, pooled_features
from heel_hook_rgb_features_v1 import l2_features, cosine_distance
from heel_setup_geometry_probe_v1 import read, sha, write


def analyze(inputs, output):
    windows = read(inputs / 'windows.json')
    source = read(inputs / 'input_plan.json')
    plan = read(output / 'inference_plan.json')
    receipt = read(output / 'inference_receipt.json')
    if sha(inputs / 'input_receipt.json') != plan['input_receipt_sha256'] or sha(output / 'inference_plan.json') != receipt['plan_sha256']:
        raise ValueError('Changed plan')
    for name, digest in receipt['arrays'].items():
        if sha(output / name) != digest:
            raise ValueError('Changed array')
    for window, ref in zip(windows, receipt['cache']):
        if window['key'] != ref['key'] or sha(output / 'cache' / (ref['key'] + '.npz')) != ref['sha256']:
            raise ValueError('Changed cache')
    tiles = np.load(output / 'tile_features.npy', allow_pickle=False)
    global_features = np.load(output / 'global_features.npy', allow_pickle=False)
    if tiles.shape != (74, 6, 512) or global_features.shape != (74, 512):
        raise ValueError('Unexpected dimensions')
    if not np.isfinite(tiles).all() or np.any(np.linalg.norm(tiles, axis=-1) <= 0):
        raise ValueError('Invalid tile features')
    normalized = l2_features(tiles.reshape(-1, 512)).reshape(tiles.shape)
    global_normalized = l2_features(global_features)
    dense = np.stack([pooled_features(f, [1 / 6] * 6) for f in tiles])
    ranked = np.stack([pooled_features(f, w['motion_priority']['weights']) for f, w in zip(tiles, windows)])
    matrices = dict(global_rgb=global_normalized, dense_pool=dense, motion_pool=ranked,
                    global_dense=np.concatenate((global_normalized, dense), axis=1),
                    global_motion=np.concatenate((global_normalized, ranked), axis=1),
                    retained_seven_views=np.concatenate((global_normalized[:, None], normalized), axis=1))
    path = output / 'comparison_inputs.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if set(old.files) != set(matrices) or any(not np.array_equal(old[k], v) for k, v in matrices.items()):
                raise ValueError('Frozen comparison inputs changed')
    else:
        with path.open('xb') as file:
            np.savez_compressed(file, **matrices)
    write(output / 'view_coordinates.json', dict(global_bounds=[0, 0, 640, 360],
          tile_bounds=[list(b) for b in TILES], order='global, T0,T1,T2,T3,T4,T5',
          coordinates_are_not_person_or_joint_labels=True))
    results = []
    for clip in source['clips']:
        indices = [i for i, w in enumerate(windows) if w['clip'] == clip['name']]
        rows = [windows[i] for i in indices]
        priority_fraction = [float(np.mean(coverage([TILES[t] for t in w['motion_priority']['selected']]) > 0)) for w in rows]
        results.append(dict(clip=clip['name'], windows=len(rows), source_group=clip['source_group'],
                            priority_statuses=dict(Counter(w['motion_priority']['status'] for w in rows)),
                            top_tiles_frequency=dict(Counter(t for w in rows for t in w['motion_priority']['selected'])),
                            priority_area_fraction_min=min(priority_fraction), priority_area_fraction_max=max(priority_fraction),
                            dense_geometric_pixel_coverage=1., semantic_accuracy=None))
    summary = dict(status='pose_independent_rgb_tiles_executed', windows=len(windows), clips=results,
                   source_bouts=len(set(c['source_group'] for c in source['clips'])),
                   new_unique_rgb_frames=source['unique_rgb_frames'], model_input_pixel_size=[112, 112],
                   retained_feature_shape=list(matrices['retained_seven_views'].shape),
                   dense_geometric_pixel_coverage=1., tile_linear_resize_gain_vs_full_scene=2.,
                   valid_tile_features=int(np.count_nonzero(np.linalg.norm(tiles, axis=-1) > 0)),
                   pose_inputs=0, pose_missing_windows_dropped=0, new_person_detection=False,
                   actual_model_examples=receipt['actual_model_examples'], global_examples_reused=receipt['reused_global_examples'],
                   repeat_max_abs_error=receipt['repeat_max_abs_error'], extraction_wall_s=receipt['extraction_wall_s'],
                   inference_batch_total_s=receipt['inference_batch_total_s'], timing_scope=receipt['timing_scope'],
                   pooled_representation_difference_mean=float(cosine_distance(dense, ranked).mean()),
                   comparison_input_shapes={k: list(v.shape) for k, v in matrices.items()},
                   training_steps=0, semantic_event_detections=0, semantic_accuracy=None,
                   clinical_warning=None, event_model_trained=False, user_labels_requested=0,
                   limitations=['Motion priority is not heel-hook, tap, human identity or verified foreground detection',
                                'Priority-only pooling omits some screen pixels; retain all seven views for future models',
                                'Dense tiles preserve image coordinates, not visibility of occluded anatomy or two-person identity',
                                'Six tiles increase encoder compute, and overlap can dilute pooled representations',
                                'One-window routing uses offline context, not validated realtime prevention',
                                'Two prior development bouts; no independent event GT or verified training permission'])
    write(output / 'summary.json', summary)
    lines = ['# 관절 좌표를 사용하지 않는 RGB 다중 영역 비교', '',
             '관절 좌표가 잘못 붙으면 확대 영역까지 잘못되는 문제에 대응해, RGB 영상만으로 6개 겹침 영역을 만들었다. 전체 화면과 6개 영역 특징을 모두 유지하고, 움직임 우선순위는 별도의 비교 입력으로만 사용한다.', '',
             '## 실제 실행',
             '- 기존 두 경기의 세 구간, 74개 창. 새 독립 테스트가 아니다.',
             '- 332개 샘플 원본 RGB 프레임을 별도 입력으로 복사했다. 이 입력 폴더에는 포즈 좌표·스켈레톤·선수 ID 파일이 없다.',
             '- 320×240 영역 6개가 640×360 화면을 완전히 덮는다. 각 영역은 모델의 112×112 입력에서 전체 화면 대비 선형 2배의 픽셀 배정을 받는다.',
             f"- 특징 추론 444예제와 동일 입력 반복 6예제, 실제 GPU {receipt['actual_model_examples']}예제. 전체 화면 RGB 특징 74개는 같은 원본·창·백본의 이전 결과를 검증 후 재사용했다.",
             '- 74×6=444개 영역 특징 모두 유효. 포즈 부족 때문에 제외한 창 0개. 새로운 선수 탐지나 선수 ID 추적을 수행한 것은 아니다.', '',
             '| 구간 | 창 | RGB 우선순위 적용 | 모든 영역의 기하적 화면 보존 | 우선순위 영역만 사용할 때 화면 비율 |',
             '|---|---:|---:|---:|---:|']
    for row in results:
        count = row['priority_statuses'].get('rgb_motion_priority_not_semantic', 0)
        lines.append(f"| {row['clip']} | {row['windows']} | {count} | 100% | {row['priority_area_fraction_min']:.0%}–{row['priority_area_fraction_max']:.0%} |")
    lines += ['', '화면 보존은 이미지 좌표 범위에 대한 검사다. 가린 발목을 복원하거나 힐훅을 정확히 인식했다는 뜻이 아니다. 우선순위 두 영역만으로 모든 동작을 보존할 수 없으므로 전체 화면과 6개 영역의 개별 특징을 항상 남긴다.', '',
              '## 비교 입력과 효율',
              '전체 화면 512D, 전체 영역 평균 512D, 광류 우선순위 평균 512D, 전체 화면+각 평균 1024D, 개별 7개 영역 7×512D를 저장했다. 평균과 가중 평균은 학습된 attention이나 이벤트 분류기가 아니다.',
              f"동일 입력 반복 최대 차이 {receipt['repeat_max_abs_error']:.8f}. 영역 추출 wall {receipt['extraction_wall_s']:.3f}초, GPU 배치 합 {receipt['inference_batch_total_s']:.3f}초. 광류 입력 준비·이전 전체 화면 특징·다운로드·사전 검사를 제외하며, 전체 이벤트 지연이나 이전 방식보다 빠르다는 근거가 아니다.",
              '한두 영역만 보는 방식보다 계산 비용이 커진다. 이번에는 누락 방지를 위해 모든 영역을 실제 처리했고, 저비용 우선순위 방식의 정확도/계산 절충은 동일 이벤트 분류기와 독립 정답으로 후속 평가해야 한다.', '',
              '## 이번에 확인한 것과 확인하지 못한 것',
              '관절 소유권이나 임시 ID에 의존하지 않는 입력을 마련했고, 관절 좌표 변경이 RGB 스케줄과 영역 선택에 영향을 주지 않는 회귀 테스트를 추가했다. 화면 전역의 다중 영역 특징은 포즈가 부족한 창에서도 유지된다.',
              '큰 움직임이 힐훅·탭을 뜻하지 않는다. 선수 상체·배경·카메라 움직임도 우선순위가 될 수 있고, 정적인 그립은 낮은 순위가 될 수 있다. 중앙 광류를 빼는 방법은 카메라 이동의 완전한 보정이 아니다.',
              '아직 힐훅/탭 분류 모델 학습·독립 정확도 평가·부상 경고는 수행하지 않았다. 다음의 핵심 병목은 이벤트 의미 학습이며, 입력만 계속 추가해 정확도가 증명된 것으로 보고하면 안 된다.', '',
              '## 참고 자료',
              '[OpenCV 공식 Farneback 광류 문서](https://docs.opencv.org/4.7.0/dc/d6b/group__video__track.html)의 구현을 사용했다. 타일별 잔차 우선순위와 보류 규칙은 개발용 설계이며 주짓수 검증 모델이 아니다.',
              '[SlowFast, ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/html/Feichtenhofer_SlowFast_Networks_for_Video_Recognition_ICCV_2019_paper.html)는 시간 정보에 대한 표현 경로를 다루는 참고 문헌이다. 이번에는 SlowFast를 구현·학습한 것이 아니라 기존 R3D-18 RGB 백본과 광류 입력 진단을 사용했다.',
              '공개 영상의 학습·재배포 허가는 아직 확인하지 않았다. 현재는 로컬 개발 추론만 수행하며, 전문가 답안이나 의사 라벨을 독립 정답으로 임의 승격하지 않는다.', '']
    raw = '\n'.join(lines).encode('utf-8')
    target = output / 'report.md'
    if target.exists() and target.read_bytes() != raw:
        raise ValueError('Frozen report changed')
    if not target.exists():
        target.write_bytes(raw)
    write(output / 'analysis_receipt.json', dict(inference_receipt_sha256=sha(output / 'inference_receipt.json'),
          summary_sha256=sha(output / 'summary.json'), report_sha256=sha(target),
          comparison_inputs_sha256=sha(path), view_coordinates_sha256=sha(output / 'view_coordinates.json'),
          script_sha256=sha(Path(__file__)), semantic_event_detections=0, new_model_examples=0))
    print({k: summary[k] for k in ('windows', 'valid_tile_features', 'pose_inputs', 'actual_model_examples')})


def preview(inputs, output):
    import cv2
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from torchvision.models.video import R3D_18_Weights
    from heel_hook_regions_probe_v1 import letterbox
    source = read(inputs / 'input_plan.json')
    windows = read(inputs / 'windows.json')
    selected = []
    for clip in source['clips']:
        rows = [w for w in windows if w['clip'] == clip['name']]
        selected.append(rows[len(rows) // 2])
    canvas = Image.new('RGB', (1076, 1040), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 18)
    title = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 22)
    draw.text((18, 12), 'RGB-only tile inputs - NOT heel-hook / tap predictions', font=title, fill='#222222')
    draw.text((18, 46), 'Fixed middle window per clip; all six tiles retained, top two shown', font=font, fill='#555555')
    for x, label in ((18, 'Raw + RGB-priority bounds'), (516, 'Priority 1 (112 x 112)'), (804, 'Priority 2 (112 x 112)')):
        draw.text((x, 76), label, font=font, fill='#222222')
    weights = R3D_18_Weights.KINETICS400_V1
    mean = torch.tensor(weights.transforms().mean).reshape(3, 1, 1)
    std = torch.tensor(weights.transforms().std).reshape(3, 1, 1)
    refs = []
    grid = None
    for ordinal, window in enumerate(selected):
        index = window['native_indices'][8]
        item = read(inputs / window['clip'] / 'rgb_index.json')[str(index)]
        path = inputs / window['clip'] / item['rgb_file']
        if sha(path) != item['rgb_sha256']:
            raise ValueError('Preview frame changed')
        bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.repeat(rgb[None], 16, axis=0)).permute(0, 3, 1, 2)
        images = []
        for x1, y1, x2, y2 in TILES:
            normalized = letterbox(tensor[:, :, y1:y2, x1:x2], weights)[:, 8]
            restored = ((normalized * std + mean).clamp(0, 1) * 255).round().to(torch.uint8)
            images.append(Image.fromarray(restored.permute(1, 2, 0).numpy()))
        selected_ids = window['motion_priority']['selected'][:2]
        y = 120 + ordinal * 304
        draw.text((18, y - 23), f"{window['clip']} | source {item['source_pts_s']:.2f}s | tiles {selected_ids}", font=font, fill='#555555')
        raw = Image.fromarray(rgb)
        raw_draw = ImageDraw.Draw(raw)
        for tile, color in zip(selected_ids, ('#36d67d', '#ffd240')):
            x1, y1, x2, y2 = TILES[tile]
            raw_draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=3)
        canvas.paste(raw.resize((480, 270)), (18, y))
        for tile, x in zip(selected_ids, (516, 804)):
            canvas.paste(images[tile].resize((270, 270), Image.Resampling.NEAREST), (x, y))
        refs.append(dict(window=window['key'], native_index=index, rgb_sha256=item['rgb_sha256'], priority_tiles=selected_ids))
        if window['clip'] == 'polaris_pair':
            grid = Image.new('RGB', (878, 680), '#ffffff')
            gd = ImageDraw.Draw(grid)
            gd.text((18, 12), 'Polaris: all six retained RGB regions (not detections)', font=title, fill='#222222')
            for tile, image in enumerate(images):
                x, gy = 18 + (tile % 3) * 288, 96 + (tile // 3) * 294
                gd.text((x, gy - 23), f'T{tile} {list(TILES[tile])}', font=font, fill='#555555')
                grid.paste(image.resize((270, 270), Image.Resampling.NEAREST), (x, gy))
            gd.text((18, 648), 'Screen coverage is not verified ankle visibility or player identity.', font=font, fill='#555555')
    draw.text((18, 1010), 'Motion priority can focus on torso/background; no joint coordinates or semantic labels.', font=font, fill='#555555')
    for name, image in (('rgb_tile_inputs.png', canvas), ('all_tiles_polaris.png', grid)):
        target = output / name
        if target.exists():
            with Image.open(target) as old:
                if not np.array_equal(np.asarray(old), np.asarray(image)):
                    raise ValueError('Frozen preview changed')
        else:
            image.save(target)
    write(output / 'preview_receipt.json', dict(selected=refs, selection='fixed middle window, no encoder scores',
          images={n: sha(output / n) for n in ('rgb_tile_inputs.png', 'all_tiles_polaris.png')},
          script_sha256=sha(Path(__file__)), new_model_examples=0, semantic_predictions=False))
    print('Actual RGB tile previews rendered; no model inference')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    (preview if args.preview_only else analyze)(args.inputs, args.output)
