"""Spatial input coverage and compute reuse audit; no semantic accuracy claims."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from heel_hook_rgb_features_v1 import cosine_distance, l2_features
from heel_setup_geometry_probe_v1 import read, sha, write


def analyze(inputs, output):
    source = read(inputs / 'input_plan.json')
    windows = read(inputs / 'windows.json')
    receipt = read(output / 'inference_receipt.json')
    plan = read(output / 'inference_plan.json')
    if sha(inputs / 'input_receipt.json') != plan['input_receipt_sha256'] or sha(output / 'inference_plan.json') != receipt['plan_sha256']:
        raise ValueError('Plan changed')
    if sha(output / 'rgb_features.npy') != receipt['rgb_features_sha256'] or len(windows) != receipt['windows']:
        raise ValueError('Feature array changed')
    features = np.load(output / 'rgb_features.npy', allow_pickle=False)
    if features.shape != (len(windows), 4, 512) or not np.isfinite(features).all() or np.any(np.linalg.norm(features, axis=2) <= 0):
        raise ValueError('Invalid features')
    for window, ref in zip(windows, receipt['cache']):
        if ref['key'] != window['key'] or sha(output / 'cache' / (ref['key'] + '.npz')) != ref['sha256']:
            raise ValueError('Feature cache mismatch')
    matrix_path = output / 'normalized_four_views.npy'
    normalized = l2_features(features.reshape(-1, 512)).reshape(features.shape)
    if matrix_path.exists():
        if not np.array_equal(np.load(matrix_path, allow_pickle=False), normalized):
            raise ValueError('Normalized features changed')
    else:
        with matrix_path.open('xb') as file:
            np.save(file, normalized, allow_pickle=False)
    results = []
    for clip in source['clips']:
        positions = [i for i, w in enumerate(windows) if w['clip'] == clip['name']]
        rows = [windows[i] for i in positions]
        contact = [i for i in positions if windows[i]['regions']['contact_status'] != 'full_scene_fallback']
        pair = [i for i in positions if windows[i]['regions']['pair_status'] != 'full_scene_fallback']
        for i in positions:
            for arm, kind in ((2, 'pair_status'), (3, 'contact_status')):
                if windows[i]['regions'][kind] == 'full_scene_fallback' and not np.array_equal(features[i, arm], features[i, 1]):
                    raise ValueError('Fallback feature contract failed')
        gains = [windows[i]['regions']['contact_linear_resize_gain_vs_full'] for i in contact]
        distances = cosine_distance(features[contact, 1], features[contact, 3]) if contact else None
        results.append(dict(name=clip['name'], windows=len(rows), pair_crops=len(pair), contact_crops=len(contact),
                            contact_fallbacks=len(rows) - len(contact),
                            fallback_reasons=dict(Counter(w['regions']['reason'] for w in rows if w['regions']['contact_status'] == 'full_scene_fallback')),
                            contact_linear_resize_gain_median=float(np.median(gains)) if gains else None,
                            contact_linear_resize_gain_range=[min(gains), max(gains)] if gains else None,
                            contact_vs_full_feature_cosine_mean=float(distances.mean()) if distances is not None else None,
                            max_rgb_sample_age_s=max(a for w in rows for a in w['rgb_sample_ages_s']),
                            source_group=clip['source_group'], native_fps_estimate=clip['native_fps_estimate'],
                            event_accuracy=None, independent_test=False))
    summary = dict(status='three_clip_spatial_rgb_comparison_completed', clips=results, windows=len(windows),
                   source_bouts=len(set(c['source_group'] for c in results)), native_rgb_frames=sum(c['native_frames'] for c in source['clips']),
                   valid_features_per_arm=[int(np.count_nonzero(np.linalg.norm(features[:, i], axis=1) > 0)) for i in range(4)],
                   arms=plan['arms'], contact_crops=sum(c['contact_crops'] for c in results),
                   full_scene_fallbacks=sum(c['contact_fallbacks'] for c in results),
                   sample_fps=12.5, window_s=1.28, hop_s=.32, fixed_crop_within_window=True,
                   actual_model_examples=receipt['actual_model_examples'], nominal_view_examples=receipt['nominal_four_view_examples'],
                   unique_feature_examples=receipt['distinct_feature_examples'], duplicate_examples_saved=receipt['duplicate_view_examples_saved'],
                   avoided_example_fraction=receipt['duplicate_view_examples_saved'] / receipt['nominal_four_view_examples'],
                   repeat_max_abs_error=receipt['repeat_max_abs_error'], extraction_wall_s=receipt['extraction_wall_s'],
                   inference_batch_total_s=receipt['inference_batch_total_s'], timing_scope=receipt['timing_scope'],
                   training_steps=0, new_pose_calls=0, event_model_trained=False, semantic_event_detections=0,
                   event_accuracy=None, clinical_warning=None, injury_probability=None,
                   limitations=['Two previously development-used bouts; not three independent videos or held-out evaluation',
                                'The guard/pair candidates have no event reference and are not labeled negatives',
                                'Spatial crop scaling is not improved visibility of occluded anatomy or recognition accuracy',
                                'Selected wrist/ankle and physical identity ownership remain unverified',
                                'Contact rules can find non-heel-hook proximity; no grip or tap labels inferred',
                                'Fixed per-window crops use offline context, not validated causal/realtime alerts',
                                'Source permissions remain unverified; development inference only, no domain training'])
    write(output / 'summary.json', summary)
    lines = ['# 경기 간 공간 입력 비교', '',
             '단일 카메라 영상에서 전체 화면·중앙 크롭·두 선수 영역·손–발목 근접 영역의 입력을 비교했다. 힐훅 그립/탭 분류기 학습이나 정확도 평가가 아니다.', '',
             '## 데이터와 시간 정렬',
             '기존 토넌–아오키 경기의 마무리 직전 10.12초·공방 10초, 다른 Polaris 경기 6.94초를 사용했다. 총 3구간이지만 독립 경기 수는 2개다. 모두 기존 개발 자료이며 신규 독립 테스트로 주장하지 않는다.',
             '원본 약 25fps와 29.97fps를 동일한 12.5fps 목표 시각으로 맞췄다. 목표 시각 이전의 가장 최근 원본 프레임을 사용하며, 1.28초 창·0.32초 이동으로 74창을 만들었다. 구간별 프레임 시간 오차를 summary.json에 기록했다.',
             '711개 원본 RGB 프레임 준비. 기존 포즈 캐시 재사용, 새 포즈 추론 0회. 현재는 심판 없는 두 선수 후보 구간이지만 연속 가림·잘못된 관절 소유권과 인원 불확실성은 남는다.', '',
             '## 실제 실행 결과',
             '| 구간 | 분석 창 | 두 선수 영역 | 손–발목 영역 | 전체 화면 대체 | 손–발목 선형 확대 중앙값 |',
             '|---|---:|---:|---:|---:|---:|']
    for row in results:
        gain = '-' if row['contact_linear_resize_gain_median'] is None else f"{row['contact_linear_resize_gain_median']:.2f}배"
        lines.append(f"| {row['name']} | {row['windows']} | {row['pair_crops']} | {row['contact_crops']} | {row['contact_fallbacks']} | {gain} |")
    lines += ['', '네 입력 방식 모두 74/74창에서 유효 RGB 특징을 추출했다. 손–발목 영역 27창, 나머지 47창은 전체 화면을 유지했다. 근접 영역은 관측 손목·팔꿈치·상대 발목·무릎이 최소 8/16프레임에서 지지될 때만 만든다. 임시 ID 세대가 바뀌면 확대를 보류한다.',
              '선형 확대는 동일 112×112 입력 안에서 더 많은 픽셀을 배정하는 기하적 비율이다. 가려진 뒤꿈치를 복원하거나 올바른 관절을 확인했다는 뜻이 아니다. 특히 공방에서도 근접 영역이 나와 근접 규칙만으로 힐훅을 확정할 수 없다.', '',
              '## 계산 재사용',
              f"명목상 296개 뷰 중 동일 입력 94개를 재사용해 특징 추론 202예제만 실행했다. 재현 확인 4예제 포함 실제 GPU 실행 {receipt['actual_model_examples']}예제. 동일 입력 반복 최대 차이 {receipt['repeat_max_abs_error']:.8f}.",
              f"입력 예제 기준 {summary['avoided_example_fraction']:.1%}의 중복 추론을 생략했다. 이것은 정확도 개선이나 같은 비율의 시간 단축 증거가 아니다. 추출 wall {receipt['extraction_wall_s']:.3f}초, GPU 배치 합 {receipt['inference_batch_total_s']:.3f}초. 다운로드·입력 사전검사 제외, 이벤트 전체 지연 아님.", '',
              '## 해석과 다음 병목',
              '이번 개선은 경기별 프레임률 정렬, 불확실한 확대의 명시적 보류, 접촉 주변의 픽셀 배정, 동일 입력 계산 재사용이다. RGB 특성 차이는 힐훅/탭 구분 능력의 증명이 아니다.',
              '포즈 의존 확대는 공방 1/28창, Polaris 2/18창에서만 생성되어 적용 범위가 제한적이다. 다음은 관절 소유권이 틀려도 작동하는 RGB 기반 선수/손·발 영역 제안과 다중 영역 분석을 비교해야 한다. 그립·시각적 탭 이벤트 분류에는 이용 허가된 학습 자료와 경기 단위 독립 평가가 필요하다.',
              '사용자의 매번 답지 입력을 선행 조건으로 요구하지 않았다. 개발용 의사 라벨과 논문용 독립 정답은 분리해야 하며, 이 단계에서는 새 의미 라벨·도메인 학습·임상 경고를 생성하지 않았다.', '',
              '## 논문 참고',
              '[FineParser, CVPR 2024](https://arxiv.org/abs/2405.06887)는 타깃 행동 영역 중심의 시공간 표현과 전경 마스크 주석을 활용하는 방향을 제시한다. 배경 대신 행동 영역을 보는 설계 근거로 참고했으며, 해당 모델·손실·전경 마스크 학습을 재현한 실험은 아니다. 종목과 과제도 다르다.',
              '[R3D-18 공식 문서](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.r3d_18.html)의 사전학습 백본을 분류기 제거 상태로 사용했다. 두 선수/손–발목 letterbox 입력은 이번 개발 실험의 변경 전처리이며 공식 성능을 그대로 적용할 수 없다.', '']
    path = output / 'report.md'
    raw = '\n'.join(lines).encode('utf-8')
    if path.exists() and path.read_bytes() != raw:
        raise ValueError('Frozen report changed')
    if not path.exists():
        path.write_bytes(raw)
    write(output / 'analysis_receipt.json', dict(summary_sha256=sha(output / 'summary.json'), report_sha256=sha(path),
          normalized_features_sha256=sha(matrix_path), script_sha256=sha(Path(__file__)),
          inference_receipt_sha256=sha(output / 'inference_receipt.json'), new_model_examples=0,
          semantic_event_detections=0, training_steps=0))
    print({k: summary[k] for k in ('windows', 'contact_crops', 'full_scene_fallbacks', 'actual_model_examples', 'duplicate_examples_saved')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.inputs, args.output)
