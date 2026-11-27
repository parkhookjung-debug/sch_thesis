"""Audit RGB/pose input coverage and order sensitivity, not event performance."""
import argparse
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_rgb_features_v1 import ARMS,cosine_distance,l2_features


def stats(values):
    return dict(mean=float(np.mean(values)),p95=float(np.quantile(values,.95)),maximum=float(np.max(values)),minimum=float(np.min(values)))


def analyze(output,figure=True):
    plan=read(output/'inference_plan.json');receipt=read(output/'inference_receipt.json')
    if sha(output/'inference_plan.json')!=receipt['plan_sha256']:raise ValueError('Changed plan')
    for name,digest in receipt['arrays'].items():
        if sha(output/name)!=digest:raise ValueError('Changed array '+name)
    if sha(output/'pose_quality.json')!=receipt['pose_quality_sha256'] or sha(output/'window_index.json')!=receipt['window_index_sha256']:
        raise ValueError('Changed quality/index')
    for ref in receipt['cache']:
        if sha(output/'cache'/f"{ref['key']}.npz")!=ref['sha256']:raise ValueError('Changed feature cache')
    rgb=np.load(output/'rgb_features.npy',allow_pickle=False)
    pose=np.load(output/'pose_vectors.npy',allow_pickle=False)
    sequence=np.load(output/'pose_sequences.npy',allow_pickle=False);mask=np.load(output/'pose_masks.npy',allow_pickle=False)
    quality=read(output/'pose_quality.json');windows=read(output/'window_index.json');n=len(windows)
    if rgb.shape!=(n,3,512) or pose.shape!=(n,137) or sequence.shape!=(n,16,2,17,3) or mask.shape!=(n,16,2,17):raise ValueError('Wrong feature shapes')
    if not np.isfinite(rgb).all() or not np.isfinite(pose).all() or not np.isfinite(sequence).all():raise ValueError('Nonfinite inputs')
    if np.any(sequence[~mask]!=0):raise ValueError('Missing joints filled with predictions')
    for i,q in enumerate(quality):
        if q['generation_reset'] and (mask[i].any() or pose[i].any()):raise ValueError('Mixed-generation pose used')
        if bool(pose[i,-1])!=bool(mask[i].any()):raise ValueError('Pose usability mask differs')
    center=l2_features(rgb[:,0]);full=l2_features(rgb[:,1]);two=l2_features(np.concatenate((center,full),axis=1))
    matrices=dict(rgb_center=center,rgb_full_scene=full,rgb_two_views=two,pose_only=pose,
                  rgb_pose_fusion=np.concatenate((two,pose),axis=1))
    target=output/'comparison_inputs.npz'
    if target.exists():
        with np.load(target,allow_pickle=False) as previous:
            if set(previous.files)!=set(matrices) or any(not np.array_equal(previous[k],v) for k,v in matrices.items()):raise ValueError('Changed comparison matrices')
    else:
        with target.open('xb') as f:np.savez_compressed(f,**matrices)
    order_change=cosine_distance(rgb[:,1],rgb[:,2])
    neighbor={name:cosine_distance(rgb[1:,arm],rgb[:-1,arm]) for arm,name in enumerate(ARMS[:2])}
    estimated=sum(q['estimated_lower_joint_instances'] for q in quality)
    outside=sum(q['estimated_lower_joint_instances_outside_center_crop'] for q in quality)
    summary=dict(status='frozen_rgb_features_and_masked_comparison_inputs_ready',windows=n,
          rgb_feature_coverage={arm:dict(finite_nonzero_windows=int(np.count_nonzero(np.linalg.norm(rgb[:,i],axis=1)>0)),feature_dim=512) for i,arm in enumerate(ARMS)},
          pose_windows_with_usable_sequence=int(np.count_nonzero(mask.reshape(n,-1).any(1))),
          pose_windows_fully_missing_cache=sum(q['cached_input_frames']==0 for q in quality),
          pose_windows_generation_guarded=sum(q['generation_reset'] for q in quality),
          pose_windows_not_usable=int(np.count_nonzero(~mask.reshape(n,-1).any(1))),
          rgb_windows_preserved_when_pose_unusable=int(np.count_nonzero(~mask.reshape(n,-1).any(1))),
          shuffled_order_feature_cosine_distance=stats(order_change),neighbor_feature_cosine_distance={k:stats(v) for k,v in neighbor.items()},
          crop_diagnostic=dict(estimated_lower_joint_instances=estimated,estimated_outside_official_crop=outside,
                denominator='confidence-filtered predicted joints, repeated across overlapping windows; not GT visibility or accuracy',
                full_scene_geometric_frame_retention=True,full_scene_better_accuracy=None),
          comparison_input_shapes={k:list(v.shape) for k,v in matrices.items()},
          new_rgb_feature_examples=receipt['new_model_examples'],verification_repeat_max_abs_error=receipt['repeat_max_abs_error'],
          extraction_wall_s=receipt['extraction_wall_s'],inference_batch_total_s=receipt['inference_batch_total_s'],
          timing_scope=receipt['timing_scope'],cuda_peak_allocated_bytes=receipt['cuda_peak_allocated_bytes'],
          runtime=dict(torch=plan['torch'],torchvision=plan['torchvision'],device=plan['device'],device_name=plan['device_name']),
          model_source_url=plan['model_url'],model_sha256=plan['model_sha256'],training_steps=0,event_model_trained=False,
          semantic_event_detections=0,semantic_event_accuracy=None,notifications=[],clinical_warning=None,injury_probability=None,
          limitations=['One previously developed bout with referee finish context, not independent evaluation',
          'Order sensitivity is not proof of heel-grip or tap recognition',
          'Whole-scene representation may use referee, background, broadcast graphics or posture shortcuts',
          'Center crop can omit limbs; full scene reduces body-part pixel resolution',
          'The frozen native sampling rate is 12.5 fps, not the official reported 15 fps evaluation recipe',
          'Pair skeleton ownership and local physical identities remain unverified',
          'No domain event targets, independently verified event performance or training permission'])
    write(output/'summary.json',summary)
    report=['# RGB 영상 특징 추출 및 비교 입력 검증','',
       '이번 단계는 사전학습 R3D-18의 분류기를 제거하고 특징을 추출한 것이다. BJJ 그립/탭 분류기를 학습하거나 정확도를 평가한 결과가 아니다.','',
       f'16초 토넌–아오키 마무리 개발 구간의 {n}개 창에 중앙 크롭·전체 화면·시간 순서 섞기 3조건을 실행했다. 입력 창당 16프레임이며 실제 샘플링은 12.5fps다.',
       f'특징 추론 141예제와 동일 입력 재검증 3예제, 총 {receipt["new_model_examples"]}예제를 실제 실행했다. 추가 학습 0회, 새 포즈 추론 0회.','',
       '| 검증 내용 | 결과 |','|---|---:|',
       f'| 각 RGB 조건의 유효 특징 | {n}/{n} |',
       f'| 임시 ID 단절을 피한 포즈 시퀀스 사용 가능 | {summary["pose_windows_with_usable_sequence"]}/{n} |',
       f'| 포즈 캐시가 전혀 없는 창 | {summary["pose_windows_fully_missing_cache"]} |',
       f'| 임시 선수 ID 세대 변경으로 포즈를 보류한 창 | {summary["pose_windows_generation_guarded"]} |',
       f'| 포즈 사용 불가여도 유지한 RGB 창 | {summary["rgb_windows_preserved_when_pose_unusable"]} |',
       f'| 동일 입력 재실행 최대 차이 | {receipt["repeat_max_abs_error"]:.8f} |','',
       f'같은 프레임의 시간 순서를 섞었을 때 전체 화면 특징 cosine distance 평균 {order_change.mean():.6f}. 모델 특징이 순서에 반응한다는 입력 진단이지 탭/힐훅을 이해한다는 성능 증거가 아니다.',
       f'공식 중앙 크롭 밖에 위치한 하체 예측 관절 인스턴스 {outside}/{estimated}. 겹치는 창에서 반복된 예측 관절이므로 실제 관절 누락률이나 정확도로 해석하지 않는다.',
       '전체 화면 letterbox는 프레임을 보존하지만 손·뒤꿈치의 픽셀 해상도가 낮아진다. 더 좋은 탐지 성능을 보장하지 않으며, 관찰 영역의 고해상도 입력이 후속 과제다.','',
       '## 시간 모델 비교 입력',
       '중앙 RGB 512차원, 전체 화면 RGB 512차원, 두 RGB 입력 결합 1024차원, 포즈+관측 마스크 137차원, 두 RGB+포즈 1161차원을 저장했다.',
       '포즈가 없으면 포즈 값은 중립 0과 명시적 마스크로 표현하고 RGB 특징은 그대로 유지한다. 임시 ID가 바뀐 창을 하나의 선수 동작으로 연결하지 않는다.',
       '이 입력 결합은 학습된 융합 모델이 아니다. 새 도메인 라벨·이용 허가·독립 분할 없이 그립/탭 학습이나 성능 숫자를 생성하지 않는다.','',
       f'추출 wall time {receipt["extraction_wall_s"]:.3f}초, GPU 배치 추론 합 {receipt["inference_batch_total_s"]:.3f}초. 다운로드와 사전 입력 검사 제외, 첫 배치 포함. 이벤트 분류·추적 전체 지연이나 실시간 경고 성능이 아니다.','',
       '[R3D-18 공식 문서](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.r3d_18.html)의 모델과 전처리를 기준으로 사용했다. 설치 버전은 Torchvision '+plan['torchvision']+'이며 설치 소스 해시도 기록했다. 전체 화면·순서 대조군은 이번 실험의 변경 입력이다.','',
       '## 다음 구현',
       '같은 특징을 다른 경기/일반 공방 구간에도 적용하고, 전체 화면과 선수 상호작용 영역을 비교한다. 이벤트 학습 자료와 평가 분할을 확보한 뒤 공통 시간 헤드로 RGB 전용·포즈 전용·융합을 학습한다. 사용자에게 매번 좌표/구간 답안을 먼저 요구하지 않는다.','']
    text='\n'.join(report).encode('utf-8');file=output/'report.md'
    if file.exists() and file.read_bytes()!=text:raise ValueError('Frozen report changed')
    if not file.exists():file.write_bytes(text)
    if figure:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        times=np.array([(w['time_start_s']+w['time_end_s'])/2 for w in windows])
        fig,axes=plt.subplots(3,1,figsize=(11,7),sharex=True,constrained_layout=True)
        axes[0].plot(times[1:],neighbor['official_center'],color='#20759b',label='Official center crop')
        axes[0].plot(times[1:],neighbor['full_scene'],color='#bc473d',label='Full scene')
        axes[0].set_ylabel('Feature change');axes[0].legend(loc='upper left',frameon=False)
        axes[0].set_title('RGB feature diagnostics - NOT heel-hook/tap detections')
        axes[1].plot(times,order_change,color='#598343');axes[1].set_ylabel('Order-control\ncosine distance')
        coverage=mask.reshape(n,-1).mean(1)
        axes[2].step(times,coverage,where='mid',color='#555555',label='Usable observed pose fraction')
        axes[2].scatter(times[[q['generation_reset'] for q in quality]],[0]*summary['pose_windows_generation_guarded'],marker='x',color='#bc473d',label='Local identity reset: pose masked')
        axes[2].set_ylabel('Pose fraction');axes[2].set_ylim(-.05,1.05);axes[2].set_xlabel('Clip time (s); source starts at 458 s')
        axes[2].legend(frameon=False,loc='upper right')
        for ax in axes:ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
        fig.savefig(output/'feature_diagnostics.png',dpi=140);plt.close(fig)
    write(output/'analysis_receipt.json',dict(inference_receipt_sha256=sha(output/'inference_receipt.json'),
          summary_sha256=sha(output/'summary.json'),report_sha256=sha(output/'report.md'),
          comparison_inputs_sha256=sha(output/'comparison_inputs.npz'),script_sha256=sha(Path(__file__)),
          new_model_calls=0,training_steps=0,semantic_event_detections=0))
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--no-figure',action='store_true')
    a=p.parse_args();analyze(a.output,not a.no_figure)
