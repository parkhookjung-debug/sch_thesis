"""Recompute scoped prompt/diagnostic contracts without loading neural models."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from recovery_probe import read, digest, atomic_json
from two_only_refine import (CLIPS, ARMS, CODE, COMMIT, MODEL_HASH, SAM_HASH,
    load_packet, validate_dependency, upper_prompts, select_prompts, diagnostics)
from pose_mask_refine import mask_diagnostics


def audit(output, root):
    packet = load_packet(output, root)
    cp = {s:read(output/s/'checkpoint.json') for s in ('baseline', 'sam', 'masked')}
    shas = {s:validate_dependency(output/s) for s in cp}
    vendor = root/'data/derived/two_athlete/vendor/BBoxMaskPose'
    vendor_hashes = {str(p.relative_to(vendor)):digest(p) for p in sorted(vendor.rglob('*.py'))}
    for stage, checkpoint in cp.items():
        p = checkpoint['provenance']
        expected = SAM_HASH if stage == 'sam' else MODEL_HASH
        model = root/'data/derived/two_athlete/models'/('SAM-pose2seg_hiera_b+.pt' if stage == 'sam' else 'PMPose-s-1.0.0.pth')
        if p['packet'] != digest(output/'packet.json') or p['model'] != expected or digest(model) != expected:
            raise ValueError('Changed packet/model association')
        if p['vendor_commit'] != COMMIT or p['vendor_python'] != vendor_hashes:
            raise ValueError('Changed vendor source')
        if p['code'] != {n:digest(Path(__file__).with_name(n)) for n in CODE}:
            raise ValueError('Changed local experiment code')
    if cp['baseline']['provenance']['packages'] != cp['masked']['provenance']['packages']:
        raise ValueError('Pose arms used different packages')
    if cp['sam']['provenance']['dependencies'] != {'baseline':shas['baseline']} or cp['masked']['provenance']['dependencies'] != {'baseline':shas['baseline'], 'sam':shas['sam']}:
        raise ValueError('Changed stage dependency')
    counts = {arm:dict(target_slots=0, backbone_forwards=0, changed_inputs=0, sum_model_seconds=0.) for arm in ARMS}
    masks_count, withheld, encoder_count, decoder_count = 0, 0, 0, 0
    rows = {c:{a:[] for a in ARMS} for c in CLIPS}
    paired_costs = {c:{a:[] for a in ARMS} for c in CLIPS}
    for t in packet['tasks']:
        i = t['index']
        stages = {s:read(output/s/f'frame_{i:03d}.json') for s in cp}
        for r in stages.values():
            if r['index'] != i or r['clip'] != t['clip'] or r['frame'] != t['frame'] or r['boxes'] != [s['detector_box'] for s in t['slots']] or r['track_ids'] != [s['track_id'] for s in t['slots']]:
                raise ValueError('Changed paired identity/box input')
            if r['identity_verified'] or r['measurement_eligible'] or r['risk_warning'] is not None or r['independent_accuracy'] is not None:
                raise ValueError('Unsupported correctness or clinical approval')
        if not t['slots']:
            if any(r['status'] != 'no_current_pair_withheld' or r['conditions'] for r in stages.values()):
                raise ValueError('Pose invented without current pair')
            withheld += 1
            continue
        b, sam, masked = stages['baseline'], stages['sam'], stages['masked']
        values = dict(b['conditions'], **masked['conditions'])
        encoder_count += 1
        for arm in ARMS[1:]:
            s = sam['conditions'][arm]
            expected = [upper_prompts(x['current_rtmo']) for x in t['slots']] if arm == 'upper_mask' else [
                select_prompts(np.asarray(values['no_mask']['xy'][r]), np.asarray(values['no_mask']['fields']['keypoints_visible'][r]), 640, 360) for r in range(2)]
            if s['prompts'] != expected:
                raise ValueError('Changed prompt selection / used future frame')
            masks = np.stack([np.asarray(Image.open(output/'sam'/f'{arm}_{i:03d}_{r}.png'))//255 for r in range(2)]).astype(np.uint8)
            valid = bool((masks.sum((1, 2)) >= 16).all())
            if s['diagnostics'] != mask_diagnostics(masks) or s['valid_pair'] != valid:
                raise ValueError('Changed mask diagnostics')
            if not valid and values[arm]['status'] != 'empty_mask_pair_withheld':
                raise ValueError('Empty mask not withheld')
            masks_count += 2
            decoder_count += sum(bool(p['xy']) for p in expected)
        for arm, value in values.items():
            if value['status'] != 'predicted_unverified':
                continue
            xy = np.asarray(value['xy'])
            fields = {k:np.asarray(v) for k,v in value['fields'].items()}
            if xy.shape != (2, 23, 2) or not np.isfinite(xy).all() or any(v.shape != (2, 23) or not np.isfinite(v).all() or (v<0).any() or (v>1).any() for v in fields.values()):
                raise ValueError('Invalid probabilistic prediction')
            if not np.array_equal(fields['keypoint_scores'], fields['keypoints_oks']) or value['diagnostics'] != diagnostics(xy, fields, t):
                raise ValueError('Changed probabilistic semantics/diagnostics')
            counts[arm]['target_slots'] += 2
            counts[arm]['backbone_forwards'] += value['backbone_forwards']
            counts[arm]['sum_model_seconds'] += value['seconds']
            if arm != 'no_mask':
                counts[arm]['changed_inputs'] += sum(a != z for a,z in zip(value['input_sha256'], values['no_mask']['input_sha256']))
            rows[t['clip']][arm].append(value)
            cost = value['seconds']
            if arm != 'no_mask':
                cost += sam['image_encoder_seconds'] + sum(sam['conditions'][arm]['decoder_seconds'])
                if arm == 'visibility_mask':
                    cost += values['no_mask']['seconds']
            paired_costs[t['clip']][arm].append(cost)
    summary = read(output/'summary.json')
    if summary['stage_sha256'] != shas or summary['independent_accuracy'] is not None or summary['risk_warning'] is not None or summary['scope'] != CLIPS:
        raise ValueError('Changed report scope/association')
    for clip, conditions in rows.items():
        for arm, values in conditions.items():
            expected = dict(predicted_pairs=len(values), target_slots=2*len(values),
                in_image_knee_ankle=sum(v['diagnostics']['in_image_knee_ankle'] for v in values),
                model_visible_present_lower=sum(v['diagnostics']['model_visible_present_lower'] for v in values),
                near_same_named_lower=sum(v['diagnostics']['near_same_named_lower'] for v in values),
                median_own_upper_px=float(np.median([d['own_px'] for v in values for d in v['diagnostics']['upper_distance']])) if values else None,
                backbone_forwards=sum(v['backbone_forwards'] for v in values),
                median_model_batch_seconds=float(np.median([v['seconds'] for v in values])) if values else None)
            if summary['conditions'][clip][arm] != expected:
                raise ValueError('Changed report aggregate')
    return dict(observations=42, inferred_pairs=38, withheld_observations=withheld,
        clips=CLIPS, conditions=counts, sam_image_encodes=encoder_count,
        sam_prompt_decodes=decoder_count, masks_saved=masks_count,
        median_component_path_seconds={c:{a:float(np.median(x)) if x else None for a,x in v.items()} for c,v in paired_costs.items()},
        timing_excludes_detection_tracking_io=True, real_time_proven=False,
        two_visible_people_screening='developer raw-image review, not neural person-count guarantee',
        independent_accuracy=None, new_model_loads=0, new_model_forwards=0,
        protected_sha256=packet['protected'], stage_sha256=shas)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    args = p.parse_args()
    result = audit(args.output, args.root)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.audit, result)
    print(result)
