"""Human COCO diagnostic with fixed denominators, not BJJ accuracy."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from heel_setup_geometry_probe_v1 import read, sha, write
from lower_owner_evaluate_v16 import candidates, evaluate, owner_map

SETTINGS = dict(hit_radius_px=10., secondary_radius_px=20., owner_limit_px=60.,
    owner_margin_px=12., upper_score_floor=.3, confidence_policy='positive finite lower response, not visibility calibrated',
    owner_mapping='GT upper torso used only to map per-image model slots, not production tracking',
    primary_visibility=2, side_specific=False, occluded_visibility=1,
    missed_pair='zero hits retained in denominator', independent_test=False, training_steps=0,
    not_claimed=['BJJ accuracy', 'clinical injury prediction', 'tracking ID performance', 'COCO AP', 'independent pretraining-free test'])


def method_score(row, people):
    pair = people if len(people) == 2 else []
    body = [dict(xy=p['xy'][:17], scores=p['scores'][:17]) for p in pair]
    anchors = {p['owner']:p['torso'] for p in row['people']}
    mapping = owner_map(body, anchors, SETTINGS['owner_limit_px'])
    pred = candidates(pair)
    results = {}
    for vis, name in ((2, 'visible'), (1, 'occluded_annotated')):
        gt = [g for p in row['people'] for g in p['points'] if g['visibility'] == vis]
        for radius in (10., 20.):
            for own in (False, True):
                key = f'{name}_{"owner" if own else "position"}_{int(radius)}px'
                results[key] = evaluate(gt, pred, mapping['mapping'], radius, own)
    triggered = []
    for i, g in enumerate(row['negatives']):
        if any(np.linalg.norm(np.asarray(g['xy'])-p['xy']) <= 10. for p in pred):
            triggered.append(i)
    return dict(scores=results, owner_mapping=mapping, predictions=pred, retained_people=len(people),
        pair_available=len(pair)==2, proxy_negative_count=len(row['negatives']),
        proxy_negative_triggered=triggered, proxy_negative_false_alarms=len(triggered))


def aggregate(rows):
    output = {}
    for method in ('rtmo', 'rtmw'):
        totals = defaultdict(lambda:dict(hits=0, reference_points=0))
        pair = mapping = negative = false = 0
        for row in rows:
            result = row['methods'][method]
            pair += result['pair_available']; mapping += result['owner_mapping']['mapping'] is not None
            negative += result['proxy_negative_count']; false += result['proxy_negative_false_alarms']
            for k, r in result['scores'].items():
                totals[k]['hits'] += r['hits']; totals[k]['reference_points'] += r['reference_points']
        output[method] = dict(images=len(rows), two_person_pairs=pair, mapped_pairs=mapping,
            scores={k:dict(v, hit_rate=v['hits']/v['reference_points'] if v['reference_points'] else None) for k,v in totals.items()},
            proxy_negative_count=negative, proxy_negative_false_alarms=false,
            proxy_negative_rate=false/negative if negative else None)
    return output


def panel(raw, points, title, mapping=None):
    out = Image.new('RGB', (640,395), 'white'); out.paste(raw, (0,35)); d=ImageDraw.Draw(out)
    d.text((12,12), title, fill='black')
    for g in points:
        x,y=g['xy']; y+=35
        owner = g.get('owner') if mapping is None else mapping.get(g.get('slot'))
        color = '#e02b39' if owner=='A' else '#0aa66a' if owner=='B' else '#edae17'
        d.ellipse((x-4,y-4,x+4,y+4), fill=color, outline='white', width=1)
        d.text((min(600,max(0,x+6)), min(378,max(35,y-7))), (owner or '?')+':'+g['kind'][0].upper(), fill=color, stroke_width=1,stroke_fill='black')
    return out


def run(output):
    packet = read(output/'packet.json'); screen=read(output/'scene_screen.json'); plan=read(output/'inference_plan.json')
    if screen['packet_sha256'] != sha(output/'packet.json') or plan['packet_sha256'] != sha(output/'packet.json') or plan['scene_screen_sha256'] != sha(output/'scene_screen.json'):
        raise ValueError('Frozen scoring inputs changed')
    included={r['key'] for r in screen['rows'] if r['two_visible_people']}; rows=[]; protected={}
    for row in packet['rows']:
        if row['key'] not in included:
            continue
        path=output/'inference'/(row['key']+'.json'); result=read(path)
        if result['plan_sha256'] != sha(output/'inference_plan.json') or result['image_sha256'] != row['image_sha256'] or sha(output/row['image']) != row['image_sha256']:
            raise ValueError('Inference or image contract changed')
        protected['inference/'+path.name]=sha(path)
        rows.append(dict(key=row['key'], stratum=row['stratum'], bbox_iou=row['bbox_iou'], methods={
            'rtmo':method_score(row,result['retained_people']), 'rtmw':method_score(row,result['wholebody'])}))
    summary=dict(schema='lower-aux-diagnostic-v25', settings=SETTINGS, selected_images=len(packet['rows']),
        excluded_by_raw_scene=len(packet['rows'])-len(rows), evaluated_images=len(rows),
        all=aggregate(rows), strata={s:aggregate([r for r in rows if r['stratum']==s]) for s in ('overlap','separated')},
        packet_sha256=sha(output/'packet.json'), scene_screen_sha256=sha(output/'scene_screen.json'),
        inference_plan_sha256=sha(output/'inference_plan.json'), cache_sha256=protected,
        scoring_code_sha256=sha(Path(__file__)), actual_model_calls=dict(
            rtmo=sum(read(output/k)['rtmo_calls'] for k in protected),
            rtmw_person_crops=sum(read(output/k)['rtmw_person_crops'] for k in protected)),
        model_improvement_proven=False, training_steps=0, clinical_results=None)
    write(output/'analysis.json', dict(summary=summary, rows=rows))
    report=output/'report'; report.mkdir(exist_ok=True)
    for row, scored in zip((r for r in packet['rows'] if r['key'] in included), rows):
        raw=Image.open(output/row['image']).convert('RGB')
        gt=[g for p in row['people'] for g in p['points'] if g['visibility']==2]
        image=Image.new('RGB', (1920,395),'white'); image.paste(panel(raw,gt,'COCO human visible joints (not BJJ)'),(0,0))
        for i, m in enumerate(('rtmo','rtmw'),1):
            result=scored['methods'][m]; mapping=result['owner_mapping']['mapping']
            if mapping is not None: mapping={int(k):v for k,v in mapping.items()}
            image.paste(panel(raw,result['predictions'],m.upper()+' automatic boxes; A/B mapping is diagnostic',mapping or {}),(640*i,0))
        image.save(report/(row['key']+'.png'))
    lines=['# V25: Human-annotation auxiliary diagnostic', '',
        'This is COCO development data, NOT an independent BJJ evaluation. No optimizer steps were run.',
        'GT torso anchors align per-image slots only. Left/right side and temporal ID continuity are not scored.',
        '10px is fixed on full-image 640x360 letterbox. Missing automatic pairs count as zero, not dropped.', '',
        '| Method | Pair / images | Visible location @10px | Visible owner+location @10px | Other-joint proxy alarms |',
        '|---|---:|---:|---:|---:|']
    for method,r in summary['all'].items():
        a=r['scores']['visible_position_10px']; b=r['scores']['visible_owner_10px']
        lines.append(f"| {method.upper()} | {r['two_person_pairs']}/{r['images']} | {a['hits']}/{a['reference_points']} | {b['hits']}/{b['reference_points']} | {r['proxy_negative_false_alarms']}/{r['proxy_negative_count']} |")
    lines += ['', 'No change to the current BJJ model or reviewer answers. All validation samples remain optimizer-blocked.',
        'Negatives are conservative GT-derived elbow/wrist proxies, not manually labeled nonjoint truth or exhaustive false-positive rate.',
        'BBox overlap is a selection stratum, not a validated contact/occlusion label.',
        'Images use recorded Flickr CC BY / CC BY-SA 2.0 license signals. Photographer rights/attribution must be checked before public redistribution.', '',
        '[COCO formats](https://cocodataset.org/#format-data) | [Terms](https://cocodataset.org/#termsofuse)',
        '[RTMO](https://arxiv.org/abs/2312.07526) | [RTMW](https://arxiv.org/abs/2407.08634)', '']
    content='\n'.join(lines).encode('utf-8'); path=report/'report.md'
    if path.exists() and path.read_bytes()!=content: raise ValueError('Report changed')
    if not path.exists(): path.write_bytes(content)
    print(summary['all'])
    return summary


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output)
