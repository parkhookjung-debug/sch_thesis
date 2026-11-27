"""Four-condition visual comparison; no omitted fourth panel or accuracy claim."""
from pathlib import Path
import math
from PIL import Image, ImageDraw
import rotation_occlusion_v1 as exp
from recovery_probe import read, digest, atomic_json


def render(rgb, conditions, columns=2):
    if not conditions or columns < 1 or columns > 4:
        raise ValueError('Nonempty conditions and 1..4 columns required')
    width, height = rgb.size
    rows = math.ceil(len(conditions)/columns)
    out = Image.new('RGB', (width*columns, (height+54)*rows), 'white')
    for index, (name, points) in enumerate(conditions.items()):
        pic = rgb.copy(); draw = ImageDraw.Draw(pic)
        for point in points:
            x, y = point['xy']; color = '#007d91' if point['owner'] == 0 else '#c45500'
            draw.ellipse((x-4, y-4, x+4, y+4), outline=color, width=2)
            draw.text((x+4, y), f"{point['owner']}:{point['kind'][0]}", fill=color, stroke_width=1, stroke_fill='white')
        x = (index%columns)*width; y = (index//columns)*(height+54)
        out.paste(pic, (x,y+54)); draw = ImageDraw.Draw(out)
        draw.text((x+8,y+8), name, fill='black')
        draw.text((x+8,y+28), 'AI candidates / side unknown / NOT ground truth or injury warning', fill='black')
    return out


def run(a):
    provenance, rest = exp.contract(a)
    manifest = read(a.output/'report_manifest.json')
    if manifest['contract'] != provenance:
        raise ValueError('Changed comparison provenance')
    for name, sha in manifest['files'].items():
        if digest(a.output/name) != sha:
            raise ValueError('Changed inference report')
    a.review_output.mkdir(parents=True, exist_ok=True)
    for index in exp.prior.SETTINGS['external_indices']:
        task = rest[-1]['tasks'][index]
        conditions = read(a.output/f'external_{index:03d}.json')['conditions']
        if list(conditions) != ['frozen_grouped', *exp.ARMS]:
            raise ValueError('Missing or reordered condition')
        rgb = Image.open(task['image']).convert('RGB')
        render(rgb, conditions).save(a.review_output/f'all_four_{index:03d}.jpg', quality=95)
        pair = {key: conditions[key] for key in ('frozen_grouped', 'module_augmented')}
        render(rgb, pair).save(a.review_output/f'before_after_{index:03d}.jpg', quality=95)
    summary = read(a.output/'summary.json'); fit = summary['training_fit_only']
    atomic_json(a.review_output/'review.json', dict(
        code_sha256=digest(Path(__file__)), summary_sha256=digest(a.output/'summary.json'),
        four_panel_renderer_replaces_truncated_legacy_preview=True,
        legacy_comparison_files_display_only_first_three_conditions=True,
        original_clean_fit_mse=fit['frozen_grouped']['clean']['partial_region_mse'],
        module_clean_fit_reduction_pct=100*(1-fit['module_clean']['clean']['partial_region_mse']/fit['head_clean']['clean']['partial_region_mse']),
        augmented_fit_reduction_pct=100*(1-fit['module_augmented']['augmented']['partial_region_mse']/fit['module_clean']['augmented']['partial_region_mse']),
        label='training fit only; synthetic variants are NOT an independent test',
        independent_accuracy=None, default_pipeline_changed=False,
        files={p.name:digest(p) for p in a.review_output.glob('*.jpg')}))
    print(read(a.review_output/'review.json'), flush=True)


if __name__=='__main__':
    parser=exp.defaults();parser.add_argument('--review-output',type=Path,default=Path('output/rotation_occlusion_review_v1'))
    run(parser.parse_args())
