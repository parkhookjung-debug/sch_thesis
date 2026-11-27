"""v86 report: (1) error-type summary from judgements (RTMW only), (2) agreement between judgement and point-based
scoring (eval_v79, 5% threshold) on frames that have both. Usage:
  .venv\\Scripts\\python.exe -B tools\\two_athlete\\judge_report_v86.py [--judge DIR] [--points DIR] [--output DIR]"""
import argparse
import json
from pathlib import Path

import eval_v78 as e8
import judge_v86 as J

D = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')


def load_judge(root):
    out = {}
    for head in sorted(Path(root).glob('*/head.json')):
        rev = json.loads(head.read_text(encoding='utf-8'))['revision']
        out[head.parent.name] = json.loads((head.parent/'revisions'/f'{rev}.json').read_text(encoding='utf-8'))['review']
    return out


def main(judge_root, points_root, out):
    meta = json.loads((D/'segment_selection_v76/group_meta_v82.json').read_text(encoding='utf-8'))['groups']
    judged = {g: r for g, r in load_judge(judge_root).items() if any(f['review_status'] == 'complete' for f in r['frames'])}
    recs = [x for g, r in judged.items() for x in J.records(r, meta.get(g, {}).get('condition'), g)]
    summary = J.summarize(recs)
    points = {g: r for g, r in e8.load_slot(Path(points_root), 1).items()}
    agree = {}
    for g, r in judged.items():
        if g not in points or not any(f['review_status'] == 'complete' for f in points[g]['frames']): continue
        pred = json.loads((J.RTMW_ROOT/(g + '.json')).read_text(encoding='utf-8'))
        prow = J.point_rows_with_instance(points[g], pred, meta, g)
        both = {f['source_frame_index'] for f in r['frames'] if f['review_status'] == 'complete'} & \
               {f['source_frame_index'] for f in points[g]['frames'] if f['review_status'] == 'complete'}
        agree[g] = J.agreement_with_points({**r, 'frames': [f for f in r['frames'] if f['source_frame_index'] in both]},
                                           [p for p in prow if p['source_frame_index'] in both])
    res = dict(judged_groups=len(judged), judged_frames=sum(sum(f['review_status'] == 'complete' for f in r['frames']) for r in judged.values()),
               summary=summary, agreement_by_group=agree,
               note='RTMW only; judgement has no distance threshold; judges see model output (anchoring bias); point eval uses unordered within-athlete matching')
    out.mkdir(parents=True, exist_ok=True)
    (out/'judge_report.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    s = summary['all']
    lines = ['# v86 판정 집계 (RTMW, 사람 판정)', '', f"판정 그룹 {res['judged_groups']}, 프레임 {res['judged_frames']}, 판정 관절 {s['scored']}", '',
             f"맞음 비율: {s['correct_rate']:.3f}" if s['correct_rate'] is not None else '맞음 비율: -', f"유형: {s['outcomes']}", '',
             '| 가림 | 판정 관절 | 맞음 비율 |', '| --- | ---: | ---: |']
    for k, v in summary['by_occlusion'].items():
        cr = '-' if v['correct_rate'] is None else f"{v['correct_rate']:.3f}"
        lines.append(f"| {k} | {v['scored']} | {cr} |")
    lines += ['', '## 점 기준(5%)과 판정의 일치', '', '| 그룹 | 비교 관절 | 일치율 | κ | 맞음 비율(점) | 맞음 비율(판정) |', '| --- | ---: | ---: | ---: | ---: | ---: |']
    f = lambda v: '-' if v is None else f'{v:.3f}'
    for g, a in agree.items():
        lines.append(f"| {g} | {a['both_decidable']} | {f(a['exact_agreement'])} | {f(a['kappa'])} | {f(a['correct_rate_points'])} | {f(a['correct_rate_judge'])} |")
    (out/'judge_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--judge', type=Path, default=Path('D:/Assign/JIUJITSU/data/annotations/judge_v86'))
    a.add_argument('--points', type=Path, default=Path('D:/Assign/JIUJITSU/data/annotations/eval_v79'))
    a.add_argument('--output', type=Path, default=D/'judge_v86_report')
    x = a.parse_args(); main(x.judge, x.points, x.output)
