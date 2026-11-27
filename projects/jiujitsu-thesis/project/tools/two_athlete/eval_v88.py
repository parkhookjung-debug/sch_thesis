"""v88: evaluation after box repair. Step 'merge' (.venv): point annotations + fixed boxes -> derived copy
(data/derived/two_athlete/eval_v88_merged_annotations). Then GT-box oracle on that copy (.venv-topdown, tag _v88), then
step 'eval' (.venv): same analysis as eval_v87 into data/derived/two_athlete/eval_v88_results."""
import json
import sys
from pathlib import Path

import box_fix_v88 as BF
import eval_v87 as E

if __name__ == '__main__':
    step = sys.argv[1]
    if step == 'merge':
        fixes = {}
        for head in BF.FIXES.glob('*/head.json'):
            _, c = BF.latest(head.parent); fixes[head.parent.name] = c['doc']
        merged, log = BF.merge(BF.load_points(), fixes); BF.write_merged(merged, log)
        print('merged groups', len(merged), 'boxes replaced', len(log))
    elif step == 'eval':
        E.OUT = E.D/'eval_v88_results'
        E.ROOTS = {k: v for k, v in E.ROOTS.items() if 'gtbox' not in k}
        tag = sys.argv[2] if len(sys.argv) > 2 else '_v88'  # gtbox outputs are frozen; a re-run after new frames uses a new tag
        E.ROOTS.update({'rtmw_gtbox' + tag: 'eval_inference_v77', 'dwpose_gtbox' + tag: 'eval_inference_v77'})
        import eval_v78 as e8
        orig = e8.load_slot
        e8.load_slot = lambda root, slot: orig(BF.MERGED, slot)
        E.main()
