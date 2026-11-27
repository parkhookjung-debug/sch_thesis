"""v98: run the SAME frozen comparison models (docs/eval_models_v80.md) on the G71-G80 hold-out keyframes, by calling the
original inference functions with their path globals pointed at the hold-out packets (the original scripts are not modified).
RTMO->RTMW keyframe outputs already exist (holdout_infer_v96). Output: data/derived/two_athlete/holdout_v96/inference_v98/<model>/<group>.json.
Usage (each in its own venv, as for the main set):
  .venv-topdown  : eval_v98_holdout_infer.py rtmo_family        (rtmo_l + rtmo_dwpose)
  .venv-tracking : eval_v98_holdout_infer.py yolo
  .venv-vitpose  : eval_v98_holdout_infer.py vitpose
  .venv-maskpose : eval_v98_holdout_infer.py pmpose            (needs rtmo_l boxes first)
  .venv-bmp      : eval_v98_holdout_infer.py bmp
  .venv-topdown  : eval_v98_holdout_infer.py gtbox <annotations_root> <tag>   (diagnostic; only after human labels exist)
                   with <annotations_root> = data/annotations/holdout_v96 -> holdout groups, or a v98 merged annotation copy."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BASE = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
HD = BASE/'holdout_v96'
OUT = HD/'inference_v98'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    what = sys.argv[1]; OUT.mkdir(parents=True, exist_ok=True)
    if what in ('rtmo_family', 'yolo', 'gtbox'):
        import eval_infer_v77 as M
        M.KEY = HD; M.OUT = OUT
        if what == 'gtbox':
            ann = Path(sys.argv[2]); tag = sys.argv[3]
            M.gtbox(ann, tag)
        else:
            getattr(M, what)()
    elif what == 'vitpose':
        import eval_infer_v80_vitpose as M
        M.PACKETS = HD/'packets'; M.BOXES = OUT/'rtmo_l'; M.OUT = OUT/'vitpose_b'; M.main()
    elif what == 'pmpose':
        import eval_infer_v80 as M
        M.PACKETS = HD/'packets'; M.BOXES = OUT/'rtmo_l'; M.OUT = OUT/'pmpose_s'; M.main()
    elif what == 'bmp':
        import eval_infer_v80_bmp as M
        M.PACKETS = HD/'packets'; M.OUT = OUT/'bmp_v2'; M.main(0)
    else:
        raise SystemExit('unknown model')


if __name__ == '__main__':
    main()
