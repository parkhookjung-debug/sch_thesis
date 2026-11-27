"""Record actual PAVE-Net import attempts without installing into working envs."""
import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess


def run(root, output):
    if output.exists():
        raise FileExistsError('Audit already exists; preserve it')
    vendor = root / 'data/derived/two_athlete/vendor/PAVENet'
    commit = subprocess.check_output(['git', '-C', str(vendor), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != '3e55cd8560809cd0a0281f168710280dbd898e2f':
        raise ValueError('Unexpected PAVE revision')
    command = [str(root / '.venv-maskpose/Scripts/python.exe'), '-B', str(vendor / 'demo/video_inference.py'), '--help']
    attempts = []
    for mode in ('existing_mmcv2', 'author_vendored_mmcv1'):
        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        if mode == 'author_vendored_mmcv1':
            env['PYTHONPATH'] = os.pathsep.join(str(p) for p in
                (vendor / 'third_party/mmcv', vendor / 'third_party/mmdetection', vendor))
        completed = subprocess.run(command, env=env, cwd=root, capture_output=True, text=True, timeout=60)
        attempts.append({'mode': mode, 'command': command, 'returncode': completed.returncode,
                         'stdout': completed.stdout, 'stderr': completed.stderr})
    config = vendor / 'configs/PAVE/res50_num_frames_3_posetrack17.py'
    tree = ast.parse(config.read_text(encoding='utf-8'))
    bases = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == '_base_' for t in n.targets))
    payload = {'vendor_commit': commit, 'attempts': attempts,
               'base_config_paths': [{'declared': p, 'resolved': str((config.parent / p).resolve()),
                                      'exists': (config.parent / p).exists()} for p in bases],
               'compiler_on_path': {n: shutil.which(n) for n in ('cl', 'nvcc')},
               'inferences': 0, 'checkpoint_downloaded': False,
               'decision': 'defer_legacy_extension_build_and_run_detrpose_comparator',
               'not_claimed': ['PAVE accuracy failure', 'PAVE impossible on Windows', 'global compiler absence']}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=True)
    print(json.dumps({'attempt_returncodes': [a['returncode'] for a in attempts],
                      'base_config_paths': payload['base_config_paths'], 'output': str(output)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('data/derived/two_athlete/pave_preflight_v1/audit.json'))
    args = parser.parse_args()
    run(args.root.resolve(), args.output.resolve())
