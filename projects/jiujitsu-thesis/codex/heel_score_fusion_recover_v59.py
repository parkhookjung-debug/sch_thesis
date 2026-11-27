"""Preserve a failed scoring attempt; reuse only identical completed inner heads."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked


def recover(old, new):
    a, b = read(old/'data_plan.json'), read(new/'data_plan.json')
    for key in ('protocol', 'units', 'targets', 'folds', 'inner', 'recheck_revision'):
        if a[key] != b[key]: raise ValueError('Identical scientific method and rows required')
    if sha(old/'attempt_code.py') != a['code_sha256']['heel_score_fusion_v59.py']:
        raise ValueError('Original failed code identity differs')
    receipts = sorted((old/'inner_heads').rglob('receipt.json')); copied = {}
    for path in receipts:
        receipt = read(path)
        if receipt['plan_sha256'] != sha(old/'data_plan.json'): raise ValueError('Prior model plan differs')
        target = new/'inner_heads'/path.parent.name; target.mkdir(parents=True, exist_ok=True)
        for name, digest in receipt['arrays'].items():
            if sha(path.parent/name) != digest: raise ValueError('Original trained head changed')
            copy_checked(path.parent/name, target/name)
        record = dict(receipt, plan_sha256=sha(new/'data_plan.json'), reuse_source_receipt=str(path.resolve()),
            reuse_source_receipt_sha256=sha(path), original_plan_sha256=sha(old/'data_plan.json'))
        write(target/'receipt.json', record); copied[path.parent.name] = sha(target/'receipt.json')
    write(new/'recovery_receipt.json', dict(reused_heads=len(receipts), copied=copied,
        old_plan_sha256=sha(old/'data_plan.json'), new_plan_sha256=sha(new/'data_plan.json'),
        additional_optimizer_steps=0, original_attempt_modified=False,
        reason='missing score import stopped first outer evaluation; completed inner fits unchanged'))
    print(dict(recovered=True, reused_heads=len(receipts), additional_optimizer_steps=0), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--old', type=Path, required=True); p.add_argument('--new', type=Path, required=True)
    a = p.parse_args(); recover(a.old, a.new)
