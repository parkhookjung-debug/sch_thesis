"""Exploratory source-held triage; abstention is neither negative nor safety."""
import argparse
from pathlib import Path

import numpy as np

from heel_balanced_repeat_v37 import fit
from heel_guarded_residual_v47 import inputs
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read, sha, write

PROTOCOL = dict(schema='heel-selective-v48', seeds=[2701, 2702, 2703],
    variants=['teacher', 'confidence_080', 'confidence_090', 'confidence_095',
              'source_specialist_agreement', 'inner_source_threshold'],
    thresholds=[.5, .6, .7, .8, .9, .95, .99],
    inner_max_empirical_error=.15, inner_min_coverage=.25, inner_min_retained=10,
    inner_selection='largest worst-group coverage among feasible thresholds; lower threshold breaks ties',
    fallback='abstain all when no inner threshold is feasible',
    confidence='maximum uncalibrated binary softmax, ranking signal NOT reliability probability',
    specialists='one 512-to-2 balanced linear head per original BJJ source and seed',
    specialist_steps=100, new_heads=9, expected_optimizer_steps=900,
    calibration='cross-predict the two outer training sources using single-source specialists',
    outer_teacher='frozen v43 temporal_mean/add_contrast_BJJ source-held head',
    agreement='both train-source specialists AND outer teacher predict the same class',
    auxiliary_used=False, encoder_updates=0, teacher_updates=0, annotation_writes=0,
    independent_test=False, promoted_model=False, clinical_results=None,
    guarantee=None, paper_reproduction=False, future_context=True, realtime=False,
    score_unit='overlapping native-window centers; NOT independent examples or seconds',
    exploratory=True, gate_protocol_fixed_before_v48_outputs=True)


def confidence(logits):
    a = np.asarray(logits, np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
        raise ValueError('Finite binary logits required')
    gap = np.abs(a[:, 1] - a[:, 0])
    return 1. / (1. + np.exp(-gap))


def selective_metrics(y, prediction):
    y = np.asarray(y); p = np.asarray(prediction)
    if y.ndim != 1 or p.shape != y.shape or not np.isin(y, [-100, 0, 1]).all() or not np.isin(p, [-100, 0, 1]).all():
        raise ValueError('Matched binary truth and abstaining predictions required')
    known = y >= 0; kept = known & (p >= 0); rejected = known & (p == -100)
    matrix = [[int((known & (y == c) & (p == k)).sum()) for k in (0, 1, -100)] for c in (0, 1)]
    total = int(known.sum()); accepted = int(kept.sum())
    counts = [int((known & (y == c)).sum()) for c in (0, 1)]
    retained_counts = [int((kept & (y == c)).sum()) for c in (0, 1)]
    ratio = lambda a, b: float(a / b) if b else None
    return dict(known_centers=total, human_unknown_centers=int((~known).sum()),
        retained_centers=accepted, abstained_centers=int(rejected.sum()),
        coverage=ratio(accepted, total), retained_error=ratio(int((kept & (p != y)).sum()), accepted),
        confusion_truth_rows_prediction_negative_positive_abstain=matrix,
        class_counts=counts, class_coverage=[ratio(a, b) for a, b in zip(retained_counts, counts)],
        retained_false_positive=matrix[0][1], retained_false_negative=matrix[1][0],
        positive_abstentions=matrix[1][2], negative_abstentions=matrix[0][2],
        total_positive_not_automatically_detected=matrix[1][0] + matrix[1][2],
        automatic_positive_recall=ratio(matrix[1][1], counts[1]),
        abstention_is_safe=False, injury_probability=None)


def gated(logits, threshold):
    a = np.asarray(logits)
    c = confidence(a)
    if threshold is not None and (not np.isfinite(threshold) or not .5 <= threshold <= 1.):
        raise ValueError('Threshold must be None or in [.5, 1]')
    p = a.argmax(1).astype(np.int64)
    p[:] = -100 if threshold is None else p
    if threshold is not None: p[c < threshold] = -100
    return p


def agreement(base, experts):
    base = np.asarray(base); confidence(base)
    e = np.asarray(experts)
    if e.shape != (2, len(base), 2): raise ValueError('Two matched train-source experts required')
    for a in e: confidence(a)
    p = base.argmax(1).astype(np.int64)
    p[~np.all(e.argmax(2) == p[None, :], axis=0)] = -100
    return p


def audit_split(units, train, held):
    if not train or not held or len(set(train)) != len(train) or len(set(held)) != len(held):
        raise ValueError('Nonempty unique rows required')
    if any(i < 0 or i >= len(units) for i in train + held): raise ValueError('Invalid row')
    if set(train) & set(held): raise ValueError('Row leakage')
    if any(units[i]['domain'] != 'BJJ' for i in train + held): raise ValueError('BJJ only')
    if {units[i]['source_group'] for i in train} & {units[i]['source_group'] for i in held}:
        raise ValueError('Original source leakage')


def choose_threshold(calibration):
    """Only inner validation labels enter this function, never outer held truth."""
    if len(calibration) != 2 or len({c['group'] for c in calibration}) != 2:
        raise ValueError('Two distinct inner source validations required')
    candidates = []
    for threshold in PROTOCOL['thresholds']:
        groups = [dict(group=c['group'], metrics=selective_metrics(c['y'], gated(c['logits'], threshold))) for c in calibration]
        feasible = all(r['metrics']['retained_centers'] >= PROTOCOL['inner_min_retained'] and
            r['metrics']['coverage'] >= PROTOCOL['inner_min_coverage'] and
            r['metrics']['retained_error'] <= PROTOCOL['inner_max_empirical_error'] for r in groups)
        candidates.append(dict(threshold=threshold, feasible=feasible, groups=groups,
            worst_group_coverage=min(r['metrics']['coverage'] for r in groups)))
    eligible = [c for c in candidates if c['feasible']]
    best = max(eligible, key=lambda c: (c['worst_group_coverage'], -c['threshold'])) if eligible else None
    return dict(threshold=best['threshold'] if best else None, candidates=candidates,
        fallback_all_abstain=best is None, outer_labels_used=False,
        reliability_guarantee=False, final_teacher_calibration_validated=False,
        caveat='Inner specialists train on one source; final teacher trains on two. Gate transfer is unproven.')


def prepare(root, out):
    data, _, folds, teacher, protected = inputs(root)
    prior = root/'data/derived/two_athlete/heel_guarded_residual_v47'
    for p in prior.rglob('*'):
        if p.is_file(): protected[str(p)] = sha(p)
    x = data['x']['temporal_mean']; y = data['y']; units = data['units']
    groups = sorted(f['group'] for f in folds)
    source_rows = {g: [i for i, u in enumerate(units) if u['domain'] == 'BJJ' and u['source_group'] == g and y[i] >= 0] for g in groups}
    for g, tr in source_rows.items():
        held = [i for other, rows in source_rows.items() if other != g for i in rows]
        audit_split(units, tr, held)
        if set(y[tr]) != {0, 1}: raise ValueError('Both training classes required')
    out.mkdir(parents=True, exist_ok=True)
    write(out/'protocol.json', PROTOCOL)
    write(out/'plan.json', dict(protocol=PROTOCOL, folds=folds, source_rows=source_rows,
        targets=y.tolist(), units=units, protected=protected, teacher=str(teacher),
        feature_sha256=__import__('hashlib').sha256(x.tobytes()).hexdigest(),
        code_sha256={n: sha(Path(__file__).with_name(n)) for n in
            ('heel_selective_v48.py', 'heel_balanced_repeat_v37.py', 'heel_guarded_residual_v47.py')},
        source_counts={g: np.bincount(y[rows], minlength=2).tolist() for g, rows in source_rows.items()}))
    print(dict(prepared=True, new_heads=9, expected_optimizer_steps=900), flush=True)


def run(root, out):
    import torch
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    data, _, folds, teacher, _ = inputs(root); plan = read(out/'plan.json')
    if plan['protocol'] != PROTOCOL or read(out/'protocol.json') != PROTOCOL or plan['folds'] != folds or plan['targets'] != data['y'].tolist() or plan['units'] != data['units']:
        raise ValueError('Sealed protocol / source rows differ')
    for n, h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed code differs')
    def verify():
        if any(sha(Path(p)) != h for p, h in plan['protected'].items()): raise ValueError('Protected input changed')
    verify()
    x = data['x']['temporal_mean']; y = data['y']; units = data['units']
    if __import__('hashlib').sha256(x.tobytes()).hexdigest() != plan['feature_sha256']: raise ValueError('Features differ')
    groups = sorted(plan['source_rows']); summaries = []; updates = 0; gate_records = []
    for seed in PROTOCOL['seeds']:
        experts = {}
        for ordinal, group in enumerate(groups):
            tr = plan['source_rows'][group]
            held = [i for g in groups if g != group for i in plan['source_rows'][g]]
            audit_split(units, tr, held)
            job = out/'jobs'/str(seed)/str(ordinal); job.mkdir(parents=True, exist_ok=True)
            if (job/'receipt.json').exists():
                r = read(job/'receipt.json')
                if r['plan_sha256'] != sha(out/'plan.json') or r['train_indices'] != tr or r['held_indices'] != held:
                    raise ValueError('Checkpoint split differs')
                for n, h in r['arrays'].items():
                    if sha(job/n) != h: raise ValueError('Checkpoint changed')
                w = np.load(job/'weight.npy', allow_pickle=False); b = np.load(job/'bias.npy', allow_pickle=False)
                # Replay through the same Torch linear operation, not a different BLAS kernel.
                with torch.no_grad(): logits = torch.nn.functional.linear(torch.from_numpy(x[held]), torch.from_numpy(w), torch.from_numpy(b)).numpy()
                if not np.array_equal(logits, np.load(job/'logits.npy', allow_pickle=False)):
                    raise ValueError('Specialist replay differs')
            else:
                if (job/'started.json').exists(): raise ValueError('Incomplete fitting requires explicit audit, not silent retraining')
                write(job/'started.json', dict(plan_sha256=sha(out/'plan.json'), seed=seed, group=group))
                fitted = fit(x[tr], y[tr], x[held], seed)
                if fitted['steps'] != 100: raise ValueError('Fit step contract changed')
                for n in ('weight', 'bias', 'logits', 'predictions'): save_array(job/(n+'.npy'), fitted[n])
                write(job/'receipt.json', dict(plan_sha256=sha(out/'plan.json'), seed=seed, group=group,
                    train_indices=tr, held_indices=held, optimizer_steps=fitted['steps'],
                    train_class_weights=fitted['train_class_weights'], initial_sha256=fitted['initial_sha256'],
                    arrays={n+'.npy': sha(job/(n+'.npy')) for n in ('weight', 'bias', 'logits', 'predictions')}))
                logits = fitted['logits']; updates += fitted['steps']
            experts[group] = {i: logits[j] for j, i in enumerate(held)}
        per_variant = {v: [] for v in PROTOCOL['variants']}
        for ordinal, fold in enumerate(folds):
            tr = fold['training']['add_contrast_BJJ']; held = fold['held']; audit_split(units, tr, held)
            train_groups = [g for g in groups if g != fold['group']]
            if set(tr) != {i for g in train_groups for i in plan['source_rows'][g]}: raise ValueError('Teacher training scope differs')
            calibration = []
            for validation_group in train_groups:
                train_group = next(g for g in train_groups if g != validation_group)
                validation = plan['source_rows'][validation_group]
                audit_split(units, plan['source_rows'][train_group], validation)
                calibration.append(dict(group=validation_group, y=y[validation],
                    logits=np.stack([experts[train_group][i] for i in validation])))
            decision = choose_threshold(calibration)
            gate_records.append(dict(seed=seed, outer_group=fold['group'], calibration_groups=train_groups, **decision))
            job = teacher/'jobs'/str(seed)/'temporal_mean/add_contrast_BJJ'/str(ordinal)
            r = read(job/'receipt.json')
            if r['train_indices'] != tr or r['held_indices'] != held: raise ValueError('Teacher split differs')
            base = np.load(job/'logits.npy', allow_pickle=False)
            if not np.array_equal(base.argmax(1), np.load(job/'predictions.npy', allow_pickle=False)): raise ValueError('Teacher decision differs')
            e = np.stack([np.stack([experts[g][i] for i in held]) for g in train_groups])
            predictions = dict(teacher=base.argmax(1), confidence_080=gated(base, .8),
                confidence_090=gated(base, .9), confidence_095=gated(base, .95),
                source_specialist_agreement=agreement(base, e), inner_source_threshold=gated(base, decision['threshold']))
            for variant, pred in predictions.items():
                if not np.all((pred == -100) | (pred == base.argmax(1))): raise ValueError('Gate changed accepted class')
                record = dict(group=fold['group'], indices=held, predictions=pred.tolist(),
                    metrics=selective_metrics(y[held], pred))
                per_variant[variant].append(record)
        for variant, rows in per_variant.items():
            indices = [i for r in rows for i in r['indices']]; pred = [p for r in rows for p in r['predictions']]
            summaries.append(dict(seed=seed, variant=variant, pooled=selective_metrics(y[indices], pred), groups=rows))
    verify()
    total = sum(read(p)['optimizer_steps'] for p in (out/'jobs').rglob('receipt.json'))
    if total != 900: raise ValueError('Actual optimizer accounting differs')
    result = dict(protocol=PROTOCOL, summaries=summaries, gate_records=gate_records,
        optimizer_steps_total=total, encoder_updates=0, promoted_model=False)
    write(out/'comparison.json', result)
    write(out/'preservation_audit.json', dict(protected_files=len(plan['protected']), unchanged=True,
        annotation_writes=0, teacher_updates=0, optimizer_steps_total=total, independent_test=False))
    print(dict(complete=True, optimizer_steps_this_run=updates, optimizer_steps_total=total,
        annotation_writes=0, promoted_model=False), flush=True)


def report(out):
    result = read(out/'comparison.json'); plan = read(out/'plan.json')
    lines = ['# Source-Held Selective Diagnosis v48', '',
        'Exploratory development comparison, NOT independent confirmation or clinical validation.',
        'Abstention means human review needed, NEVER non-target or safe. All scores are overlapping centers, not seconds.', '',
        '| Variant | Seed | Auto coverage | Accepted error | FP | FN | Positive abstentions | Positive auto recall |',
        '| --- | --- | --- | --- | --- | --- | --- | --- |']
    fmt = lambda v: 'NA' if v is None else f'{100*v:.2f}%'
    for r in result['summaries']:
        m = r['pooled']
        lines.append(f"| {r['variant']} | {r['seed']} | {fmt(m['coverage'])} | {fmt(m['retained_error'])} | {m['retained_false_positive']} | {m['retained_false_negative']} | {m['positive_abstentions']} | {fmt(m['automatic_positive_recall'])} |")
    lines += ['', '## Per Source (Seed 2701)', '',
        '| Source | Variant | Coverage | Accepted error | Negative/positive auto coverage |',
        '| --- | --- | --- | --- | --- |']
    for r in result['summaries']:
        if r['seed'] != 2701: continue
        for g in r['groups']:
            m = g['metrics']; c = m['class_coverage']
            lines.append(f"| {g['group']} | {r['variant']} | {fmt(m['coverage'])} | {fmt(m['retained_error'])} | {fmt(c[0])}/{fmt(c[1])} |")
    lines += ['', '## Nested Gate Decisions', '']
    for r in result['gate_records']:
        lines.append(f"- Seed {r['seed']}, held {r['outer_group']}: threshold={r['threshold']}; all-abstain fallback={r['fallback_all_abstain']}.")
    lines += ['', '## Validity Limits', '',
        f"Source class counts [non-target, target]: `{plan['source_counts']}`.",
        'Only three original source groups, one model-assisted human reviewer, no independent test. No second-reviewer reliability.',
        'Do not infer injury, torque, tap, release, athlete ID or limb ownership accuracy from these results.',
        'Fixed 0.8/0.9/0.95 are uncalibrated softmax gates, NOT 80/90/95 percent reliable.',
        'Nested gate uses inner single-source specialists only; no outer answer enters threshold selection.',
        'The final two-source teacher differs from inner one-source models; threshold transfer is not established.',
        'Inner empirical error limits have no statistical safety guarantee: overlapping windows and source shift violate naive independent-sample interpretations.',
        'Abstaining every example yields NA error and zero coverage, NOT perfect accuracy.',
        'All variants are reported. No winning threshold or model is selected from outer results.',
        '900 actual head optimizer steps; zero encoder/teacher updates; human revisions preserved.', '',
        '## Primary References', '',
        '- [Geifman and El-Yaniv, Selective Classification (2017)](https://arxiv.org/abs/1705.08500): reject option motivates joint error/coverage reporting; not a reproduction of its risk-bound algorithm.',
        '- [Guo et al., Calibration (2017)](https://proceedings.mlr.press/v70/guo17a.html): motivates distinguishing softmax confidence from calibration; temperature scaling is NOT implemented here.',
        '- [Ovadia et al., Dataset Shift (2019)](https://arxiv.org/abs/1906.02530): motivates source-shift uncertainty audit; no conformal or clinical guarantee.', '']
    content = '\n'.join(lines)
    path = out/'report.md'
    if path.exists() and path.read_text(encoding='utf-8') != content: raise ValueError('Sealed report differs')
    if not path.exists(): path.write_text(content, encoding='utf-8')
    print(dict(report=str(path)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--action', choices=['prepare', 'run', 'report'], required=True)
    p.add_argument('--root', type=Path); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.action == 'report': report(a.output)
    elif a.action == 'prepare': prepare(a.root, a.output)
    else: run(a.root, a.output)
