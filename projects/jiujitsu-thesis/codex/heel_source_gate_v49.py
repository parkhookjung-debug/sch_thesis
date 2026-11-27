"""Prospective title-only relevance gate for acquisition, never a motion label."""
from pathlib import Path
from heel_source_search_v49 import eligible, verify, acquire
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked


def relevance(meta):
    title = (meta.get('title') or '').lower()
    if not eligible(meta): return False
    if any(word in title for word in ('street fight', 'at-home', 'anti-aging', 'in your 40s', 'in your 50s',
        'guard hl', 'top 10', 'best of', 'interview', 'podcast')): return False
    return any(word in title for word in ('heel hook', 'heelhook', 'ankle lock', 'foot lock', 'footlock',
        'toe hold', 'kneebar', 'knee bar', 'leg lock', 'leglock', 'ashi', 'sankaku', 'saddle',
        '50/50', '50-50', '50 50', '50대50', '힐훅', '하체', '발목', 'chave de pe',
        'sparring', 'rolling', '스파링', 'treino'))


def run(root, base):
    parent = base/'cc_filtered'; original = verify(parent); discovery = read(parent/'discovery.json')
    out = base/'gated_acquisition'; out.mkdir(parents=True, exist_ok=True)
    for name in ('search', 'metadata', 'sources'): (out/name).mkdir(exist_ok=True)
    selected = []; excluded = []
    for row in discovery['candidates']:
        p = parent/'metadata'/(row['id']+'.json')
        if not p.exists(): continue
        meta = read(p)
        if meta['cc_signal'] and relevance(meta) and not row['prior_local_file']:
            selected.append(row); copy_checked(p, out/'metadata'/p.name)
        else: excluded.append(dict(video_id=row['id'], title=meta['title'],
            reason='prior file / title-only relevance exclusion / CC not verified'))
    write(out/'plan.json', dict(original, queries=[], download_budget=24,
        gate_code_sha256=sha(Path(__file__)), parent_plan_sha256=sha(parent/'plan.json'),
        title_gate_is_not_visual_verification=True, additional_gate='exclude clear non-motion/irrelevant titles; prioritize leg-state or rolling terms'))
    write(out/'discovery.json', dict(candidates=selected, metadata_selection=[r['id'] for r in selected],
        excluded=excluded, query_successes=0, independent_sources_verified=0,
        search_strata_are_not_labels=True))
    print(dict(acquisition_candidates=len(selected), title_exclusions=len(excluded)), flush=True)
    acquire(root, out)
    verify(parent)


if __name__ == '__main__':
    run(Path('D:/Assign/JIUJITSU'), Path('output/heel_source_search_v49'))
