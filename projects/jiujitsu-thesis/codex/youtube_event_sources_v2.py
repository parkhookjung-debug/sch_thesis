"""Screen new sources and assemble attributed intake for a frozen diversity pilot."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from youtube_event_intake_v2 import CANDIDATES
from youtube_event_screen_v1 import screen
from small_expert_review_install_v1 import copy_checked


def copy_tree(source, target):
    for path in sorted(source.rglob('*')):
        if path.is_file():
            if path.suffix in ('.partial', '.lock'):
                raise ValueError('Incomplete source artifact')
            copy_checked(path, target / path.relative_to(source))


def assemble(phase, prior):
    for ident in CANDIDATES:
        root = phase / 'screen_runs' / ident
        if not root.exists():
            screen(phase / 'intake', root, dense_video=ident, step=4.)
        copy_tree(root / ident, phase / 'screen' / ident)
    for name in ('intake', 'screen'):
        copy_tree(prior / name, phase / name)
    write(phase / 'source_inventory.json', dict(new_video_ids=list(CANDIDATES),
          total_sources=5, source_urls={i: read(phase / 'intake' / i / 'receipt.json')['source_url']
          for i in ('OB5Z-2nZnzg', '7v9tVMKWzz4', *CANDIDATES)},
          prior_labels_sha256=sha(prior / 'inputs_native/weak_labels_snapshot.json'),
          independent_ground_truth=False, new_model_scores_used_for_label_selection=False))
    print('Three new native-PTS screens and two prior attributed sources assembled')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    args = parser.parse_args()
    assemble(args.phase, args.prior)
