"""Shared constants (no heavy imports) for v102+ DAM4SAM runs."""
from pathlib import Path
D = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
PROMPTS = {'dev': D/'nolabel_v97/prompts/dev', 'harmony': D/'nolabel_v97/prompts/harmony', 'holdout': D/'followup2_v100/prompts/holdout'}
BLOCK = {f'G{i}' for i in range(81, 89)}
