# =============================================================================
# FILE: scripts/archive/check_splits.py
#
# WHAT THIS FILE DOES (simple English):
#   Prints the number of images in each rice/wheat split.
#
# ROLE: tiny check script used during development to print counts or
#       numbers. Not part of the app.
# =============================================================================

from pathlib import Path
BASE = Path(__file__).resolve().parents[2] / "data" / "split"
for crop in ['rice','wheat']:
    for split in ['train','val','test']:
        p = BASE / crop / split
        if p.exists():
            n = sum(1 for _ in p.rglob('*') if _.is_file())
            print(f'{crop}/{split}: {n}')
        else:
            print(f'{crop}/{split}: MISSING')
