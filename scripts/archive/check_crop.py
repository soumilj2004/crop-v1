# =============================================================================
# FILE: scripts/archive/check_crop.py
#
# WHAT THIS FILE DOES (simple English):
#   Prints how many images are in each crop-router split.
#
# ROLE: tiny check script used during development to print counts or
#       numbers. Not part of the app.
# =============================================================================

from pathlib import Path
SPLIT = Path(__file__).resolve().parents[2] / "data" / "split"
for s in ['train','val','test']:
    n = sum(1 for _ in (SPLIT/'crop'/s).rglob('*') if _.is_file())
    print(f'crop/{s}: {n}')
