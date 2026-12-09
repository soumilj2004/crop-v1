# =============================================================================
# FILE: scripts/check_crop.py
#
# WHAT THIS FILE DOES (simple English):
#   Prints how many images are in each crop-router split.
#
# ROLE: tiny check script used during development to print counts or
#       numbers. Not part of the app.
# =============================================================================

from pathlib import Path
SPLIT = Path('C:/CropGuardAI/cropguard_ai/data/split')
for s in ['train','val','test']:
    n = sum(1 for _ in (SPLIT/'crop'/s).rglob('*') if _.is_file())
    print(f'crop/{s}: {n}')