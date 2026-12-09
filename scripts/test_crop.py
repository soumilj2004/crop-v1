# =============================================================================
# FILE: scripts/test_crop.py
#
# WHAT THIS FILE DOES (simple English):
#   Quick check that the crop dataset loads.
#
# ROLE: tiny check script used during development to print counts or
#       numbers. Not part of the app.
# =============================================================================

import sys
sys.path.insert(0, 'C:/CropGuardAI/cropguard_ai/scripts')
from train_all import CropDataset, get_transforms
ds = CropDataset('train', get_transforms('val'))
print(f'Train samples: {len(ds)}')
ds2 = CropDataset('val', get_transforms('val'))
print(f'Val samples: {len(ds2)}')