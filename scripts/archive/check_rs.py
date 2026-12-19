# =============================================================================
# FILE: scripts/archive/check_rs.py
#
# WHAT THIS FILE DOES (simple English):
#   Prints the per-epoch accuracy of the rice stage model.
#
# ROLE: tiny check script used during development to print counts or
#       numbers. Not part of the app.
# =============================================================================

import json
from pathlib import Path
p = Path(__file__).resolve().parents[2] / "models" / "rice_stage_history.json"
if p.exists():
    h = json.load(open(p))
    epochs = len(h['val_acc'])
    print(f'epochs: {epochs}')
    for i in range(epochs):
        print(f'Epoch {i+1}: train={h["train_acc"][i]:.4f} val={h["val_acc"][i]:.4f}')
