# =============================================================================
# FILE: scripts/archive/check_progress.py
#
# WHAT THIS FILE DOES (simple English):
#   Prints epochs trained and best validation accuracy of every model.
#
# ROLE: tiny check script used during development to print counts or
#       numbers. Not part of the app.
# =============================================================================

import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "models"
for f in BASE.glob("*_history.json"):
    h = json.load(open(f))
    epochs = len(h["val_acc"])
    best = max(h["val_acc"])
    name = f.name.replace("_history.json", "")
    print(f"{name}: {epochs} epochs, best={best*100:.1f}%")
