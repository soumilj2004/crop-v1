# =============================================================================
# FILE: scripts/export_knowledge_base.py
#
# WHAT THIS FILE DOES (simple English):
#   Writes the Android app's copy of the treatment knowledge base.
#
#   The server reads knowledge/knowledge_base.py directly. The Android app runs
#   offline on a phone with no Python, so it reads the same data as a JSON file
#   bundled in the APK. This script is what produces that file, so the two can
#   never drift apart: tests/test_safety.py fails the build if the checked-in
#   JSON is not what this script would write today.
#
# HOW TO RUN (from the repository root):
#   python scripts/export_knowledge_base.py            # write the file
#   python scripts/export_knowledge_base.py --check    # fail if out of date
# =============================================================================

"""Exports the Python knowledge base to the Android app's JSON asset."""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from knowledge.knowledge_base import (  # noqa: E402
    RICE_KNOWLEDGE, WHEAT_KNOWLEDGE, DISEASE_KEY_MAP,
)
from knowledge.sources import get_source  # noqa: E402

OUT = REPO / "android/app/src/main/assets/knowledge_base.json"


# --- build -------------------------------------------------------------------
# Turns the Python objects into the plain JSON the Kotlin side expects.
def build() -> dict:
    diseases = {}
    for crop, kb in (("rice", RICE_KNOWLEDGE), ("wheat", WHEAT_KNOWLEDGE)):
        for key, info in kb.items():
            treatments = {}
            for stage, plan in info.treatments.items():
                treatments[stage.value] = {
                    "action": plan.action,
                    "chemical": plan.chemical,
                    "dosage": plan.dosage,
                    "timing": plan.timing,
                    "cultural": plan.cultural,
                    "withholds_spray": plan.withholds_spray,
                    "pre_harvest_interval_days": plan.phi_days,
                    "products": [
                        {
                            "name": p.name,
                            "registered_for": p.registered_for,
                            "dose": p.dose_lines(),
                            "pre_harvest_interval_days": p.phi_days,
                            "resistance_group": p.moa_group,
                            "note": p.note,
                            "source": p.source,
                        }
                        for p in plan.products
                    ],
                    "sources": plan.sources,
                }
            diseases[f"{crop}|{key}"] = {
                "display_name": info.display_name,
                "pathogen": info.pathogen,
                "type": info.disease_type.value,
                "symptoms": info.typical_symptoms,
                "spread_conditions": info.spread_conditions,
                "scouting_threshold": info.scouting_threshold,
                "do_not_use": [
                    {"name": d.name, "reason": d.reason, "source": d.source}
                    for d in info.do_not_use
                ],
                "treatments": treatments,
            }
    keys = sorted({
        p["source"] for d in diseases.values() for t in d["treatments"].values()
        for p in t["products"]
    } | {
        s for d in diseases.values() for t in d["treatments"].values()
        for s in t["sources"]
    } | {
        d2["source"] for d in diseases.values() for d2 in d["do_not_use"]
    })
    return {
        "class_map": DISEASE_KEY_MAP,
        "diseases": diseases,
        "sources": {
            k: {"citation": get_source(k).citation(), "kind": get_source(k).kind}
            for k in keys
        },
    }


# --- render ------------------------------------------------------------------
# One canonical text form, so the file on disk and the check compare equal.
def render() -> str:
    return json.dumps(build(), ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if the checked-in file is out of date")
    args = ap.parse_args()
    text = render()
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            print(f"{OUT} is out of date. Run: python {Path(__file__).name}")
            sys.exit(1)
        print(f"{OUT} is up to date.")
    else:
        OUT.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {OUT}")
