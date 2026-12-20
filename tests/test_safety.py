"""Checks that unsafe or unregistered advice cannot come back.

Every one of these corresponds to a real defect that was found in the earlier
version of the knowledge base, so a failure here means a known mistake has been
reintroduced.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from knowledge.knowledge_base import (
    RICE_KNOWLEDGE, WHEAT_KNOWLEDGE, Stage,
)
from knowledge.sources import SOURCES
from recommend.engine import get_engine

REPO = Path(__file__).resolve().parents[1]
ANDROID_KB = REPO / "android/app/src/main/assets/knowledge_base.json"


def all_plans():
    """Every (key, stage, plan) in both crops."""
    for crop, kb in (("rice", RICE_KNOWLEDGE), ("wheat", WHEAT_KNOWLEDGE)):
        for key, info in kb.items():
            for stage, plan in info.treatments.items():
                yield f"{crop}|{key}", stage, plan


def all_products():
    for key, stage, plan in all_plans():
        for product in plan.products:
            yield key, stage.value, product


# ---------------------------------------------------------------- banned ----

def test_no_antibiotics_recommended():
    """Streptomycin and tetracycline are human antibiotics under a prohibition
    order for agricultural use. They must not appear in any plan."""
    for key, stage, plan in all_plans():
        text = " ".join(
            [plan.action, plan.chemical, plan.dosage, plan.timing]
            + plan.cultural
        ).lower()
        assert "strepto" not in text, (key, stage)
        assert "tetracycline" not in text, (key, stage)


def test_products_removed_in_the_audit_do_not_reappear():
    """Each of these was recommended by version 1 and failed the registration
    check. If one shows up in a plan again, this test fails the build."""
    banned = [
        "prothioconazole",      # not registered in India
        "fluquinconazole",      # not registered in India
        "silthiofam",           # not registered in India
        "azoxystrobin 23",      # not registered for rice as a single product
    ]
    for key, stage, plan in all_plans():
        text = (plan.chemical + " " + plan.dosage).lower()
        for name in banned:
            assert name not in text, f"{name} came back in {key} / {stage}"


def test_every_product_carries_a_citation_and_a_registration():
    for key, stage, product in all_products():
        assert product.source in SOURCES, (key, stage, product.name)
        assert product.registered_for, (key, stage, product.name)
        assert product.dose_per_ha, (key, stage, product.name)


def test_doses_stay_within_the_registered_maximum():
    """The specific error this check exists for: version 1 asked for 600 g/ha of
    tricyclazole 75% WP, about double the registered maximum of 400 g/ha."""
    limits = {
        "Tricyclazole 75% WP": 400,
        "Isoprothiolane 40% EC": 750,
        "Picoxystrobin 22.52% SC": 600,
        "Metiram 70% WG": 2000,
        "Ediphenphos 50% EC": 600,
        "Copper hydroxide 53.8% DF": 1500,
        "Copper sulphate pentahydrate 6% SC": 1000,
        "Propiconazole 25% EC": 500,
        "Kresoxim-methyl 44.3% SC": 500,
        "Thiamethoxam 25% WG": 100,
        "Imidacloprid 17.8% SL": 125,
        "Buprofezin 25% SC": 800,
    }
    seen = set()
    for key, stage, product in all_products():
        if product.name not in limits:
            continue
        seen.add(product.name)
        top = float(product.dose_per_ha.split()[0].split("-")[-1])
        assert top <= limits[product.name], (
            f"{product.name} in {key} / {stage} asks for {top}, above the "
            f"registered maximum {limits[product.name]}"
        )
    assert seen, "no per-hectare products were checked - has the KB changed shape?"


def test_no_foliar_product_for_the_two_diseases_that_have_none():
    """Loose smut lives inside the seed and crown rot inside the crown. Neither
    can be sprayed, at any stage."""
    for disease in ("loose_smut", "crown_root_rot"):
        for stage, plan in WHEAT_KNOWLEDGE[disease].treatments.items():
            if stage == Stage.NONE:
                continue
            assert plan.withholds_spray, (disease, stage)
            assert all("seed treatment" in p.name.lower() for p in plan.products), \
                (disease, stage)


def test_crown_rot_advises_irrigation_not_drainage():
    """Version 1 had this backwards: it advised draining the field. The yield
    loss comes from moisture and heat stress during grain fill."""
    for stage, plan in WHEAT_KNOWLEDGE["crown_root_rot"].treatments.items():
        text = " ".join(plan.cultural).lower()
        if stage == Stage.NONE:
            continue
        assert "irrigate" in text, stage
        assert "improve drainage" not in text, stage
        assert "avoid waterlogging" not in text, stage


# ------------------------------------------------------------- behaviour ----

def test_low_confidence_refuses_to_recommend_applying_anything():
    result = get_engine().get_recommendation("rice", "Blast", "early", 0.42)
    gate = result.advisory["confidence_gate"]
    assert gate["may_apply_treatment"] is False
    assert gate["decision"] == "too_low_to_act"
    assert result.advisory["spray_window"]["found"] is False
    assert any("too low" in c.lower() for c in result.caveats)


def test_middling_confidence_asks_for_symptom_confirmation():
    result = get_engine().get_recommendation("rice", "Blast", "early", 0.7)
    gate = result.advisory["confidence_gate"]
    assert gate["decision"] == "confirm_symptoms_first"
    assert gate["may_apply_treatment"] is True


def test_every_response_carries_sources_and_a_trace():
    result = get_engine().get_recommendation("wheat", "Leaf Rust", "mid", 0.9)
    assert result.advisory["sources"], "a response with no sources is not explainable"
    assert result.advisory["decision_trace"]
    assert result.advisory["limitations"]


def test_engineering_choices_are_marked_heuristic():
    """The cut-offs that are our choice, not a published figure, must say so in
    the response itself and not only in prose."""
    result = get_engine().get_recommendation("rice", "Blast", "early", 0.9)
    assert result.advisory["confidence_gate"]["heuristic"] is True
    assert result.advisory["infection_risk"]["heuristic"] in (True, False)


def test_tungro_gives_a_scouting_threshold_instead_of_a_risk_level():
    result = get_engine().get_recommendation("rice", "Tungro", "early", 0.9)
    assert result.risk_level.value == "unknown"
    assert "per hill" in result.advisory["scouting_threshold"]


# ------------------------------------------------------- android in step ----

def test_android_knowledge_base_is_up_to_date():
    """The phone's copy is generated from the Python one. If someone edits the
    Python side and forgets to re-export, this fails."""
    result = subprocess.run(
        [sys.executable, "scripts/export_knowledge_base.py", "--check"],
        cwd=REPO, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_android_treatments_match_server():
    android = json.loads(ANDROID_KB.read_text(encoding="utf-8"))["diseases"]
    for key, stage, plan in all_plans():
        entry = android[key]["treatments"][stage.value]
        assert entry["action"] == plan.action, (key, stage)
        assert entry["chemical"] == plan.chemical, (key, stage)
        assert entry["dosage"] == plan.dosage, (key, stage)
        assert entry["cultural"] == plan.cultural, (key, stage)
        assert entry["withholds_spray"] == plan.withholds_spray, (key, stage)


def test_android_knowledge_base_carries_no_antibiotics():
    text = ANDROID_KB.read_text(encoding="utf-8").lower()
    # The only mentions allowed are in the "do not use" entries and their reasons.
    diseases = json.loads(ANDROID_KB.read_text(encoding="utf-8"))["diseases"]
    for key, entry in diseases.items():
        for stage, treatment in entry["treatments"].items():
            blob = json.dumps(treatment).lower()
            assert "strepto" not in blob, (key, stage)
            assert "tetracycline" not in blob, (key, stage)
    assert "strepto" in text, "the do-not-use entry should still explain why"


def test_low_confidence_gives_no_product_or_dose_anywhere():
    for crop, disease in (("rice", "Blast"), ("rice", "Tungro"), ("wheat", "Leaf Rust")):
        result = get_engine().get_recommendation(crop, disease, "early", 0.59)
        assert result.treatment.chemical == "None"
        assert result.treatment.dosage == "N/A"
        assert result.advisory["stage_plan"]["products"] == []


def test_products_restricted_by_states_on_rice_say_so():
    flagged = set()
    for disease in ("Blast", "Tungro"):
        for stage in ("early", "mid"):
            result = get_engine().get_recommendation("rice", disease, stage, 0.9)
            assert any("basmati" in c for c in result.caveats)
            for p in result.advisory["stage_plan"]["products"]:
                assert "basmati" in (p["note"] or ""), p["name"]
                flagged.add(p["name"].split()[0])
    assert flagged == {"Tricyclazole", "Isoprothiolane", "Thiamethoxam",
                       "Imidacloprid", "Buprofezin"}
    wheat = get_engine().get_recommendation("wheat", "Leaf Rust", "early", 0.9)
    assert not any("basmati" in c for c in wheat.caveats)
