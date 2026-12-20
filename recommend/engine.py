# =============================================================================
# FILE: recommend/engine.py
#
# WHAT THIS FILE DOES (simple English):
#   Turns a diagnosis into advice. It takes what the models saw (crop, disease,
#   stage, how confident they are) plus the weather, and answers five questions
#   in order:
#
#     1. CONFIDENCE GATE - is the diagnosis good enough to act on at all?
#        Below 60% it refuses to tell anyone to apply chemicals. Between 60%
#        and 80% it shows the plan but asks the farmer to confirm the symptoms
#        first. This is the most important step: a confident-sounding spray
#        recommendation off a bad photograph costs real money.
#
#     2. TREATMENT PLAN - the plan written for this disease AND this stage,
#        with every product's registered dose, its resistance-management group
#        and its pre-harvest interval, and a citation for each.
#
#     3. INFECTION RISK - how favourable the weather has actually been, worked
#        out over several days of hourly weather (see recommend/risk_models.py),
#        not from one instant.
#
#     4. URGENCY - what that adds up to: spray now, get ready, watch, or there
#        is nothing to spray.
#
#     5. SPRAY WINDOW - the next hours in which spraying is sensible at all
#        (see recommend/spray_window.py).
#
#   Everything new is returned in one extra `advisory` key. Every field the
#   older version returned is still returned, unchanged, so the web pages and
#   the Android app keep working.
#
#   HONESTY RULES BUILT INTO THIS FILE:
#     - Biological thresholds are cited; engineering choices are marked
#       "heuristic": true in the response itself, not only in prose.
#     - Every response carries its source list and a step-by-step decision
#       trace, so any piece of advice can be explained at a review.
#     - Where a disease cannot be rated from weather, the answer is "unknown"
#       with the reason - never an invented risk level.
# =============================================================================

"""CropGuard AI - recommendation engine."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from weather.client import WeatherData
from knowledge.knowledge_base import (
    STATE_RESTRICTION_NOTE,
    Stage, DiseaseType, TreatmentPlan, DiseaseInfo, Product, DoNotUse,
    RICE_KNOWLEDGE, WHEAT_KNOWLEDGE, DISEASE_KEY_MAP,
)
from knowledge.sources import describe_sources
from recommend.risk_models import (
    HourlyWeather, RiskAssessment, assess_infection_risk,
)
from recommend.spray_window import find_spray_window, describe_limits, delta_t


# ENGINEERING CHOICE, not a published figure: the confidence cut-offs. Reported
# as heuristic in every response that uses them.
CONFIDENCE_APPLY_MIN = 0.60     # below this, recommend applying nothing
CONFIDENCE_CONFIRM_MIN = 0.80   # below this, ask for symptom confirmation first


# --- RiskLevel ---------------------------------------------------------------
# The four possible risk levels shown to the farmer.
class RiskLevel(str, Enum):
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    UNKNOWN = "unknown"


# --- RecommendationResult ----------------------------------------------------
# Everything the engine returns. Every field up to `caveats` was in version 1
# and is unchanged; `advisory` is the only addition.
@dataclass
class RecommendationResult:
    crop: str
    disease_key: str
    disease_name: str
    pathogen: str
    disease_type: str
    typical_symptoms: List[str]
    stage: Optional[Stage]
    confidence: float
    risk_level: RiskLevel
    risk_reason: str
    treatment: TreatmentPlan
    weather: Optional[WeatherData]
    caveats: List[str]
    advisory: Dict = field(default_factory=dict)


RICE_CLASS_MAP = DISEASE_KEY_MAP["rice"]
WHEAT_CLASS_MAP = DISEASE_KEY_MAP["wheat"]


# --- _weather_snapshot -------------------------------------------------------
# The single current reading as a plain dict, or None. A missing value stays
# missing: nothing is substituted for it.
def _weather_snapshot(weather: Optional[WeatherData]) -> Optional[Dict]:
    if weather is None:
        return None
    return {
        "temperature_c": weather.temperature_c,
        "humidity_pct": weather.humidity_pct,
        "rainfall_mm": weather.rainfall_mm,
        "wind_kph": weather.wind_kph,
        "source": weather.source,
    }


# --- assess_weather_risk -----------------------------------------------------
# Kept for callers from version 1. The real work is in recommend/risk_models.py;
# this wrapper just maps the answer onto the old (level, reason) pair.
def assess_weather_risk(disease_key: str,
                        weather: Optional[WeatherData] = None,
                        hourly: Optional[HourlyWeather] = None):
    assessment = assess_infection_risk(disease_key, hourly,
                                      _weather_snapshot(weather))
    return RiskLevel(assessment.level), assessment.reason


# --- _confidence_gate --------------------------------------------------------
# Step 1. Decides whether the diagnosis may be acted on, and what the farmer
# should be asked to do first.
def _confidence_gate(confidence: float, disease_key: str) -> Dict:
    if disease_key == "healthy":
        return {
            "decision": "no_action_needed",
            "may_apply_treatment": False,
            "message": "The leaf looks healthy. Nothing to apply.",
            "thresholds": {"apply_minimum": CONFIDENCE_APPLY_MIN,
                           "confirm_minimum": CONFIDENCE_CONFIRM_MIN},
            "heuristic": True,
        }
    if confidence < CONFIDENCE_APPLY_MIN:
        decision, may_apply, message = "too_low_to_act", False, (
            f"The diagnosis is only {confidence:.0%} confident, which is too low "
            f"to recommend applying anything. Take another photograph of a "
            f"single leaf, filling the frame, in good light. If the diagnosis "
            f"stays uncertain, show the leaf to a local agricultural officer "
            f"before buying any chemical.")
    elif confidence < CONFIDENCE_CONFIRM_MIN:
        decision, may_apply, message = "confirm_symptoms_first", True, (
            f"The diagnosis is {confidence:.0%} confident, which is not certain. "
            f"Check the listed symptoms against your crop first, and only then "
            f"follow the plan below.")
    else:
        decision, may_apply, message = "proceed", True, (
            f"The diagnosis is {confidence:.0%} confident. Check the symptoms "
            f"match, then follow the plan below.")
    return {
        "decision": decision,
        "may_apply_treatment": may_apply,
        "message": message,
        "thresholds": {"apply_minimum": CONFIDENCE_APPLY_MIN,
                       "confirm_minimum": CONFIDENCE_CONFIRM_MIN},
        "heuristic": True,
        "note": "These cut-offs are an engineering choice, not a measured "
                "figure, and the model's confidence scores are not calibrated.",
    }


# --- _product_payload --------------------------------------------------------
# One product, with its dose expressed every way a farmer may need it.
def _product_payload(product: Product) -> Dict:
    return {
        "name": product.name,
        "registered_for": product.registered_for,
        "dose": product.dose_lines(),
        "pre_harvest_interval_days": product.phi_days,
        "resistance_group": product.moa_group,
        "note": product.note,
        "source": product.source,
    }


# --- _held_back_plan ---------------------------------------------------------
# What is returned instead of a treatment when the diagnosis is too uncertain.
def _held_back_plan() -> TreatmentPlan:
    return TreatmentPlan(
        action="Do not apply anything yet - the diagnosis is too uncertain",
        timing="After the diagnosis is confirmed",
        cultural=["Photograph one leaf again, filling the frame, in good light",
                  "If it stays uncertain, show the leaf to a local agricultural "
                  "officer before buying any chemical"],
        withholds_spray=True,
    )


# --- _urgency ----------------------------------------------------------------
# Step 4. What the risk and the plan add up to.
def _urgency(risk: RiskAssessment, plan: TreatmentPlan,
             stage: Optional[Stage], gate: Dict) -> Dict:
    if not gate["may_apply_treatment"]:
        return {"priority": "confirm_diagnosis",
                "message": "Confirm what the disease is before doing anything else."}
    if plan.withholds_spray:
        return {"priority": "no_spray_available",
                "message": "There is no spray to apply for this case. The actions "
                           "listed are the ones that work."}
    if risk.level == "high":
        return {"priority": "act_now",
                "message": "The weather has been favourable for infection. Treat "
                           "at the next suitable spray window rather than waiting."}
    if risk.level == "moderate":
        return {"priority": "prepare",
                "message": "Conditions are partly favourable. Have the product "
                           "ready and check the crop every two or three days."}
    if risk.level == "unknown":
        return {"priority": "scout",
                "message": "The weather cannot tell you the risk for this one. Go "
                           "and look at the crop, and count what needs counting."}
    return {"priority": "monitor",
            "message": "Conditions have not favoured infection. Keep watching; "
                       "treat only if the disease spreads."}


# --- RecommendationEngine ----------------------------------------------------
class RecommendationEngine:
    """Generates treatment recommendations from a diagnosis plus weather."""

    def __init__(self):
        self.rice_kb = RICE_KNOWLEDGE
        self.wheat_kb = WHEAT_KNOWLEDGE
        self.rice_map = RICE_CLASS_MAP
        self.wheat_map = WHEAT_CLASS_MAP

    # --- RecommendationEngine.get_recommendation ----------------------------
    # The whole pipeline. Signature unchanged from version 1 apart from the
    # optional `hourly` series.
    def get_recommendation(
        self,
        crop: str,
        disease_class: str,
        stage: Optional[str],
        confidence: float,
        weather: Optional[WeatherData] = None,
        hourly: Optional[HourlyWeather] = None,
    ) -> RecommendationResult:
        """
        Args:
            crop: "rice" or "wheat"
            disease_class: model output class, e.g. "Blast"
            stage: "early", "mid", "late", or None
            confidence: model confidence, 0-1
            weather: the single current reading, if any
            hourly: hourly series (past and forecast), if any
        """
        crop = crop.lower()
        if crop == "rice":
            kb, class_map = self.rice_kb, self.rice_map
        elif crop == "wheat":
            kb, class_map = self.wheat_kb, self.wheat_map
        else:
            raise ValueError(f"Unsupported crop: {crop}")

        kb_key = class_map.get(disease_class)
        if not kb_key:
            raise ValueError(f"Unknown disease class for {crop}: {disease_class}")
        disease_info: DiseaseInfo = kb[kb_key]
        trace: List[str] = [f"Model says {crop} / {disease_class} "
                            f"({confidence:.0%} confident)."]

        # ---- stage ---------------------------------------------------------
        if disease_class == "Healthy" or kb_key == "healthy":
            stage_enum = Stage.NONE
        elif stage:
            try:
                stage_enum = Stage(stage.lower())
            except ValueError:
                stage_enum = Stage.MID   # fallback for an unexpected label
                trace.append(f"Stage {stage!r} not recognised; used the mid-stage "
                             f"plan.")
        else:
            stage_enum = None

        # ---- treatment plan for this disease AND stage ----------------------
        if stage_enum is not None:
            fallback = Stage.NONE if stage_enum == Stage.NONE else Stage.MID
            treatment = disease_info.treatments.get(
                stage_enum, disease_info.treatments[fallback])
            if stage_enum != Stage.NONE:
                trace.append(f"Using the {stage_enum.value}-stage plan.")
        else:
            treatment = disease_info.treatments.get(
                Stage.MID, disease_info.treatments[Stage.NONE])
            trace.append("No stage was available; used the mid-stage plan as "
                         "general guidance.")

        # ---- step 1: confidence gate ----------------------------------------
        gate = _confidence_gate(confidence, kb_key)
        trace.append(f"Confidence gate: {gate['decision']}.")

        # Below the cut-off the plan itself is held back, so that no page or app
        # reading the older fields can show a dose for an uncertain diagnosis.
        if gate["decision"] == "too_low_to_act":
            treatment = _held_back_plan()
            trace.append("Treatment plan held back until the diagnosis is confirmed.")

        # ---- step 3: infection risk -----------------------------------------
        snapshot = _weather_snapshot(weather)
        if kb_key == "healthy":
            risk = assess_infection_risk("healthy")
        else:
            risk = assess_infection_risk(kb_key, hourly, snapshot)
        risk_level = RiskLevel(risk.level)
        trace.append(
            f"Infection risk {risk.level} by the {risk.method} model"
            + (f" over {risk.days_assessed} days." if risk.days_assessed
               else ".")
        )

        # ---- step 4: urgency -------------------------------------------------
        urgency = _urgency(risk, treatment, stage_enum, gate)
        trace.append(f"Urgency: {urgency['priority']}.")

        # ---- step 5: spray window -------------------------------------------
        if treatment.withholds_spray or not gate["may_apply_treatment"]:
            window = None
            trace.append("No spray window worked out: there is nothing to spray.")
        else:
            window = find_spray_window(hourly)
            trace.append("Spray window: "
                         + ("found." if window.found else "none in the next 48 h."))

        # ---- caveats (version 1 behaviour, kept) -----------------------------
        caveats: List[str] = []
        if stage_enum is not None and stage_enum != Stage.NONE:
            caveats.append(
                "Severity stage is estimated from heuristic image analysis (HSV "
                "lesion ratio), not expert-annotated ground truth. Treat as "
                "indicative only."
            )
        elif stage_enum is None:
            caveats.append(
                "Automatic severity staging is not available for rice -- this is "
                "general guidance for the disease, not adjusted for how advanced "
                "it is. See README for why."
            )
        if disease_info.disease_type == DiseaseType.VIRAL:
            caveats.append("No antiviral treatment exists; management is 100% "
                           "vector control.")
        if disease_info.disease_type in (DiseaseType.SEEDBORNE_FUNGAL,
                                        DiseaseType.SOILBORNE_FUNGAL):
            caveats.append(
                "No effective in-season foliar treatment exists. Control is via "
                "seed treatment (next season) and cultural practices."
            )
        if not gate["may_apply_treatment"] and kb_key != "healthy":
            caveats.append(gate["message"])
        if any(STATE_RESTRICTION_NOTE in (p.note or "") for p in treatment.products):
            caveats.append("Growing basmati, or rice for export? "
                           + STATE_RESTRICTION_NOTE.replace("this product", "products in this plan")
                           .replace("buying it", "buying"))
        if treatment.phi_days:
            caveats.append(
                f"Do not spray within {treatment.phi_days} days of harvest with "
                f"the product that has the longest waiting period in this plan."
            )
        caveats.append(
            "Doses are the Indian registrations (CIB&RC) for this crop and "
            "disease. The product label is the legal authority: read it, and "
            "confirm with a local agricultural officer before applying anything."
        )

        # ---- the additive advisory ------------------------------------------
        source_keys = (list(treatment.sources)
                       + list(risk.sources)
                       + ([disease_info.spread_conditions_source]
                          if disease_info.spread_conditions_source else [])
                       + (list(window.sources) if window and window.found else []))
        advisory = {
            "confidence_gate": gate,
            "stage_plan": {
                "stage": stage_enum.value if stage_enum else None,
                "action": treatment.action,
                "timing": treatment.timing,
                "withholds_spray": treatment.withholds_spray,
                "products": [_product_payload(p) for p in treatment.products],
                "pre_harvest_interval_days": treatment.phi_days,
                "cultural": treatment.cultural,
            },
            "infection_risk": {
                "level": risk.level,
                "reason": risk.reason,
                "method": risk.method,
                "days_assessed": risk.days_assessed,
                "favourable_days": risk.favourable_days,
                "notes": risk.notes,
                "heuristic": risk.heuristic,
            },
            "urgency": urgency,
            "spray_window": (
                {
                    "found": window.found,
                    "start_time": window.start_time,
                    "hours": window.hours,
                    "reason": window.reason,
                    "conditions": window.conditions,
                    "rejected_examples": window.rejected_examples,
                    "limits": describe_limits(),
                    "heuristic": window.heuristic,
                } if window else {
                    "found": False,
                    "reason": "Not applicable: there is no spray to apply for "
                              "this case.",
                }
            ),
            "do_not_use": [
                {"name": d.name, "reason": d.reason, "source": d.source}
                for d in disease_info.do_not_use
            ],
            "scouting_threshold": disease_info.scouting_threshold,
            "spread_conditions": disease_info.spread_conditions,
            "current_conditions": (
                {**snapshot,
                 "delta_t": delta_t(snapshot.get("temperature_c"),
                                   snapshot.get("humidity_pct"))}
                if snapshot else None
            ),
            "decision_trace": trace,
            "sources": describe_sources(
                source_keys + [d.source for d in disease_info.do_not_use]
            ),
            "limitations": [
                "No risk model here has been validated against field "
                "disease-incidence records in India.",
                "The classifiers' confidence scores are not calibrated, so the "
                "confidence gate rests on raw softmax outputs.",
                "Leaf wetness is estimated from humidity and rain, not measured.",
            ],
        }

        return RecommendationResult(
            crop=crop.capitalize(),
            disease_key=kb_key,
            disease_name=disease_info.display_name,
            pathogen=disease_info.pathogen,
            disease_type=disease_info.disease_type.value,
            typical_symptoms=disease_info.typical_symptoms,
            stage=stage_enum,
            confidence=confidence,
            risk_level=risk_level,
            risk_reason=risk.reason,
            treatment=treatment,
            weather=weather,
            caveats=caveats,
            advisory=advisory,
        )


# Singleton
_engine: Optional[RecommendationEngine] = None


# --- get_engine --------------------------------------------------------------
def get_engine() -> RecommendationEngine:
    global _engine
    if _engine is None:
        _engine = RecommendationEngine()
    return _engine


# --- recommend ---------------------------------------------------------------
# Short-cut wrapper around get_engine().get_recommendation().
def recommend(crop: str, disease_class: str, stage: Optional[str],
              confidence: float, weather: Optional[WeatherData] = None,
              hourly: Optional[HourlyWeather] = None) -> RecommendationResult:
    """Convenience function."""
    return get_engine().get_recommendation(crop, disease_class, stage, confidence,
                                          weather, hourly)


# --- format_recommendation_text ----------------------------------------------
# Readable plain text, for printing and for checking by eye.
def format_recommendation_text(result: RecommendationResult) -> str:
    lines = ["=== CropGuard AI Recommendation ===",
             f"Crop: {result.crop}",
             f"Disease: {result.disease_name} ({result.pathogen})",
             f"Type: {result.disease_type.replace('_', ' ').title()}",
             f"Confidence: {result.confidence:.1%}"]
    if result.stage and result.stage != Stage.NONE:
        lines.append(f"Severity Stage: {result.stage.value.capitalize()}")
    gate = result.advisory.get("confidence_gate", {})
    if gate:
        lines += ["", f"Confidence gate: {gate['decision']}", gate["message"]]
    lines += ["", f"Risk Level: {result.risk_level.value.upper()}",
              f"Risk Reason: {result.risk_reason}", "", "--- Treatment ---",
              f"Action: {result.treatment.action}",
              f"Chemical: {result.treatment.chemical}",
              f"Dosage: {result.treatment.dosage}",
              f"Timing: {result.treatment.timing}"]
    for product in result.treatment.products:
        dose = product.dose_lines()
        lines.append(f"  * {product.name} [{product.moa_group}]")
        lines.append(f"      {dose['per_hectare']} per hectare"
                     + (f"; {dose['per_knapsack_tank_15l']} per 15 L knapsack tank"
                        if dose["per_knapsack_tank_15l"] else ""))
        if product.phi_days is not None:
            lines.append(f"      Do not spray within {product.phi_days} days of "
                         f"harvest")
    lines += ["", "--- Cultural Controls ---"]
    lines += [f"  * {c}" for c in result.treatment.cultural]
    for entry in result.advisory.get("do_not_use", []):
        lines.append(f"DO NOT USE: {entry['name']} - {entry['reason']}")
    window = result.advisory.get("spray_window", {})
    if window:
        lines += ["", "--- Spray window ---", window.get("reason", "")]
    lines += ["", "--- Weather Context ---"]
    w = result.weather
    if w is not None and all(getattr(w, a, None) is not None
                             for a in ("temperature_c", "humidity_pct",
                                       "rainfall_mm")):
        lines += [f"Temperature: {w.temperature_c} C",
                  f"Humidity: {w.humidity_pct}%",
                  f"Rainfall: {w.rainfall_mm} mm"]
        if w.wind_kph:
            lines.append(f"Wind: {w.wind_kph} km/h")
    else:
        lines.append("Weather data unavailable")
    if result.caveats:
        lines.append("")
        lines += [f"CAVEAT: {c}" for c in result.caveats]
    return "\n".join(lines)
