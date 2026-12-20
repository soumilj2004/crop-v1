# =============================================================================
# FILE: knowledge/knowledge_base.py
#
# WHAT THIS FILE DOES (simple English):
#   This is the project's agronomy "textbook" written as Python data.
#   For every disease of rice and wheat it stores:
#     - display name and the pathogen that causes it,
#     - pathogen type (fungal / bacterial / viral / seed-borne / soil-borne),
#     - typical symptoms and the weather that helps it spread,
#     - a separate TREATMENT PLAN for each stage (early / mid / late):
#       action, products with doses, timing and cultural (non-chemical) steps.
#
#   Diseases covered:
#     Rice  - Bacterial Blight, Blast, Brown Spot, Tungro, Healthy
#     Wheat - Leaf Rust, Loose Smut, Crown & Root Rot, Healthy
#
#   EVERY product and dose below was checked against the Government of India's
#   list of pesticides registered under the Insecticides Act, 1968 (CIB&RC),
#   and carries a citation key into knowledge/sources.py. A product is only
#   listed here if that list shows it registered FOR THIS CROP AND THIS
#   DISEASE. Products that failed the check are in DO_NOT_USE below, with the
#   reason, so they cannot quietly come back.
#
#   The dose is given the way the registration list gives it (per hectare),
#   and also per litre of spray water, per knapsack tank and per acre, because
#   that is how a farmer actually measures it.
#
#   The recommendation engine (recommend/engine.py) only READS from here -
#   this is the single source of truth for treatment advice.
# =============================================================================

"""CropGuard AI - treatment knowledge base, with a citation on every dose."""

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional
from enum import Enum

try:
    from knowledge.sources import get_source
except ImportError:  # running from inside knowledge/
    from sources import get_source


# --- DiseaseType -------------------------------------------------------------
# Pathogen type. Used to pick the infection-risk model.
class DiseaseType(Enum):
    FUNGAL = "fungal"
    BACTERIAL = "bacterial"
    VIRAL = "viral"
    SEEDBORNE_FUNGAL = "seedborne_fungal"
    SOILBORNE_FUNGAL = "soilborne_fungal"


# --- Stage -------------------------------------------------------------------
# Severity stages. NONE is used for healthy leaves.
class Stage(Enum):
    EARLY = "early"
    MID = "mid"
    LATE = "late"
    NONE = "none"


# Spray volumes used to convert a per-hectare dose into what a farmer measures.
KNAPSACK_LITRES = 15      # one standard knapsack tank
ACRE_PER_HECTARE = 0.4047


# --- Product -----------------------------------------------------------------
# One registered product: what it is, how much of it, how long before harvest
# it may be applied, and where that came from.
#
#   dose_per_ha      formulated product per hectare, as the registration lists it
#   water_litres_ha  the spray volume that dose is registered against
#   phi_days         waiting period: days between the last spray and harvest
#   moa_group        resistance-management group, so sprays can be alternated
#   source           citation key into knowledge/sources.py
@dataclass(frozen=True)
class Product:
    name: str
    dose_per_ha: str
    water_litres_ha: Optional[int]
    phi_days: Optional[int]
    moa_group: str
    source: str
    registered_for: str = ""
    note: Optional[str] = None

    def __post_init__(self):
        get_source(self.source)  # fails loudly if the citation key is wrong

    # --- Product.dose_lines --------------------------------------------------
    # The same dose expressed the different ways a farmer may need it.
    def dose_lines(self) -> Dict[str, Optional[str]]:
        per_litre = acre = tank = None
        amount, unit = _split_amount(self.dose_per_ha)
        if amount and self.water_litres_ha:
            lo, hi = amount
            per_litre = _range_text(lo / self.water_litres_ha,
                                    hi / self.water_litres_ha, unit, 2)
            tank = _range_text(lo / self.water_litres_ha * KNAPSACK_LITRES,
                               hi / self.water_litres_ha * KNAPSACK_LITRES, unit, 1)
        if amount:
            lo, hi = amount
            acre = _range_text(lo * ACRE_PER_HECTARE, hi * ACRE_PER_HECTARE, unit, 0)
        return {
            "per_hectare": self.dose_per_ha,
            "per_litre_of_water": per_litre,
            "per_knapsack_tank_15l": tank,
            "per_acre": acre,
            "spray_volume_litres_per_hectare": self.water_litres_ha,
        }


# --- _split_amount -----------------------------------------------------------
# Pulls the numbers and the unit out of a dose like "300-400 g" so the dose can
# be converted. Returns None if the text is not a plain number range.
def _split_amount(text: str):
    head = text.split()
    if not head:
        return None, ""
    number, unit = head[0], (head[1] if len(head) > 1 else "")
    unit = unit.rstrip(",")
    if unit not in ("g", "ml", "kg", "l"):
        return None, unit
    try:
        if "-" in number:
            lo, hi = number.split("-", 1)
            values = (float(lo), float(hi))
        else:
            values = (float(number), float(number))
    except ValueError:
        return None, unit
    if unit in ("kg", "l"):  # work in grams / millilitres
        values = (values[0] * 1000, values[1] * 1000)
        unit = "g" if unit == "kg" else "ml"
    return values, unit


# --- _range_text -------------------------------------------------------------
# Formats one number or a range, rounded sensibly, with its unit.
def _range_text(lo: float, hi: float, unit: str, places: int) -> str:
    def fmt(v):
        return f"{v:.{places}f}".rstrip("0").rstrip(".") if places else f"{v:.0f}"
    return f"{fmt(lo)} {unit}" if abs(hi - lo) < 1e-9 else f"{fmt(lo)}-{fmt(hi)} {unit}"


# --- DoNotUse ----------------------------------------------------------------
# A product that was being recommended, or is widely used, but must not be:
# not registered for this crop and disease, not registered in India at all, or
# subject to a government prohibition.
@dataclass(frozen=True)
class DoNotUse:
    name: str
    reason: str
    source: str

    def __post_init__(self):
        get_source(self.source)


# --- TreatmentPlan -----------------------------------------------------------
# One treatment plan = what to do, which products, when, and the non-chemical
# (cultural) practices. `chemical` and `dosage` are plain-text summaries built
# from `products`, so older callers and the web pages keep working unchanged.
@dataclass
class TreatmentPlan:
    action: str
    timing: str
    cultural: List[str]
    products: List[Product] = field(default_factory=list)
    chemical: str = ""
    dosage: str = ""
    sources: List[str] = field(default_factory=list)
    withholds_spray: bool = False

    def __post_init__(self):
        if self.products:
            if not self.chemical:
                self.chemical = " or ".join(p.name for p in self.products)
            if not self.dosage:
                self.dosage = "; ".join(
                    f"{p.name}: {p.dose_per_ha} per hectare in "
                    f"{p.water_litres_ha} L water" if p.water_litres_ha
                    else f"{p.name}: {p.dose_per_ha}"
                    for p in self.products
                )
            keys = [p.source for p in self.products] + list(self.sources)
            self.sources = list(dict.fromkeys(keys))
        if not self.chemical:
            self.chemical = "None"
        if not self.dosage:
            self.dosage = "N/A"

    # --- TreatmentPlan.phi_days ----------------------------------------------
    # The longest waiting period among this plan's products: the one that
    # decides how close to harvest the plan can still be used.
    @property
    def phi_days(self) -> Optional[int]:
        days = [p.phi_days for p in self.products if p.phi_days is not None]
        return max(days) if days else None


# --- DiseaseInfo -------------------------------------------------------------
# Everything known about one disease, including a plan per stage.
@dataclass
class DiseaseInfo:
    display_name: str
    pathogen: str
    disease_type: DiseaseType
    typical_symptoms: List[str]
    spread_conditions: str
    treatments: Dict[Stage, TreatmentPlan]
    spread_conditions_source: Optional[str] = None
    do_not_use: List[DoNotUse] = field(default_factory=list)
    scouting_threshold: Optional[str] = None


# A plan that applies to a healthy leaf: nothing to do.
def _healthy_plan(cultural: List[str]) -> TreatmentPlan:
    return TreatmentPlan(
        action="No treatment needed",
        timing="N/A",
        cultural=cultural,
    )


# ============================================================
# RICE KNOWLEDGE BASE
# ============================================================
RICE_KNOWLEDGE: Dict[str, DiseaseInfo] = {
    "bacterial_blight": DiseaseInfo(
        display_name="Bacterial Blight",
        pathogen="Xanthomonas oryzae pv. oryzae",
        disease_type=DiseaseType.BACTERIAL,
        typical_symptoms=[
            "Water-soaked lesions on leaf margins",
            "Yellow to white stripes along leaf veins",
            "Lesions coalesce, leaves dry and die",
            "Bacterial ooze visible on lesions in morning",
        ],
        spread_conditions="25-34 C with humidity above 70%; spreads in strong "
                          "winds and continuous heavy rain through bacterial ooze "
                          "from lesions. Susceptible varieties under high nitrogen "
                          "are most at risk.",
        spread_conditions_source="irri_blb",
        do_not_use=[
            DoNotUse(
                name="Streptomycin sulphate + Tetracycline hydrochloride "
                     "(sold as streptocycline)",
                reason="These are human antibiotics - streptomycin is used to "
                       "treat tuberculosis. India notified a draft order "
                       "prohibiting their manufacture and formulation for "
                       "agriculture from February 2022 and a complete ban on use "
                       "from January 2024, on antimicrobial-resistance grounds. "
                       "They still appear in the registration list and in older "
                       "advisories, but this app does not recommend them. A "
                       "copper product registered for this disease is listed "
                       "instead.",
                source="moafw_strepto_draft",
            ),
        ],
        treatments={
            Stage.EARLY: TreatmentPlan(
                action="Copper spray plus field sanitation",
                timing="At the first streaks. Repeat only if wet, windy weather "
                       "continues; observe the waiting period before harvest.",
                products=[
                    Product(
                        name="Copper hydroxide 53.8% DF",
                        dose_per_ha="1500 g",
                        water_litres_ha=500,
                        phi_days=10,
                        moa_group="FRAC M01 (multi-site, inorganic copper)",
                        source="cibrc_fungicides",
                        registered_for="Rice: bacterial leaf blight and false smut",
                    ),
                    Product(
                        name="Copper sulphate pentahydrate 6% SC",
                        dose_per_ha="1000 ml",
                        water_litres_ha=500,
                        phi_days=21,
                        moa_group="FRAC M01 (multi-site, inorganic copper)",
                        source="cibrc_fungicides",
                        registered_for="Rice: bacterial leaf blight",
                    ),
                ],
                cultural=[
                    "Drain the field for a few days if it can be drained safely - "
                    "the bacteria move in standing and flood water",
                    "Stop or reduce nitrogen top-dressing; excess nitrogen makes "
                    "the crop more susceptible",
                    "Avoid walking through and handling the crop while the leaves "
                    "are wet, which spreads the ooze",
                    "Remove and destroy infected debris and volunteer plants",
                ],
                sources=["irri_blb"],
            ),
            Stage.MID: TreatmentPlan(
                action="Copper spray; protect the flag leaf and panicle",
                timing="Immediately, and before the panicle emerges. Copper slows "
                       "spread, it does not cure infected leaves.",
                products=[
                    Product(
                        name="Copper hydroxide 53.8% DF",
                        dose_per_ha="1500 g",
                        water_litres_ha=500,
                        phi_days=10,
                        moa_group="FRAC M01 (multi-site, inorganic copper)",
                        source="cibrc_fungicides",
                        registered_for="Rice: bacterial leaf blight and false smut",
                    ),
                ],
                cultural=[
                    "Rogue severely infected hills where only a few are affected",
                    "Keep nitrogen low until the crop recovers",
                    "Reduce plant density at the next transplanting if the canopy "
                    "stays wet",
                ],
                sources=["irri_blb"],
            ),
            Stage.LATE: TreatmentPlan(
                action="No effective rescue once the crop is this far gone - plan "
                       "for the next crop",
                timing="Do not spray if harvest is near; copper needs 10-21 days "
                       "before harvest depending on the product.",
                withholds_spray=True,
                cultural=[
                    "Choose a resistant variety for the next season - this is the "
                    "only reliable control",
                    "Use clean seed; the bacteria can carry over on seed",
                    "Destroy infected stubble and volunteer plants after harvest",
                    "Keep nitrogen balanced in the next crop",
                ],
                sources=["irri_blb"],
            ),
            Stage.NONE: _healthy_plan([
                "Balanced nitrogen", "Clean seed", "Good water management",
            ]),
        },
    ),
    "blast": DiseaseInfo(
        display_name="Blast",
        pathogen="Magnaporthe oryzae",
        disease_type=DiseaseType.FUNGAL,
        typical_symptoms=[
            "Diamond-shaped lesions with grey centres and brown margins",
            "Lesions join and kill whole leaves",
            "Brown collar rot where the blade meets the sheath",
            "Neck blast: the panicle neck rots and the head goes blank",
        ],
        spread_conditions="Spores need free moisture on the leaf. The hours of "
                          "dew needed fall as it gets warmer: about 12 hours at "
                          "16 C down to about 8 hours at 27 C. Most favourable "
                          "when the mean temperature over the past few days is "
                          "20-25 C.",
        spread_conditions_source="barksdale_jones_1965",
        do_not_use=[
            DoNotUse(
                name="Azoxystrobin 23% SC on its own",
                reason="Not registered in India for rice as a single product. "
                       "Azoxystrobin is registered for rice only in combination "
                       "products. It was recommended by an earlier version of "
                       "this app.",
                source="cibrc_fungicides",
            ),
        ],
        treatments={
            Stage.EARLY: TreatmentPlan(
                action="Protective fungicide spray",
                timing="At the first lesions, and before the panicle emerges. "
                       "Blast spreads fastest in a wet canopy, so spray on a dry "
                       "leaf and let it dry before the next wet night.",
                products=[
                    Product(
                        name="Tricyclazole 75% WP",
                        dose_per_ha="300-400 g",
                        water_litres_ha=500,
                        phi_days=30,
                        moa_group="FRAC 16.1 (melanin biosynthesis inhibitor)",
                        source="cibrc_fungicides",
                        registered_for="Rice: blast",
                        note="The registration list gives 225-300 g active "
                             "ingredient per hectare, which is this amount of "
                             "the 75% WP product.",
                    ),
                ],
                cultural=[
                    "Stop nitrogen top-dressing; a lush, soft canopy blasts worse",
                    "Keep a shallow water layer rather than letting the field dry "
                    "out - drought stress worsens blast",
                    "Use a resistant variety next season where one is available",
                ],
                sources=["yoshino_blast"],
            ),
            Stage.MID: TreatmentPlan(
                action="Fungicide spray; protect the flag leaf before heading",
                timing="Immediately. The flag leaf and the neck are what decide "
                       "yield, so cover them well.",
                products=[
                    Product(
                        name="Tricyclazole 75% WP",
                        dose_per_ha="300-400 g",
                        water_litres_ha=500,
                        phi_days=30,
                        moa_group="FRAC 16.1 (melanin biosynthesis inhibitor)",
                        source="cibrc_fungicides",
                        registered_for="Rice: blast",
                    ),
                    Product(
                        name="Isoprothiolane 40% EC",
                        dose_per_ha="750 ml",
                        water_litres_ha=500,
                        phi_days=60,
                        moa_group="FRAC 6 (phospholipid biosynthesis)",
                        source="cibrc_fungicides",
                        registered_for="Rice: blast",
                        note="Waiting period is 60 days, so it is only for early "
                             "in the season, not near harvest.",
                    ),
                ],
                cultural=[
                    "Alternate the two products rather than spraying the same one "
                    "repeatedly, so the fungus does not build resistance",
                    "Remove grassy weed hosts on the bunds",
                    "Do not let the field dry out during heading",
                ],
                sources=["yoshino_blast"],
            ),
            Stage.LATE: TreatmentPlan(
                action="Spray only if the panicle neck can still be protected",
                timing="At booting or heading, if neck blast is the risk. Check "
                       "the waiting period first: tricyclazole needs 30 days "
                       "before harvest, picoxystrobin 12.",
                products=[
                    Product(
                        name="Picoxystrobin 22.52% SC",
                        dose_per_ha="600 ml",
                        water_litres_ha=500,
                        phi_days=12,
                        moa_group="FRAC 11 (QoI strobilurin)",
                        source="cibrc_fungicides",
                        registered_for="Rice: blast",
                        note="The shortest waiting period of the registered blast "
                             "products, so it is the one that still fits when "
                             "harvest is close.",
                    ),
                ],
                cultural=[
                    "If the heads are already blank, a spray cannot bring them "
                    "back - save the cost",
                    "Burn or remove the straw after harvest; the fungus survives "
                    "on it",
                    "Plan a resistant variety and treated seed for next season",
                ],
                sources=["yoshino_blast"],
            ),
            Stage.NONE: _healthy_plan([
                "Split nitrogen rather than one heavy dose",
                "Keep shallow standing water", "Resistant variety where available",
            ]),
        },
    ),
    "brown_spot": DiseaseInfo(
        display_name="Brown Spot",
        pathogen="Bipolaris oryzae (Cochliobolus miyabeanus)",
        disease_type=DiseaseType.FUNGAL,
        typical_symptoms=[
            "Brown oval spots with a grey centre and a yellow halo",
            "Spots evenly scattered over the whole leaf",
            "Dark brown spots on the glumes, discoloured grain",
            "Worst on starved, stressed or drought-hit crops",
        ],
        spread_conditions="Wet leaves for 16 hours or more at 25-30 C give high "
                          "infection; 25 C is the most favourable temperature. "
                          "Brown spot is above all a disease of stress - poor "
                          "soil fertility and short water supply - not only of "
                          "wet weather.",
        spread_conditions_source="percich_1997",
        do_not_use=[
            DoNotUse(
                name="Mancozeb 75% WP for brown spot on rice",
                reason="Registered on rice for blast, not for brown spot. It was "
                       "recommended by an earlier version of this app.",
                source="cibrc_fungicides",
            ),
            DoNotUse(
                name="Propiconazole 25% EC and Tebuconazole 25.9% EC for brown "
                     "spot on rice",
                reason="On rice these are registered for sheath blight (and, for "
                       "tebuconazole, blast) - not for brown spot. Both were "
                       "recommended by an earlier version of this app.",
                source="cibrc_fungicides",
            ),
        ],
        treatments={
            Stage.EARLY: TreatmentPlan(
                action="Correct the nutrition first; spray only if spots keep "
                       "spreading",
                timing="At the first spots. Fixing potassium and water usually "
                       "does more than a spray.",
                products=[
                    Product(
                        name="Metiram 70% WG",
                        dose_per_ha="1500-2000 g",
                        water_litres_ha=500,
                        phi_days=51,
                        moa_group="FRAC M03 (multi-site, dithiocarbamate)",
                        source="cibrc_fungicides",
                        registered_for="Rice: blast and brown spot",
                        note="Waiting period is 51 days, so this is an early-season "
                             "option only.",
                    ),
                ],
                cultural=[
                    "Apply potassium if the soil is short of it - potassium "
                    "deficiency is the single biggest reason this disease appears",
                    "Keep the water supply steady; drought stress brings brown spot on",
                    "Use clean, well-filled seed",
                ],
                sources=["brown_spot_review", "obusan_1982"],
            ),
            Stage.MID: TreatmentPlan(
                action="Fungicide spray plus nutrition correction",
                timing="When spots cover more than about 5% of the leaf area and "
                       "the weather stays wet. Check the waiting period against "
                       "your expected harvest date.",
                products=[
                    Product(
                        name="Metiram 70% WG",
                        dose_per_ha="1500-2000 g",
                        water_litres_ha=500,
                        phi_days=51,
                        moa_group="FRAC M03 (multi-site, dithiocarbamate)",
                        source="cibrc_fungicides",
                        registered_for="Rice: blast and brown spot",
                    ),
                    Product(
                        name="Ediphenphos 50% EC",
                        dose_per_ha="500-600 ml",
                        water_litres_ha=750,
                        phi_days=21,
                        moa_group="FRAC 6 (organophosphate, lipid synthesis)",
                        source="cibrc_fungicides",
                        registered_for="Rice: brown leaf spot and blast",
                    ),
                ],
                cultural=[
                    "A 1% potassium sulphate foliar spray where deficiency is "
                    "confirmed",
                    "Avoid water stress through grain filling",
                    "Do not add extra nitrogen alone; the imbalance is the problem",
                ],
                sources=["brown_spot_review"],
            ),
            Stage.LATE: TreatmentPlan(
                action="Protect the grain if filling is not finished; otherwise "
                       "prepare for the next crop",
                timing="Only if grain filling is still under way and the waiting "
                       "period fits. Ediphenphos needs 21 days before harvest.",
                products=[
                    Product(
                        name="Ediphenphos 50% EC",
                        dose_per_ha="500-600 ml",
                        water_litres_ha=750,
                        phi_days=21,
                        moa_group="FRAC 6 (organophosphate, lipid synthesis)",
                        source="cibrc_fungicides",
                        registered_for="Rice: brown leaf spot and blast",
                    ),
                ],
                cultural=[
                    "Treat the seed before the next sowing; the fungus carries on seed",
                    "Correct potassium and overall fertility for the next crop - "
                    "this is the real fix",
                    "Remove and destroy infected straw",
                ],
                sources=["brown_spot_review"],
            ),
            Stage.NONE: _healthy_plan([
                "Keep potassium adequate", "Steady water supply", "Clean seed",
            ]),
        },
    ),
    "tungro": DiseaseInfo(
        display_name="Tungro",
        pathogen="Rice tungro bacilliform and spherical viruses, spread by the "
                 "green leafhopper (Nephotettix virescens)",
        disease_type=DiseaseType.VIRAL,
        typical_symptoms=[
            "Yellow to orange discolouration from the leaf tip downwards",
            "Stunted plants, fewer tillers",
            "Young leaves mottled, with rust-coloured specks",
            "Patches of affected hills, often starting at the field edge",
        ],
        spread_conditions="Not driven by weather. The virus only moves when the "
                          "green leafhopper carries it, so the number of "
                          "leafhoppers in the field is what matters.",
        spread_conditions_source="tnau_glh",
        scouting_threshold="Count green leafhoppers on 10 hills in different parts "
                           "of the field, in the morning. Treat only above the "
                           "economic threshold: 2 per hill in a tungro-endemic "
                           "area, or 5 per hill at the vegetative stage elsewhere.",
        do_not_use=[
            DoNotUse(
                name="Dinotefuran 20% SG for green leafhopper on rice",
                reason="Registered on rice for brown planthopper, not for green "
                       "leafhopper. It was recommended by an earlier version of "
                       "this app.",
                source="cibrc_insecticides",
            ),
            DoNotUse(
                name="Any fungicide or bactericide for tungro",
                reason="Tungro is a virus. Fungicides and antibiotics do nothing "
                       "to it and are wasted money.",
                source="tnau_glh",
            ),
        ],
        treatments={
            Stage.EARLY: TreatmentPlan(
                action="Rogue infected plants and control the leafhopper vector - "
                       "there is no cure for the virus itself",
                timing="Count the leafhoppers first. Spray only above the "
                       "threshold, and spray the weeds on the bunds too, because "
                       "that is where the leafhoppers shelter.",
                products=[
                    Product(
                        name="Thiamethoxam 25% WG",
                        dose_per_ha="100 g",
                        water_litres_ha=500,
                        phi_days=14,
                        moa_group="IRAC 4A (neonicotinoid)",
                        source="cibrc_insecticides",
                        registered_for="Rice: green leafhopper, planthoppers, "
                                       "stem borer, gall midge, leaf folder",
                    ),
                    Product(
                        name="Imidacloprid 17.8% SL",
                        dose_per_ha="100-125 ml",
                        water_litres_ha=500,
                        phi_days=40,
                        moa_group="IRAC 4A (neonicotinoid)",
                        source="cibrc_insecticides",
                        registered_for="Rice: green leafhopper and planthoppers",
                        note="Waiting period is 40 days - not for use close to "
                             "harvest.",
                    ),
                ],
                cultural=[
                    "Pull out and bury or burn infected hills as soon as you see "
                    "them - they are the source for the rest of the field",
                    "Remove grassy weeds on the bunds, which host both the virus "
                    "and the leafhopper",
                    "Plant the whole area at the same time so there is no young "
                    "crop for leafhoppers to move into",
                    "Use a resistant variety next season",
                ],
                sources=["tnau_glh", "icar_crri_glh"],
            ),
            Stage.MID: TreatmentPlan(
                action="Keep roguing and keep the leafhopper count down; the "
                       "infected plants will not recover",
                timing="Re-count the leafhoppers before each spray. Do not spray "
                       "on a calendar - repeated sprays kill the spiders and bugs "
                       "that eat leafhoppers and can make the problem worse.",
                products=[
                    Product(
                        name="Thiamethoxam 25% WG",
                        dose_per_ha="100 g",
                        water_litres_ha=500,
                        phi_days=14,
                        moa_group="IRAC 4A (neonicotinoid)",
                        source="cibrc_insecticides",
                        registered_for="Rice: green leafhopper and other pests",
                    ),
                    Product(
                        name="Buprofezin 25% SC",
                        dose_per_ha="800 ml",
                        water_litres_ha=500,
                        phi_days=20,
                        moa_group="IRAC 16 (moulting inhibitor)",
                        source="cibrc_insecticides",
                        registered_for="Rice: green leafhopper, brown and "
                                       "white-backed planthoppers",
                        note="A different mode of action from the neonicotinoids, "
                             "so alternate with them rather than repeating one.",
                    ),
                ],
                cultural=[
                    "Continue removing infected hills",
                    "Watch the field edges, where the leafhoppers arrive first",
                    "Do not apply extra nitrogen to 'green up' affected plants",
                ],
                sources=["tnau_glh", "icar_crri_glh"],
            ),
            Stage.LATE: TreatmentPlan(
                action="No recovery for this crop - control the leafhopper "
                       "vector only to protect neighbouring fields",
                timing="Spray only if nearby young crops are at risk and the "
                       "leafhopper count is above the threshold.",
                withholds_spray=True,
                cultural=[
                    "Harvest early if most hills are affected",
                    "Destroy the stubble and ratoon growth, which carry the virus "
                    "to the next crop",
                    "Plan a resistant variety and a synchronised planting date",
                ],
                sources=["tnau_glh"],
            ),
            Stage.NONE: _healthy_plan([
                "Scout for leafhoppers weekly",
                "Keep bunds free of grassy weeds",
                "Synchronised planting",
            ]),
        },
    ),
    "healthy": DiseaseInfo(
        display_name="Healthy",
        pathogen="None",
        disease_type=DiseaseType.FUNGAL,
        typical_symptoms=[
            "Green, healthy leaves", "Strong root system",
            "Normal growth and development",
        ],
        spread_conditions="N/A",
        treatments={
            Stage.EARLY: _healthy_plan(["Standard good agronomic practices"]),
            Stage.MID: _healthy_plan(["Monitor for any disease onset"]),
            Stage.LATE: _healthy_plan(["Monitor for any disease onset"]),
            Stage.NONE: _healthy_plan([
                "Maintain good agronomic practices", "Balanced fertilization",
                "Proper water management",
            ]),
        },
    ),
}


# ============================================================
# WHEAT KNOWLEDGE BASE
# ============================================================
# Loose Smut and Crown & Root Rot cannot be cured with an in-season spray, so
# their plans say so plainly instead of naming a product.
WHEAT_KNOWLEDGE: Dict[str, DiseaseInfo] = {
    "leaf_rust": DiseaseInfo(
        display_name="Leaf Rust (Brown Rust)",
        pathogen="Puccinia triticina",
        disease_type=DiseaseType.FUNGAL,
        typical_symptoms=[
            "Small, round to oval orange-brown pustules on the upper leaf surface",
            "Pustules scattered, not in stripes",
            "Yellow halo around pustules on susceptible varieties",
            "Leaves die early when severe",
        ],
        spread_conditions="Free moisture is essential. At 15-25 C infection can "
                          "happen in six to eight hours of dew; cooler nights need "
                          "longer, about 12 hours at 10 C. Few infections occur "
                          "above 32 C.",
        spread_conditions_source="uga_leaf_rust",
        do_not_use=[
            DoNotUse(
                name="Prothioconazole (alone or mixed with tebuconazole)",
                reason="Not registered in India. It appears in overseas spray "
                       "guides and was recommended by an earlier version of this "
                       "app, but it cannot legally be bought or used here.",
                source="cibrc_fungicides",
            ),
            DoNotUse(
                name="Tebuconazole 25.9% EC for leaf rust on wheat",
                reason="On wheat, tebuconazole products are registered for yellow "
                       "(stripe) rust and powdery mildew, not for leaf rust; the "
                       "25.9% EC formulation is registered on rice only. Use a "
                       "product registered for leaf rust instead.",
                source="cibrc_fungicides",
            ),
        ],
        treatments={
            Stage.EARLY: TreatmentPlan(
                action="Protective triazole spray as the flag leaf emerges",
                timing="At flag leaf emergence, before pustules cover more than "
                       "about 5% of it. The flag leaf fills the grain, so it is "
                       "the one worth protecting.",
                products=[
                    Product(
                        name="Propiconazole 25% EC",
                        dose_per_ha="500 ml",
                        water_litres_ha=750,
                        phi_days=30,
                        moa_group="FRAC 3 (DMI triazole)",
                        source="cibrc_fungicides",
                        registered_for="Wheat: leaf/brown rust, stem rust, "
                                       "stripe/yellow rust, Karnal bunt",
                        note="ICAR-IIWBR's practice for Indian conditions is one "
                             "spray of this product at 0.1% in 200 litres of "
                             "water per hectare at rust initiation.",
                    ),
                ],
                cultural=[
                    "Grow a resistant variety - the cheapest and most reliable "
                    "control",
                    "Avoid excess nitrogen, which keeps the crop green and "
                    "susceptible for longer",
                    "Sow early so the crop escapes the peak rust period",
                ],
                sources=["iiwbr_pocket_guide", "fao_wheat_rusts"],
            ),
            Stage.MID: TreatmentPlan(
                action="Curative spray while the top leaves are still mostly green",
                timing="When pustules reach the flag leaf or the one below it, "
                       "before half the leaf area is affected.",
                products=[
                    Product(
                        name="Propiconazole 25% EC",
                        dose_per_ha="500 ml",
                        water_litres_ha=750,
                        phi_days=30,
                        moa_group="FRAC 3 (DMI triazole)",
                        source="cibrc_fungicides",
                        registered_for="Wheat: leaf/brown rust and other rusts",
                    ),
                    Product(
                        name="Kresoxim-methyl 44.3% SC",
                        dose_per_ha="500 ml",
                        water_litres_ha=500,
                        phi_days=25,
                        moa_group="FRAC 11 (QoI strobilurin)",
                        source="cibrc_fungicides",
                        registered_for="Wheat: rust and leaf blight",
                        note="A different mode of action from the triazoles, so "
                             "it is the one to alternate with.",
                    ),
                ],
                cultural=[
                    "Use enough water to wet the whole canopy - poor coverage is "
                    "the usual reason a rust spray disappoints",
                    "Watch neighbouring fields; rust arrives on the wind",
                ],
                sources=["fao_wheat_rusts"],
            ),
            Stage.LATE: TreatmentPlan(
                action="Spray only if grain filling is not finished and the "
                       "waiting period still fits",
                timing="Propiconazole needs 30 days before harvest and "
                       "kresoxim-methyl 25. If harvest is sooner than that, do "
                       "not spray - the loss is already taken.",
                products=[
                    Product(
                        name="Kresoxim-methyl 44.3% SC",
                        dose_per_ha="500 ml",
                        water_litres_ha=500,
                        phi_days=25,
                        moa_group="FRAC 11 (QoI strobilurin)",
                        source="cibrc_fungicides",
                        registered_for="Wheat: rust and leaf blight",
                    ),
                ],
                cultural=[
                    "Harvest promptly to limit further loss",
                    "Destroy volunteer wheat after harvest - it carries the rust "
                    "through to the next crop",
                    "Choose a resistant variety next season",
                ],
                sources=["fao_wheat_rusts"],
            ),
            Stage.NONE: _healthy_plan([
                "Resistant variety", "Balanced nitrogen", "Timely sowing",
            ]),
        },
    ),
    "loose_smut": DiseaseInfo(
        display_name="Loose Smut",
        pathogen="Ustilago tritici",
        disease_type=DiseaseType.SEEDBORNE_FUNGAL,
        typical_symptoms=[
            "Heads replaced by a mass of black spores",
            "Spores blow away, leaving a bare stalk",
            "Smutted heads emerge earlier than healthy ones",
            "No symptoms at all before heading",
        ],
        spread_conditions="Infection happens only at flowering, favoured by "
                          "frequent rain showers, high humidity and 16-22 C. The "
                          "fungus then lives inside the seed embryo with no "
                          "visible sign until the next crop heads.",
        spread_conditions_source="agvic_loose_smut",
        do_not_use=[
            DoNotUse(
                name="Triticonazole 2% WS and Difenoconazole 3% WS at the doses "
                     "previously listed",
                reason="Those formulations and doses do not match any Indian "
                       "registration for wheat loose smut. The registered "
                       "triticonazole product for this use is a combination "
                       "(triticonazole 80 g/l + pyraclostrobin 40 g/l FS at "
                       "1.0 ml/kg seed). Carboxin, which is clearly registered "
                       "for this use, is recommended instead.",
                source="cibrc_fungicides",
            ),
            DoNotUse(
                name="Hot water seed treatment at 52 C for 10 minutes",
                reason="An earlier version of this app gave this figure. Hot "
                       "water treatment of wheat seed needs a controlled "
                       "pre-soak and a precisely held temperature; the wrong "
                       "combination either fails to kill the fungus or kills the "
                       "seed. Not given here as a do-it-yourself figure.",
                source="agvic_loose_smut",
            ),
        ],
        treatments={
            Stage.EARLY: TreatmentPlan(
                action="NO FOLIAR TREATMENT EXISTS - the fungus is inside the "
                       "seed, where no spray can reach it. Seed treatment for the "
                       "next crop is the control.",
                timing="Treat the seed before the next sowing. Nothing applied to "
                       "this crop will change its outcome.",
                withholds_spray=True,
                products=[
                    Product(
                        name="Carboxin 75% WP (seed treatment)",
                        dose_per_ha="2-2.5 g per kg of seed",
                        water_litres_ha=None,
                        phi_days=None,
                        moa_group="FRAC 7 (SDHI)",
                        source="cibrc_fungicides",
                        registered_for="Wheat: loose smut, flag smut, bunt",
                        note="One seed treatment before sowing; the registration "
                             "list notes no waiting period applies.",
                    ),
                    Product(
                        name="Carboxin 37.5% + Thiram 37.5% WS (seed treatment)",
                        dose_per_ha="3 g per kg of seed",
                        water_litres_ha=None,
                        phi_days=None,
                        moa_group="FRAC 7 + M03",
                        source="cibrc_fungicides",
                        registered_for="Wheat: loose smut and other seed-borne "
                                       "diseases",
                        note="Applied as a slurry with about 10 ml of water per kg "
                             "of seed.",
                    ),
                ],
                cultural=[
                    "Buy certified seed, or keep seed only from a field with no "
                    "smutted heads",
                    "Pull out smutted heads before the spores blow, if there are "
                    "only a few - bag them rather than shaking them",
                    "ICAR-IIWBR also lists carboxin 75 WP at 1.25 g/kg combined "
                    "with Trichoderma viride at 4 g/kg as a reduced-chemical option",
                ],
                sources=["agvic_loose_smut", "iiwbr_pocket_guide"],
            ),
            Stage.MID: TreatmentPlan(
                action="NO FOLIAR TREATMENT EXISTS - the spores are already "
                       "spreading to other heads. Treat next season's seed.",
                timing="Pre-sowing seed treatment for the next crop.",
                withholds_spray=True,
                products=[
                    Product(
                        name="Carboxin 37.5% + Thiram 37.5% WS (seed treatment)",
                        dose_per_ha="3 g per kg of seed",
                        water_litres_ha=None,
                        phi_days=None,
                        moa_group="FRAC 7 + M03",
                        source="cibrc_fungicides",
                        registered_for="Wheat: loose smut and other seed-borne "
                                       "diseases",
                    ),
                ],
                cultural=[
                    "This crop cannot be cured",
                    "Do not keep seed from this field",
                    "Harvest and store affected areas separately",
                ],
                sources=["agvic_loose_smut"],
            ),
            Stage.LATE: TreatmentPlan(
                action="NO FOLIAR TREATMENT EXISTS at any stage - seed treatment "
                       "before the next sowing is the only control.",
                timing="Pre-sowing seed treatment for the next crop.",
                withholds_spray=True,
                products=[
                    Product(
                        name="Carboxin 75% WP (seed treatment)",
                        dose_per_ha="2-2.5 g per kg of seed",
                        water_litres_ha=None,
                        phi_days=None,
                        moa_group="FRAC 7 (SDHI)",
                        source="cibrc_fungicides",
                        registered_for="Wheat: loose smut, flag smut, bunt",
                    ),
                ],
                cultural=[
                    "Use certified seed next season",
                    "A seed treatment every year is what keeps this disease rare",
                    "Clean the seed drill and storage bags",
                ],
                sources=["agvic_loose_smut"],
            ),
            Stage.NONE: _healthy_plan([
                "Certified or treated seed every season", "Standard management",
            ]),
        },
    ),
    "crown_root_rot": DiseaseInfo(
        display_name="Crown & Root Rot",
        pathogen="Fusarium spp. (F. culmorum, F. graminearum, "
                 "F. pseudograminearum) / Rhizoctonia spp.",
        disease_type=DiseaseType.SOILBORNE_FUNGAL,
        typical_symptoms=[
            "Brown to black discolouration of the crown and stem base",
            "Poor, brown or black roots",
            "Stunted, yellowing plants that ripen early (whiteheads)",
            "Plants pull up easily because the crown has rotted",
        ],
        spread_conditions="Builds up on cereal stubble, and infection can happen "
                          "whenever there is moisture, so wet seasons raise "
                          "infection. But the yield loss - the whiteheads - is "
                          "triggered by moisture and heat STRESS during grain "
                          "filling, and is held back in wet seasons.",
        spread_conditions_source="grdc_crown_rot",
        do_not_use=[
            DoNotUse(
                name="Fluquinconazole and silthiofam seed treatments",
                reason="Not registered in India. Both were named by an earlier "
                       "version of this app with precise doses. No seed treatment "
                       "is registered in India specifically for wheat crown and "
                       "root rot.",
                source="cibrc_fungicides",
            ),
            DoNotUse(
                name="Improving drainage as the main control",
                reason="An earlier version of this app advised draining the field "
                       "and rated the risk as high after heavy rain. That is "
                       "backwards: the yield loss comes from moisture and heat "
                       "stress during grain fill, and wetter conditions buffer "
                       "against it. Timely irrigation is the right advice.",
                source="grdc_crown_rot",
            ),
        ],
        treatments={
            Stage.EARLY: TreatmentPlan(
                action="NO EFFECTIVE IN-SEASON CHEMICAL RESCUE - the fungus is in "
                       "the crown and roots, where a foliar spray cannot reach it",
                timing="Nothing to apply now. What decides the loss is how much "
                       "moisture and heat stress the crop meets during grain "
                       "filling, so irrigate on time.",
                withholds_spray=True,
                cultural=[
                    "Irrigate on time; avoid moisture stress, especially during "
                    "grain fill, because the whiteheads and the yield loss come "
                    "from that stress",
                    "Rotate away from cereals for two or more years - the fungus "
                    "survives on cereal stubble",
                    "Manage stubble so infected residue breaks down before the "
                    "next cereal crop",
                    "Keep phosphorus and zinc adequate",
                    "No seed treatment is registered in India for this disease, "
                    "and overseas trials show the ones registered there reduce "
                    "yield loss only inconsistently - do not expect a seed "
                    "dressing to solve it",
                ],
                sources=["grdc_crown_rot"],
            ),
            Stage.MID: TreatmentPlan(
                action="NO EFFECTIVE IN-SEASON CHEMICAL RESCUE",
                timing="Nothing to apply. Keep the crop out of moisture stress "
                       "through grain fill.",
                withholds_spray=True,
                cultural=[
                    "Irrigate on time; moisture and heat stress during grain fill "
                    "is what turns infection into lost yield",
                    "Rotate away from continuous wheat next season",
                    "There is no effective foliar fungicide for a crown and root "
                    "disease, and no seed treatment is registered in India for it "
                    "either",
                ],
                sources=["grdc_crown_rot"],
            ),
            Stage.LATE: TreatmentPlan(
                action="NO EFFECTIVE IN-SEASON CHEMICAL RESCUE",
                timing="Nothing to apply. Plan the rotation for next season.",
                withholds_spray=True,
                cultural=[
                    "Irrigate on time for whatever grain fill remains",
                    "Harvest affected areas separately where practical",
                    "Test paddocks before sowing the next cereal so you know the "
                    "inoculum level you are starting from",
                    "A break crop is the only thing that reliably brings the "
                    "inoculum down; no seed treatment is registered in India for "
                    "this disease",
                ],
                sources=["grdc_crown_rot"],
            ),
            Stage.NONE: _healthy_plan([
                "Crop rotation", "Timely irrigation", "Standard management",
            ]),
        },
    ),
    "healthy": DiseaseInfo(
        display_name="Healthy",
        pathogen="None",
        disease_type=DiseaseType.FUNGAL,
        typical_symptoms=[
            "Green, healthy leaves", "Strong root system",
            "Normal growth and development",
        ],
        spread_conditions="N/A",
        treatments={
            Stage.EARLY: _healthy_plan(["Standard good agronomic practices"]),
            Stage.MID: _healthy_plan(["Monitor for any disease onset"]),
            Stage.LATE: _healthy_plan(["Monitor for any disease onset"]),
            Stage.NONE: _healthy_plan([
                "Maintain good agronomic practices", "Balanced fertilization",
                "Timely irrigation",
            ]),
        },
    ),
}


# ============================================================
# STATE RESTRICTIONS ON RICE
# ============================================================
# National registration is not the whole story: some states have stopped the
# sale and use of registered products on basmati or paddy for a season, because
# residues led to rejected exports. The orders are short and change every year,
# so the app warns and sends the farmer to check, instead of claiming that an
# order is or is not in force today.
STATE_RESTRICTED_ON_RICE = ("Tricyclazole", "Buprofezin", "Thiamethoxam",
                            "Imidacloprid", "Isoprothiolane")
STATE_RESTRICTION_NOTE = (
    "Some states have restricted this product on basmati or paddy in past "
    "seasons because of export residue limits. Check this season's state order "
    "before buying it, above all for basmati."
)


def _add_state_restriction_notes(kb: Dict[str, DiseaseInfo]) -> None:
    for info in kb.values():
        for plan in info.treatments.values():
            restricted = False
            for i, product in enumerate(plan.products):
                if product.name.startswith(STATE_RESTRICTED_ON_RICE):
                    note = " ".join(filter(None, [product.note, STATE_RESTRICTION_NOTE]))
                    plan.products[i] = replace(product, note=note)
                    restricted = True
            if restricted:
                plan.sources.append("state_basmati_orders")


_add_state_restriction_notes(RICE_KNOWLEDGE)


# ============================================================
# MODEL CLASS NAME -> KNOWLEDGE BASE KEY
# ============================================================
# The image models output display names; the knowledge base uses short keys.
DISEASE_KEY_MAP: Dict[str, Dict[str, str]] = {
    "rice": {
        "Bacterial Blight": "bacterial_blight",
        "Blast": "blast",
        "Brown Spot": "brown_spot",
        "Tungro": "tungro",
        "Healthy": "healthy",
    },
    "wheat": {
        "Leaf Rust": "leaf_rust",
        "Loose Smut": "loose_smut",
        "Crown & Root Rot": "crown_root_rot",
        "Healthy": "healthy",
    },
}


# --- get_knowledge_base ------------------------------------------------------
# Returns the knowledge base for one crop.
def get_knowledge_base(crop: str) -> Dict[str, DiseaseInfo]:
    crop = crop.lower()
    if crop == "rice":
        return RICE_KNOWLEDGE
    if crop == "wheat":
        return WHEAT_KNOWLEDGE
    raise ValueError(f"Unsupported crop: {crop}")
