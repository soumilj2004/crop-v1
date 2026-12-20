# =============================================================================
# FILE: knowledge/sources.py
#
# WHAT THIS FILE DOES (simple English):
#   The bibliography. Every treatment dose and every weather threshold in this
#   project points to one of the entries below, so any piece of advice the app
#   gives can be traced back to a real document.
#
#   Two kinds of source are in here:
#     1. REGULATORY - the Government of India's list of pesticides registered
#        under the Insecticides Act, 1968. This is what decides whether a
#        product may legally be used on a crop in India, and at what dose.
#     2. BIOLOGICAL - published research and extension guidance for the
#        weather conditions under which each disease actually infects.
#
#   Anything NOT backed by one of these is marked as a heuristic (an
#   engineering choice) in the response itself, not just in prose.
# =============================================================================

"""Citations for every dose and threshold used by the recommendation engine."""

from dataclasses import dataclass
from typing import Dict, Optional


# --- Source ------------------------------------------------------------------
# One document. `kind` is "regulatory" for the registration lists and
# "biological" for research and extension guidance.
@dataclass(frozen=True)
class Source:
    key: str
    title: str
    publisher: str
    year: int
    kind: str
    url: Optional[str] = None
    note: Optional[str] = None

    def citation(self) -> str:
        """One-line human-readable citation."""
        parts = [self.title, self.publisher, str(self.year)]
        text = ". ".join(p for p in parts if p)
        return f"{text}." + (f" {self.url}" if self.url else "")


_ALL = [
    # ---------- Regulatory: what is registered in India, and at what dose ----
    Source(
        key="cibrc_fungicides",
        title="Major Uses of Pesticides: Fungicides (registered under the "
              "Insecticides Act, 1968), updated to 30.09.2025",
        publisher="Central Insecticides Board & Registration Committee (CIB&RC), "
                  "Directorate of Plant Protection, Quarantine & Storage, "
                  "Government of India",
        year=2025,
        kind="regulatory",
        url="https://ppqs.gov.in/divisions/cib-rc/major-uses-of-pesticides",
        note="Crop, disease, dose per hectare, dilution and waiting period. The "
             "31.03.2024 edition (fungicides_31.03.2024.pdf on ppqs.gov.in) was "
             "cross-checked against the 30.09.2025 edition; the rice and wheat "
             "rows used here agree in both. The list itself carries the "
             "Directorate's disclaimer that it is compiled for guidance and not "
             "for legal purposes, so the product label remains the authority.",
    ),
    Source(
        key="cibrc_insecticides",
        title="Major Uses of Pesticides: Insecticides (registered under the "
              "Insecticides Act, 1968), updated to 30.09.2025",
        publisher="Central Insecticides Board & Registration Committee (CIB&RC), "
                  "Directorate of Plant Protection, Quarantine & Storage, "
                  "Government of India",
        year=2025,
        kind="regulatory",
        url="https://ppqs.gov.in/divisions/cib-rc/major-uses-of-pesticides",
        note="Used for the green leafhopper (tungro vector) products only.",
    ),
    Source(
        key="state_basmati_orders",
        title="Punjab Government bans 12 insecticides on basmati rice for 60 days "
              "(notification of 15 July 2025; secondary report)",
        publisher="TeamLease RegTech",
        year=2025,
        kind="regulatory",
        url="https://www.teamleaseregtech.com/updates/article/44635/government-of-punjab-bans-12-insecticides-on-basmati-rice-for-60-days-/",
        note="Covers tricyclazole, buprofezin, thiamethoxam and imidacloprid. The "
             "High Court stayed it in August 2025. Haryana's 60-day paddy order of "
             "2022 (reported by The Tribune) also covered isoprothiolane. These "
             "are news and compliance reports, not the gazette text, and no check "
             "was possible of which orders apply in a given season.",
    ),
    Source(
        key="moafw_strepto_draft",
        title="Draft order on the Prohibition of Streptomycin + Tetracycline in "
              "agriculture (17 December 2021)",
        publisher="Ministry of Agriculture and Farmers Welfare, Government of India",
        year=2021,
        kind="regulatory",
        note="Prohibits import, manufacture and formulation for agricultural use "
             "from 1 February 2022 and states a complete ban on use from "
             "1 January 2024. Whether the order was finally notified in the "
             "gazette could not be confirmed from the sources available here, so "
             "this project treats these antibiotics as not to be recommended on "
             "antimicrobial-resistance grounds and says so, rather than asserting "
             "that a final ban is in force.",
    ),
    Source(
        key="iiwbr_pocket_guide",
        title="Wheat Cultivation in India: Pocket Guide (EB-52)",
        publisher="ICAR-Indian Institute of Wheat and Barley Research (IIWBR), Karnal",
        year=2023,
        kind="biological",
        url="https://iiwbr.org.in/wp-content/uploads/2023/08/EB-52-Wheat-Cultivation-in-India-Pocket-Guide.pdf",
        note="Indian seed-treatment and rust-spray practice for wheat.",
    ),
    # ---------- Biological: when each disease actually infects ---------------
    Source(
        key="barksdale_jones_1965",
        title="Minimum dew period and temperature required for infection by "
              "Piricularia oryzae (Technical Manuscript 201)",
        publisher="U.S. Army Biological Laboratories, Fort Detrick",
        year=1965,
        kind="biological",
        url="https://apps.dtic.mil/sti/pdfs/AD0457858.pdf",
        note="Minimum hours of dew needed for rice blast infection at a given "
             "temperature: 12.2 h at 60 F (15.6 C), 10.9 h at 65 F (18.3 C), "
             "9.7 h at 70 F (21.1 C), 8.6 h at 75 F (23.9 C) and 7.7 h at 80 F "
             "(26.7 C). These are the lower 95% confidence limits of the fitted "
             "curve. This project interpolates between those five pairs.",
    ),
    Source(
        key="yoshino_blast",
        title="Rice blast forecasting models and their practical value: a review "
              "(Phytopathologia Mediterranea 56(2))",
        publisher="Katsantonis, D., Kadoglidou, K., Dramalis, C. and Puigdollers, P.",
        year=2017,
        kind="biological",
        url="https://doi.org/10.14601/Phytopathol_Mediterr-18706",
        note="Review of 52 blast forecasting models. The Yoshino (1974) rules - "
             "mean air temperature of the past five days between 20 and 25 C, "
             "rainfall intensity below 4 mm/h, and a continuous wet period longer "
             "than a temperature-dependent base - are the basis for the "
             "temperature band used here. The review's own conclusion is that "
             "leaf wetness is under-used in these models.",
    ),
    Source(
        key="percich_1997",
        title="Interaction of temperature and moisture on infection of wild rice "
              "by Bipolaris oryzae (Plant Disease 81(10): 1193-1195)",
        publisher="Percich, J.A., Nyvall, R.F., Malvick, D.K. and Kohls, C.L.",
        year=1997,
        kind="biological",
        url="https://doi.org/10.1094/PDIS.1997.81.10.1193",
        note="High rates of infection at 25 and 30 C, increasing with continuous "
             "wet periods of 16, 18, 24 and 28 h; no lesions at 5 C and few at "
             "10 and 35 C. Measured on wild rice (Zizania palustris), not "
             "cultivated rice - the nearest quantitative wet-period figures "
             "found, and flagged as such.",
    ),
    Source(
        key="obusan_1982",
        title="Effect of leaf wetness and constant temperatures on infection by "
              "Helminthosporium oryzae",
        publisher="Obusan, A., Nuque, F.L. and Vergel de Dios, T. (IRRI)",
        year=1982,
        kind="biological",
        note="On cultivated rice: of 15, 20 and 25 C, 25 C was the most "
             "favourable for brown spot lesion development.",
    ),
    Source(
        key="brown_spot_review",
        title="A review of brown spot of rice (European Journal of Plant Pathology)",
        publisher="Barnwal, M.K., Kotasthane, A., Magculia, N., Mukherjee, P.K., "
                  "Savary, S. et al.",
        year=2013,
        kind="biological",
        url="https://doi.org/10.1007/s10658-013-0195-6",
        note="Brown spot is strongly associated with physiological stress - "
             "scarce water supply and mineral imbalance, especially nitrogen - "
             "rather than being a purely weather-driven epidemic.",
    ),
    Source(
        key="irri_blb",
        title="Rice bacterial blight (Xanthomonas oryzae pv. oryzae) screening "
              "and management guidance",
        publisher="International Rice Research Institute (IRRI) / CGIAR",
        year=2023,
        kind="biological",
        note="The disease is favoured by temperatures of 25-34 C and humidity "
             "above 70%, and spreads during strong winds and continuous heavy "
             "rain through bacterial ooze from lesions. Susceptible varieties "
             "under high nitrogen are most at risk.",
    ),
    Source(
        key="fao_wheat_rusts",
        title="The wheat rusts, in Bread Wheat: Improvement and Production "
              "(FAO Plant Production and Protection Series No. 30)",
        publisher="Singh, R.P., Huerta-Espino, J. and Roelfs, A.P., FAO",
        year=2002,
        kind="biological",
        url="https://www.fao.org/3/y4011e/y4011e0g.htm",
        note="Leaf rust needs free moisture to germinate. Longer dew periods are "
             "needed at cooler temperatures - at 10 C a 12-hour dew period is "
             "necessary - and few if any infections occur above 32 C or below 2 C.",
    ),
    Source(
        key="uga_leaf_rust",
        title="Identification and Control of Leaf Rust of Wheat in Georgia "
              "(Circular 1060)",
        publisher="University of Georgia Cooperative Extension",
        year=2019,
        kind="biological",
        url="https://secure.caes.uga.edu/extension/publications/files/pdf/C%201060_1.PDF",
        note="High relative humidity or free moisture at 15-25 C is conducive, "
             "the optimum for spore germination is 20 C, and infection can occur "
             "in six to eight hours when those conditions are present.",
    ),
    Source(
        key="agvic_loose_smut",
        title="Bunts and smuts of cereals",
        publisher="Agriculture Victoria, Department of Energy, Environment and "
                  "Climate Action",
        year=2023,
        kind="biological",
        url="https://agriculture.vic.gov.au/biosecurity/plant-diseases/grain-pulses-and-cereal-diseases/bunts-and-smuts-of-cereals",
        note="Loose smut infection happens during flowering and is favoured by "
             "frequent rain showers, high humidity and 16-22 C. There are no "
             "visible signs until the heads emerge, because the fungus survives "
             "as dormant hyphae in the seed embryo.",
    ),
    Source(
        key="grdc_crown_rot",
        title="Crown rot: an update on latest research; and Fusarium crown rot "
              "in central and northern cropping systems",
        publisher="Simpfendorfer, S. (NSW DPI) for the Grains Research and "
                  "Development Corporation (GRDC)",
        year=2024,
        kind="biological",
        url="https://grdc.com.au/resources-and-publications/grdc-update-papers/tab-content/grdc-update-papers/2024/02/fusarium-crown-rot-in-central-and-northern-cropping-systems-its-all-a-numbers-game",
        note="Yield loss occurs only in infected plants and depends on the extent "
             "of moisture and temperature stress during grain filling. The "
             "expression of whiteheads is restricted in wet seasons and increases "
             "greatly with increasing stress at grain fill. Wet seasons favour "
             "more infection events but greater moisture buffers the loss. "
             "Registered seed treatments reduce yield loss only inconsistently.",
    ),
    Source(
        key="icar_crri_glh",
        title="Advisory on management of green leafhopper in paddy",
        publisher="ICAR-Central Rice Research Institute (ICAR-CRRI), Cuttack",
        year=2026,
        kind="biological",
        note="Spray only above the economic threshold: five green leafhoppers per "
             "hill at the vegetative stage, or two per hill in tungro-endemic "
             "areas, where the risk of virus transmission is higher.",
    ),
    Source(
        key="tnau_glh",
        title="Crop Protection: Pests of Rice - green leafhopper "
              "(Nephotettix virescens); and rice tungro management",
        publisher="Tamil Nadu Agricultural University (TNAU) Agritech Portal",
        year=2023,
        kind="biological",
        url="https://agritech.tnau.ac.in/crop_protection/rice/crop_prot_crop_insectpest%20_cereals_paddy_m11.html",
        note="Threshold of 60 per 25 net sweeps, 5 per hill at the vegetative "
             "stage, 10 per hill at flowering, or 2 per hill in tungro-endemic "
             "areas. For tungro: thiamethoxam 25 WDG at 100 g/ha or imidacloprid "
             "17.8 SL at 100 ml/ha, 15 and 30 days after transplanting, spraying "
             "the bund vegetation as well. Also lists removing grassy weed hosts "
             "and roguing infected plants.",
    ),
    # ---------- Spray conditions --------------------------------------------
    Source(
        key="grdc_spraying",
        title="Practical Tips for Spraying (fact sheet, revised January 2025)",
        publisher="Grains Research and Development Corporation (GRDC)",
        year=2025,
        kind="biological",
        url="https://grdc.com.au/__data/assets/pdf_file/0025/618811/practical-tips-for-spraying-grdc-20250131.pdf",
        note="Wind speed for day and night application should be below "
             "15-20 km/h at the site of application, depending on the label. A "
             "common guideline is to spray when Delta T is between 2 and 8, with "
             "caution below 2 or above 10. Still conditions signal a hazardous "
             "surface temperature inversion. Australian guidance; the principles "
             "are general but the product label takes precedence.",
    ),
    Source(
        key="agvic_spray_drift",
        title="Managing spray drift",
        publisher="Agriculture Victoria",
        year=2025,
        kind="biological",
        url="https://agriculture.vic.gov.au/farm-management/chemicals/spraying-agricultural-chemicals/managing-spray-drift",
        note="Wind speeds between 3 and 15 km/h, Delta T between 2 and 8, and no "
             "inversion layer present.",
    ),
    Source(
        key="stull_2011",
        title="Wet-bulb temperature from relative humidity and air temperature "
              "(Journal of Applied Meteorology and Climatology 50: 2267-2269)",
        publisher="Stull, R.",
        year=2011,
        kind="biological",
        url="https://doi.org/10.1175/JAMC-D-11-0143.1",
        note="The empirical formula this project uses to estimate wet-bulb "
             "temperature, and from it Delta T, out of air temperature and "
             "relative humidity. Accurate to about 0.3 C over the range of "
             "ordinary field conditions.",
    ),
]

SOURCES: Dict[str, Source] = {s.key: s for s in _ALL}


# --- get_source --------------------------------------------------------------
# Looks up one source and fails loudly if the key is wrong, so a typo in a
# citation can never silently turn into an uncited dose.
def get_source(key: str) -> Source:
    try:
        return SOURCES[key]
    except KeyError:
        raise KeyError(
            f"Unknown source key {key!r}. Every dose and threshold must cite a "
            f"source listed in knowledge/sources.py."
        )


# --- describe_sources ---------------------------------------------------------
# Turns a list of source keys into citation lines for the API response.
def describe_sources(keys) -> list:
    out = []
    for key in dict.fromkeys(keys):  # de-duplicate, keep order
        s = get_source(key)
        out.append({
            "key": s.key,
            "kind": s.kind,
            "citation": s.citation(),
            "note": s.note,
        })
    return out
