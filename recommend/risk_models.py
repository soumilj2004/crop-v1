# =============================================================================
# FILE: recommend/risk_models.py
#
# WHAT THIS FILE DOES (simple English):
#   Works out, for one disease, whether the weather has actually been good for
#   infection - over several days, not in one instant.
#
#   WHY IT IS DONE THIS WAY:
#   Infection is not "is it humid right now". A fungus needs the leaf to stay
#   WET for a certain number of hours, at a temperature it likes. How many
#   hours depends on how warm it is - rice blast needs about 12 hours of dew at
#   16 C but only about 8 at 27 C. So this file:
#     1. walks through the hourly weather (3 days past + 3 days ahead),
#     2. finds every unbroken WET RUN (humidity 90% or more, or rain),
#     3. measures how long each run lasted and how warm it was,
#     4. compares that against what the published research says this disease
#        needs,
#     5. counts the favourable days and turns that into low / moderate / high.
#
#   Leaf wetness is estimated from humidity and rain because a farmer's phone
#   has no leaf-wetness sensor. That is the standard substitute, and it is
#   labelled as an estimate in the output.
#
#   WHAT IS CITED AND WHAT IS NOT:
#   The biological thresholds (hours of wetness, temperature bands) are cited
#   to the sources in knowledge/sources.py. How many favourable days add up to
#   "high" is an engineering choice, not a published figure, and every response
#   that uses it is marked "heuristic": true.
#
#   Some diseases cannot be rated from weather at all - Tungro travels in an
#   insect, and crown rot damage depends on stress over a whole season. For
#   those this file returns "unknown" and says why, instead of inventing a
#   number.
# =============================================================================

"""Per-disease infection risk from an hourly weather series."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

# Leaf is treated as wet at or above this humidity, or when it is raining.
WET_HUMIDITY_PCT = 90.0

# How many favourable days in the window make the risk high or moderate.
# ENGINEERING CHOICE, not a published threshold - reported as heuristic.
FAVOURABLE_DAYS_FOR_HIGH = 3
FAVOURABLE_DAYS_FOR_MODERATE = 1


# --- HourlyWeather -----------------------------------------------------------
# An hourly series for one place: a few days behind and a few days ahead.
# Times are strings in the location's own clock ("2026-12-20T14:00"), which is
# what Open-Meteo returns when asked for the location's timezone.
@dataclass
class HourlyWeather:
    times: List[str]
    temperature_c: List[Optional[float]] = field(default_factory=list)
    humidity_pct: List[Optional[float]] = field(default_factory=list)
    precipitation_mm: List[Optional[float]] = field(default_factory=list)
    wind_kph: List[Optional[float]] = field(default_factory=list)
    current_time: Optional[str] = None

    def __len__(self) -> int:
        return len(self.times)

    # --- HourlyWeather.at ----------------------------------------------------
    # One hour as a dict, with None where the forecast has a gap.
    def at(self, i: int) -> Dict[str, Optional[float]]:
        def pick(seq: Sequence, idx: int):
            return seq[idx] if idx < len(seq) else None
        return {
            "time": self.times[i],
            "temperature_c": pick(self.temperature_c, i),
            "humidity_pct": pick(self.humidity_pct, i),
            "precipitation_mm": pick(self.precipitation_mm, i),
            "wind_kph": pick(self.wind_kph, i),
        }

    # --- HourlyWeather.current_index -----------------------------------------
    # Where "now" sits in the series, by the location's clock.
    def current_index(self) -> Optional[int]:
        if not self.current_time:
            return None
        hour = self.current_time[:13] + ":00"
        try:
            return self.times.index(hour)
        except ValueError:
            return None


# --- WetRun ------------------------------------------------------------------
# One unbroken stretch of wet leaf.
@dataclass
class WetRun:
    start_time: str
    hours: int
    mean_temperature_c: Optional[float]
    rain_mm: float

    @property
    def date(self) -> str:
        return self.start_time[:10]


# --- RiskAssessment ----------------------------------------------------------
# What this file returns. `level` is "high", "moderate", "low" or "unknown".
@dataclass
class RiskAssessment:
    level: str
    reason: str
    favourable_days: List[Dict] = field(default_factory=list)
    days_assessed: int = 0
    sources: List[str] = field(default_factory=list)
    heuristic: bool = True
    method: str = "multi_day_wetness"
    notes: List[str] = field(default_factory=list)


# --- find_wet_runs -----------------------------------------------------------
# Walks the whole hourly series and returns every unbroken wet stretch. The
# walk does not stop at midnight, so a long wet night is counted as one run
# instead of being split into two short ones.
def find_wet_runs(hourly: HourlyWeather) -> List[WetRun]:
    runs: List[WetRun] = []
    start = None
    temps: List[float] = []
    rain = 0.0

    def close(end_index: int):
        nonlocal start, temps, rain
        if start is not None:
            runs.append(WetRun(
                start_time=hourly.times[start],
                hours=end_index - start,
                mean_temperature_c=(sum(temps) / len(temps)) if temps else None,
                rain_mm=round(rain, 2),
            ))
        start, temps, rain = None, [], 0.0

    for i in range(len(hourly)):
        hour = hourly.at(i)
        humidity, precip = hour["humidity_pct"], hour["precipitation_mm"]
        if humidity is None and precip is None:
            close(i)          # a gap in the data ends the run; nothing invented
            continue
        wet = (humidity is not None and humidity >= WET_HUMIDITY_PCT) or \
              (precip is not None and precip > 0)
        if wet:
            if start is None:
                start = i
            if hour["temperature_c"] is not None:
                temps.append(hour["temperature_c"])
            if precip:
                rain += precip
        else:
            close(i)
    close(len(hourly))
    return runs


# --- blast_required_wet_hours ------------------------------------------------
# Minimum hours of dew that rice blast needs at a given temperature, from the
# measured pairs in Barksdale & Jones (1965), interpolated in between.
# Returns None where infection is not expected at all.
_BLAST_CURVE = [(15.6, 12.2), (18.3, 10.9), (21.1, 9.7), (23.9, 8.6), (26.7, 7.7)]


def blast_required_wet_hours(temperature_c: float) -> Optional[float]:
    if temperature_c < 10 or temperature_c > 32:
        return None
    if temperature_c <= _BLAST_CURVE[0][0]:
        return _BLAST_CURVE[0][1]
    if temperature_c >= _BLAST_CURVE[-1][0]:
        return _BLAST_CURVE[-1][1]
    for (t1, h1), (t2, h2) in zip(_BLAST_CURVE, _BLAST_CURVE[1:]):
        if t1 <= temperature_c <= t2:
            span = (temperature_c - t1) / (t2 - t1)
            return h1 + span * (h2 - h1)
    return None


# --- _days_in_window ---------------------------------------------------------
# How many separate calendar days the series covers.
def _days_in_window(hourly: HourlyWeather) -> int:
    return len({t[:10] for t in hourly.times})


# --- _level_from_days --------------------------------------------------------
# Favourable-day count to risk level. This step is the engineering choice.
def _level_from_days(count: int) -> str:
    if count >= FAVOURABLE_DAYS_FOR_HIGH:
        return "high"
    if count >= FAVOURABLE_DAYS_FOR_MODERATE:
        return "moderate"
    return "low"


# --- _wetness_model ----------------------------------------------------------
# Shared machinery for the three leaf-wetness diseases. `required` returns the
# hours of wetness needed at a given mean temperature, or None if that
# temperature rules infection out.
def _wetness_model(hourly, required, label, sources, min_hours_note=None):
    runs = find_wet_runs(hourly)
    favourable: Dict[str, Dict] = {}
    for run in runs:
        if run.mean_temperature_c is None:
            continue
        need = required(run.mean_temperature_c)
        if need is None or run.hours < need:
            continue
        best = favourable.get(run.date)
        if best is None or run.hours > best["wet_hours"]:
            favourable[run.date] = {
                "date": run.date,
                "wet_hours": run.hours,
                "hours_needed_at_that_temperature": round(need, 1),
                "mean_temperature_c": round(run.mean_temperature_c, 1),
                "rain_mm": run.rain_mm,
            }
    days = sorted(favourable.values(), key=lambda d: d["date"])
    level = _level_from_days(len(days))
    if days:
        reason = (f"{len(days)} of the {_days_in_window(hourly)} days assessed had "
                  f"long enough leaf wetness at a temperature {label} can infect "
                  f"at (longest: {max(d['wet_hours'] for d in days)} hours).")
    else:
        reason = (f"No day in the {_days_in_window(hourly)} assessed had leaf "
                  f"wetness long enough at a temperature {label} can infect at.")
    notes = ["Leaf wetness is estimated from humidity at or above 90% or rain, "
             "because a phone has no leaf-wetness sensor."]
    if min_hours_note:
        notes.append(min_hours_note)
    return RiskAssessment(
        level=level, reason=reason, favourable_days=days,
        days_assessed=_days_in_window(hourly), sources=sources, notes=notes,
    )


# --- _blast_risk -------------------------------------------------------------
def _blast_risk(hourly: HourlyWeather) -> RiskAssessment:
    return _wetness_model(
        hourly, blast_required_wet_hours, "blast",
        ["barksdale_jones_1965", "yoshino_blast"],
        "Hours needed come from measured minimum dew periods: about 12 hours at "
        "16 C falling to about 8 hours at 27 C.",
    )


# --- _brown_spot_risk --------------------------------------------------------
def _brown_spot_risk(hourly: HourlyWeather) -> RiskAssessment:
    def required(t):
        if 20 <= t <= 30:
            return 16.0
        return None
    out = _wetness_model(
        hourly, required, "brown spot", ["percich_1997", "obusan_1982"],
        "High infection was measured with continuous wet periods of 16 hours or "
        "more at 25-30 C.",
    )
    out.notes.append(
        "Brown spot is above all a disease of stress. Weather alone understates "
        "it on a potassium-short or drought-stressed crop, so check nutrition and "
        "water supply whatever this risk level says."
    )
    out.sources = out.sources + ["brown_spot_review"]
    return out


# --- _leaf_rust_risk ---------------------------------------------------------
def _leaf_rust_risk(hourly: HourlyWeather) -> RiskAssessment:
    def required(t):
        if t > 32 or t < 2:
            return None
        if 15 <= t <= 25:
            return 6.0
        if 8 <= t < 15:
            return 12.0
        return 14.0
    return _wetness_model(
        hourly, required, "leaf rust", ["uga_leaf_rust", "fao_wheat_rusts"],
        "Infection can occur in six to eight hours of dew at 15-25 C; cooler "
        "nights need longer, about 12 hours at 10 C.",
    )


# --- _bacterial_blight_risk --------------------------------------------------
# Bacterial blight is not a leaf-wetness disease: the bacteria are splashed and
# blown from the ooze on existing lesions. So this looks at rain, wind, warmth
# and humidity per day instead of wet runs.
def _bacterial_blight_risk(hourly: HourlyWeather) -> RiskAssessment:
    by_day: Dict[str, Dict] = {}
    for i in range(len(hourly)):
        h = hourly.at(i)
        day = by_day.setdefault(h["time"][:10], {
            "date": h["time"][:10], "rain_mm": 0.0,
            "max_temperature_c": None, "max_humidity_pct": None,
            "max_wind_kph": None, "hours_in_band": 0,
        })
        if h["precipitation_mm"]:
            day["rain_mm"] += h["precipitation_mm"]
        for key, value in (("max_temperature_c", h["temperature_c"]),
                           ("max_humidity_pct", h["humidity_pct"]),
                           ("max_wind_kph", h["wind_kph"])):
            if value is not None and (day[key] is None or value > day[key]):
                day[key] = value
        if h["temperature_c"] is not None and 25 <= h["temperature_c"] <= 34:
            day["hours_in_band"] += 1

    favourable = []
    for day in sorted(by_day.values(), key=lambda d: d["date"]):
        wet_enough = day["rain_mm"] > 5 or (day["max_humidity_pct"] or 0) >= 90
        if wet_enough and day["hours_in_band"] >= 4 and \
                (day["max_humidity_pct"] or 0) > 70:
            day["rain_mm"] = round(day["rain_mm"], 1)
            favourable.append(day)

    level = _level_from_days(len(favourable))
    windy = [d for d in favourable if (d["max_wind_kph"] or 0) >= 20]
    reason = (
        f"{len(favourable)} of the {len(by_day)} days assessed had rain or very "
        f"high humidity together with hours in the 25-34 C band that this "
        f"bacterium spreads in."
        if favourable else
        f"No day in the {len(by_day)} assessed combined rain or very high "
        f"humidity with the 25-34 C band this bacterium spreads in."
    )
    if windy:
        reason += (f" {len(windy)} of those days also had winds of 20 km/h or "
                   f"more, which drives the spread further.")
    return RiskAssessment(
        level=level, reason=reason, favourable_days=favourable,
        days_assessed=len(by_day), sources=["irri_blb"],
        notes=["Bacterial blight spreads in wind-driven rain and in flood water, "
               "not through leaf wetness, so this model counts rain, wind, "
               "warmth and humidity rather than hours of dew.",
               "High nitrogen and a susceptible variety raise the risk more than "
               "weather does."],
        method="multi_day_rain_wind",
    )


# --- NOT_WEATHER_RATED -------------------------------------------------------
# Diseases that a weather series cannot rate, with the reason and what to do
# instead. Returning "unknown" here is deliberate: inventing a risk level for
# these is how the previous version of this engine gave wrong advice.
NOT_WEATHER_RATED: Dict[str, Dict] = {
    "tungro": {
        "reason": "Tungro only moves when a green leafhopper carries it, so "
                  "weather cannot rate the risk. Count the insects instead.",
        "sources": ["tnau_glh", "icar_crri_glh"],
    },
    "crown_root_rot": {
        "reason": "Crown and root rot is already in the soil and stubble. The "
                  "yield loss comes from moisture and heat stress during grain "
                  "filling, which today's weather cannot tell you, and wet "
                  "weather actually holds the whiteheads back.",
        "sources": ["grdc_crown_rot"],
    },
    "loose_smut": {
        "reason": "Loose smut infects only at flowering, and by the time the "
                  "smutted heads show, the infection happened in the previous "
                  "crop. There is nothing for current weather to predict.",
        "sources": ["agvic_loose_smut"],
    },
}

_MODELS = {
    "blast": _blast_risk,
    "brown_spot": _brown_spot_risk,
    "bacterial_blight": _bacterial_blight_risk,
    "leaf_rust": _leaf_rust_risk,
}


# --- assess_infection_risk ---------------------------------------------------
# The one function the engine calls.
#
#   disease_key  knowledge base key, e.g. "blast"
#   hourly       HourlyWeather, or None when only a single reading is available
#   snapshot     the single current reading (temperature, humidity, rainfall),
#                used as a fallback
#
# With only a snapshot the answer is capped at MODERATE and labelled as such: a
# single reading cannot show how long the leaf stayed wet, so it must never
# produce a HIGH.
def assess_infection_risk(disease_key: str,
                          hourly: Optional[HourlyWeather] = None,
                          snapshot: Optional[Dict] = None) -> RiskAssessment:
    if disease_key == "healthy":
        return RiskAssessment(level="low", reason="No disease detected.",
                              heuristic=False, method="none")

    if disease_key in NOT_WEATHER_RATED:
        entry = NOT_WEATHER_RATED[disease_key]
        return RiskAssessment(
            level="unknown", reason=entry["reason"],
            sources=entry["sources"], heuristic=False, method="not_weather_rated",
        )

    model = _MODELS.get(disease_key)
    if model is None:
        return RiskAssessment(
            level="unknown",
            reason=f"No infection model is defined for {disease_key}.",
            heuristic=False, method="none",
        )

    if hourly is not None and len(hourly) > 0:
        return model(hourly)

    return _snapshot_risk(disease_key, snapshot)


# --- _snapshot_risk ----------------------------------------------------------
# Fallback when the hourly series is not available (offline, or the forecast
# call failed). Never returns HIGH.
def _snapshot_risk(disease_key: str, snapshot: Optional[Dict]) -> RiskAssessment:
    note = ("Only a single current reading was available, not an hourly series, "
            "so this is a snapshot: it cannot show how long the leaf stayed wet. "
            "Capped at moderate for that reason.")
    if not snapshot:
        return RiskAssessment(
            level="unknown",
            reason="Weather data unavailable, so the infection risk cannot be "
                   "assessed.",
            heuristic=False, method="snapshot",
        )
    temperature = snapshot.get("temperature_c")
    humidity = snapshot.get("humidity_pct")
    rain = snapshot.get("rainfall_mm")
    if temperature is None or humidity is None:
        return RiskAssessment(
            level="unknown",
            reason="The weather reading was incomplete, so the infection risk "
                   "cannot be assessed. Nothing was assumed in place of the "
                   "missing value.",
            heuristic=False, method="snapshot", notes=[note],
        )

    bands = {
        "blast": (20, 30), "brown_spot": (20, 30),
        "leaf_rust": (15, 25), "bacterial_blight": (25, 34),
    }
    low, high = bands[disease_key]
    wet_now = humidity >= WET_HUMIDITY_PCT or bool(rain)
    in_band = low <= temperature <= high
    if wet_now and in_band:
        level, reason = "moderate", (
            f"Right now it is wet and in the {low}-{high} C band this disease "
            f"infects in. That is a snapshot, not a measured wet period.")
    elif in_band and humidity >= 70:
        level, reason = "moderate", (
            f"Right now the temperature is in the {low}-{high} C band and the "
            f"humidity is raised, but the leaf is not wet.")
    else:
        level, reason = "low", (
            "The current reading is outside the conditions this disease infects "
            "in.")
    return RiskAssessment(
        level=level, reason=reason, days_assessed=0,
        sources=["barksdale_jones_1965"] if disease_key == "blast" else [],
        method="snapshot", notes=[note],
    )
