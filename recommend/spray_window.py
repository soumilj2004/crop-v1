# =============================================================================
# FILE: recommend/spray_window.py
#
# WHAT THIS FILE DOES (simple English):
#   Finds the next few hours in which it is actually sensible to spray.
#
#   Telling a farmer "spray this" is only half an answer. Sprayed into a dead
#   calm, the droplets hang in the air and drift onto someone else's field.
#   Sprayed into a hot dry wind, they evaporate before they land. Sprayed
#   before rain, they wash off. So this file walks the next 48 hours of the
#   forecast and looks for hours where:
#
#     - the wind is between 3 and 15 km/h (enough to carry the spray onto the
#       leaf, not enough to carry it away, and not the still air that signals a
#       temperature inversion),
#     - Delta T is between 2 and 8 (Delta T is the air temperature minus the
#       wet-bulb temperature; it measures how fast a droplet evaporates),
#     - it is not raining, and no rain is forecast for the next three hours.
#
#   The wind and Delta T limits are published spray guidance. The three-hour
#   rain-free window is an engineering choice standing in for the product's own
#   rainfastness period, and is marked as a heuristic in the output. The
#   product label always takes precedence over all of it.
# =============================================================================

"""Finds the next suitable spray window in the coming 48 hours."""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from recommend.risk_models import HourlyWeather

# Published spray guidance (GRDC, Agriculture Victoria).
WIND_MIN_KPH = 3.0
WIND_MAX_KPH = 15.0
DELTA_T_MIN = 2.0
DELTA_T_MAX = 8.0

# ENGINEERING CHOICE: hours that must stay rain-free after spraying, standing in
# for the product's own rainfastness period. Reported as a heuristic.
RAIN_FREE_HOURS_AFTER = 3
LOOKAHEAD_HOURS = 48


# --- wet_bulb_temperature ----------------------------------------------------
# Wet-bulb temperature from air temperature and relative humidity, using
# Stull's (2011) empirical formula. Accurate to about 0.3 C in ordinary field
# conditions, which is enough to judge Delta T.
def wet_bulb_temperature(temperature_c: float, humidity_pct: float) -> float:
    t, rh = float(temperature_c), float(humidity_pct)
    rh = min(max(rh, 1.0), 100.0)
    return (t * math.atan(0.151977 * math.sqrt(rh + 8.313659))
            + math.atan(t + rh)
            - math.atan(rh - 1.676331)
            + 0.00391838 * (rh ** 1.5) * math.atan(0.023101 * rh)
            - 4.686035)


# --- delta_t -----------------------------------------------------------------
# Air temperature minus wet-bulb temperature: how hard the air is pulling
# moisture out of a spray droplet.
def delta_t(temperature_c: Optional[float],
            humidity_pct: Optional[float]) -> Optional[float]:
    if temperature_c is None or humidity_pct is None:
        return None
    return round(temperature_c - wet_bulb_temperature(temperature_c, humidity_pct), 1)


# --- SprayWindow -------------------------------------------------------------
# The answer: when to spray, or why there is no good time.
@dataclass
class SprayWindow:
    found: bool
    start_time: Optional[str] = None
    hours: int = 0
    reason: str = ""
    conditions: Dict = field(default_factory=dict)
    rejected_examples: List[Dict] = field(default_factory=list)
    sources: List[str] = field(default_factory=lambda: ["grdc_spraying",
                                                        "agvic_spray_drift",
                                                        "stull_2011"])
    heuristic: bool = True


# --- _check_hour -------------------------------------------------------------
# Tests one hour against the limits. Returns None if it is suitable, otherwise
# the reason it is not.
def _check_hour(hour: Dict, rain_ahead: Optional[float]) -> Optional[str]:
    wind = hour["wind_kph"]
    temperature = hour["temperature_c"]
    humidity = hour["humidity_pct"]

    if hour["precipitation_mm"]:
        return "it is raining"
    if rain_ahead is None:
        return "the forecast does not reach far enough ahead to be sure it stays dry"
    if rain_ahead > 0:
        return f"rain is forecast within {RAIN_FREE_HOURS_AFTER} hours"
    if wind is None:
        return "no wind forecast for this hour"
    if wind < WIND_MIN_KPH:
        return (f"the air is almost still ({wind:.0f} km/h), which can mean a "
                f"temperature inversion and long-distance drift")
    if wind > WIND_MAX_KPH:
        return f"the wind is too strong ({wind:.0f} km/h)"
    dt = delta_t(temperature, humidity)
    if dt is None:
        return "temperature or humidity is missing, so Delta T cannot be worked out"
    if dt < DELTA_T_MIN:
        return (f"Delta T is only {dt}, so droplets will sit on the leaf without "
                f"drying and may run off")
    if dt > DELTA_T_MAX:
        return f"Delta T is {dt}, so droplets will evaporate before they land"
    return None


# --- find_spray_window -------------------------------------------------------
# Walks forward from now and returns the first run of suitable hours.
def find_spray_window(hourly: Optional[HourlyWeather]) -> SprayWindow:
    if hourly is None or len(hourly) == 0:
        return SprayWindow(
            found=False,
            reason="No hourly forecast was available, so a spray window cannot "
                   "be worked out. Check the wind and the sky yourself before "
                   "spraying.",
        )

    start_index = hourly.current_index()
    if start_index is None:
        # The series reaches three days back, so without knowing which hour is
        # "now" any window found could already be in the past. Say so instead.
        return SprayWindow(
            found=False,
            reason="The forecast did not say what the current hour is at this "
                   "location, so a spray window cannot be placed in time. Check "
                   "the wind and the sky yourself before spraying.",
        )

    rejected: List[Dict] = []
    window_start = None
    window_hours = 0
    window_conditions: Dict = {}

    for i in range(start_index, min(start_index + LOOKAHEAD_HOURS, len(hourly))):
        hour = hourly.at(i)
        ahead = hourly.precipitation_mm[i + 1:i + 1 + RAIN_FREE_HOURS_AFTER] \
            if i + 1 + RAIN_FREE_HOURS_AFTER <= len(hourly) else None
        rain_ahead = None
        if ahead is not None:
            values = [v for v in ahead if v is not None]
            rain_ahead = sum(values) if len(values) == len(ahead) else None

        problem = _check_hour(hour, rain_ahead)
        if problem is None:
            if window_start is None:
                window_start = hour["time"]
                window_conditions = {
                    "wind_kph": hour["wind_kph"],
                    "temperature_c": hour["temperature_c"],
                    "humidity_pct": hour["humidity_pct"],
                    "delta_t": delta_t(hour["temperature_c"], hour["humidity_pct"]),
                }
            window_hours += 1
        elif window_start is not None:
            break            # the first suitable run has ended; report it
        elif len(rejected) < 3:
            rejected.append({"time": hour["time"], "why_not": problem})

    if window_start is None:
        return SprayWindow(
            found=False,
            reason="No suitable spray window in the next 48 hours: the wind, "
                   "Delta T or rain rules out every hour. Wait, and check again.",
            rejected_examples=rejected,
        )

    c = window_conditions
    return SprayWindow(
        found=True,
        start_time=window_start,
        hours=window_hours,
        reason=(f"From {window_start.replace('T', ' ')} there are {window_hours} "
                f"hour(s) with wind around {c['wind_kph']:.0f} km/h and Delta T "
                f"{c['delta_t']}, and no rain forecast for "
                f"{RAIN_FREE_HOURS_AFTER} hours after it."),
        conditions=c,
        rejected_examples=rejected,
    )


# --- describe_limits ---------------------------------------------------------
# The rules themselves, so a response can show what it was judged against.
def describe_limits() -> Dict:
    return {
        "wind_kph": {"min": WIND_MIN_KPH, "max": WIND_MAX_KPH,
                     "basis": "published spray guidance", "heuristic": False},
        "delta_t": {"min": DELTA_T_MIN, "max": DELTA_T_MAX,
                    "basis": "published spray guidance", "heuristic": False},
        "rain_free_hours_after": {"value": RAIN_FREE_HOURS_AFTER,
                                  "basis": "engineering choice standing in for "
                                           "the product's rainfastness period",
                                  "heuristic": True},
    }
