"""Tests for the multi-day infection-risk models and the spray window."""

import pytest

from recommend.risk_models import (
    HourlyWeather, assess_infection_risk, blast_required_wet_hours,
    find_wet_runs,
)
from recommend.spray_window import delta_t, find_spray_window, wet_bulb_temperature


# --- helpers ----------------------------------------------------------------

def series(hours, humidity, temperature, rain=None, wind=None, current=None):
    """Build an hourly series starting at 2026-07-01T00:00."""
    times = []
    day, hour = 1, 0
    for _ in range(hours):
        times.append(f"2026-07-{day:02d}T{hour:02d}:00")
        hour += 1
        if hour == 24:
            hour, day = 0, day + 1
    def spread(value):
        return value if isinstance(value, list) else [value] * hours
    return HourlyWeather(
        times=times,
        temperature_c=spread(temperature),
        humidity_pct=spread(humidity),
        precipitation_mm=spread(rain if rain is not None else 0.0),
        wind_kph=spread(wind if wind is not None else 6.0),
        current_time=current or times[0],
    )


# --- wet runs ---------------------------------------------------------------

def test_wet_run_is_not_cut_at_midnight():
    """A wet night that starts at 20:00 and ends at 04:00 is one run of eight
    hours, not two short ones. Splitting it would hide every night infection."""
    humidity = [50] * 20 + [95] * 8 + [50] * 20
    runs = find_wet_runs(series(48, humidity, 24.0))
    assert len(runs) == 1
    assert runs[0].hours == 8
    assert runs[0].start_time == "2026-07-01T20:00"


def test_rain_counts_as_wet_even_at_lower_humidity():
    runs = find_wet_runs(series(5, 60, 25.0, rain=[0, 0.4, 0.4, 0, 0]))
    assert [r.hours for r in runs] == [2]


def test_a_gap_in_the_data_ends_the_run_instead_of_being_filled_in():
    humidity = [95, 95, None, 95, 95]
    runs = find_wet_runs(series(5, humidity, 25.0, rain=[0, 0, None, 0, 0]))
    assert [r.hours for r in runs] == [2, 2]


# --- blast ------------------------------------------------------------------

@pytest.mark.parametrize("temperature, expected", [
    (15.6, 12.2), (21.1, 9.7), (26.7, 7.7),
])
def test_blast_hours_match_the_measured_dew_periods(temperature, expected):
    assert blast_required_wet_hours(temperature) == pytest.approx(expected, abs=0.05)


def test_blast_hours_fall_as_it_gets_warmer():
    assert blast_required_wet_hours(18.0) > blast_required_wet_hours(25.0)


def test_blast_needs_no_hours_outside_its_temperature_range():
    assert blast_required_wet_hours(5) is None
    assert blast_required_wet_hours(36) is None


def test_blast_ten_wet_hours_at_22c_is_favourable_but_eight_is_not():
    """At 22 C about 9.5 hours of dew are needed, so ten hours on three nights
    clears the bar and eight hours never does - even though eight hours would
    be plenty at 27 C. This temperature dependence is the whole point of the
    model."""
    long_night = ([50] * 14 + [95] * 10) * 3
    short_night = ([50] * 16 + [95] * 8) * 3
    high = assess_infection_risk("blast", series(72, long_night, 22.0))
    low = assess_infection_risk("blast", series(72, short_night, 22.0))
    assert high.level == "high"
    assert low.level == "low"
    assert high.days_assessed == 3
    assert high.favourable_days[0]["wet_hours"] == 10
    # The same eight hours WOULD be favourable in warmer weather.
    assert assess_infection_risk("blast", series(72, short_night, 27.0)).level == "high"


def test_same_wetness_is_not_favourable_when_it_is_too_cold():
    cold = assess_infection_risk("blast", series(72, ([50] * 15 + [95] * 9) * 3, 8.0))
    assert cold.level == "low"


# --- other diseases ---------------------------------------------------------

def test_brown_spot_needs_sixteen_hours_and_warns_about_stress():
    wet = assess_infection_risk("brown_spot",
                                series(72, ([50] * 6 + [95] * 18) * 3, 27.0))
    assert wet.level == "high"
    assert any("stress" in n.lower() for n in wet.notes)


def test_leaf_rust_can_infect_in_six_hours_of_dew():
    out = assess_infection_risk("leaf_rust", series(72, ([50] * 17 + [95] * 7) * 3, 20.0))
    assert out.level == "high"


def test_leaf_rust_needs_longer_when_the_night_is_cold():
    out = assess_infection_risk("leaf_rust", series(72, ([50] * 17 + [95] * 7) * 3, 10.0))
    assert out.level == "low"


def test_bacterial_blight_uses_rain_and_wind_not_leaf_wetness():
    out = assess_infection_risk(
        "bacterial_blight",
        series(72, 85, 30.0, rain=[2.0] * 72, wind=[25.0] * 72),
    )
    assert out.level == "high"
    assert out.method == "multi_day_rain_wind"
    assert "20 km/h" in out.reason


def test_dry_weather_is_low_risk_for_bacterial_blight():
    out = assess_infection_risk("bacterial_blight", series(72, 40, 30.0))
    assert out.level == "low"


@pytest.mark.parametrize("disease, word", [
    ("tungro", "leafhopper"),
    ("crown_root_rot", "stress"),
    ("loose_smut", "flowering"),
])
def test_diseases_weather_cannot_rate_return_unknown(disease, word):
    out = assess_infection_risk(disease, series(72, 95, 25.0, rain=[5.0] * 72))
    assert out.level == "unknown"
    assert word in out.reason.lower()
    assert out.heuristic is False


# --- snapshot fallback ------------------------------------------------------

def test_snapshot_cannot_produce_high_risk():
    out = assess_infection_risk("blast", None, {
        "temperature_c": 26, "humidity_pct": 99, "rainfall_mm": 10,
    })
    assert out.level == "moderate"
    assert out.method == "snapshot"


def test_snapshot_with_missing_humidity_is_unknown():
    out = assess_infection_risk("blast", None, {
        "temperature_c": 26, "humidity_pct": None, "rainfall_mm": 0,
    })
    assert out.level == "unknown"
    assert "nothing was assumed" in out.reason.lower()


# --- spray window -----------------------------------------------------------

def test_wet_bulb_and_delta_t_are_zero_at_saturation():
    assert wet_bulb_temperature(25, 100) == pytest.approx(25, abs=0.4)
    assert delta_t(25, 100) == pytest.approx(0, abs=0.4)


def test_delta_t_rises_as_the_air_dries():
    assert delta_t(30, 30) > delta_t(30, 80)


def test_a_calm_hour_is_rejected_as_a_possible_inversion():
    window = find_spray_window(series(12, 55, 26.0, wind=[0.5] * 12))
    assert window.found is False
    assert any("still" in r["why_not"] for r in window.rejected_examples)


def test_a_windy_hour_is_rejected():
    window = find_spray_window(series(12, 55, 26.0, wind=[30.0] * 12))
    assert window.found is False
    assert any("too strong" in r["why_not"] for r in window.rejected_examples)


def test_rain_within_three_hours_is_rejected():
    window = find_spray_window(series(8, 60, 26.0, rain=[0, 0, 2, 2, 2, 2, 2, 2]))
    assert window.found is False


def test_a_suitable_hour_is_found_and_explained():
    window = find_spray_window(series(12, 60, 26.0, wind=[8.0] * 12))
    assert window.found is True
    assert window.start_time == "2026-07-01T00:00"
    assert 2 <= window.conditions["delta_t"] <= 8
    assert "Delta T" in window.reason


def test_the_window_starts_from_now_not_from_the_start_of_the_series():
    hourly = series(24, 60, 26.0, wind=[8.0] * 24, current="2026-07-01T10:00")
    window = find_spray_window(hourly)
    assert window.start_time == "2026-07-01T10:00"


def test_no_forecast_means_no_invented_window():
    window = find_spray_window(None)
    assert window.found is False
    assert "no hourly forecast" in window.reason.lower()


def test_no_current_hour_means_no_window_rather_than_one_in_the_past():
    """The series starts three days back. If the forecast does not say which hour
    is now, a window must not be guessed from the first hour in the series."""
    hourly = series(24, 60, 26.0, wind=[8.0] * 24)
    hourly.current_time = None
    window = find_spray_window(hourly)
    assert window.found is False
    assert "current hour" in window.reason.lower()
