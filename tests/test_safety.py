"""Checks that known-bad advice and made-up weather values can't come back."""

import json
from pathlib import Path

import pytest

from knowledge.knowledge_base import RICE_KNOWLEDGE, WHEAT_KNOWLEDGE
from weather import client as weather_client

ANDROID_KB = Path(__file__).resolve().parents[1] / "android/app/src/main/assets/knowledge_base.json"


def all_treatments():
    for crop, kb in (("rice", RICE_KNOWLEDGE), ("wheat", WHEAT_KNOWLEDGE)):
        for key, info in kb.items():
            for stage, plan in info.treatments.items():
                yield f"{crop}|{key}", stage.value, vars(plan)


def test_no_antibiotics_recommended():
    for key, stage, plan in all_treatments():
        text = json.dumps(plan).lower()
        assert not any(word in text for word in ("strepto", "tetracycline")), (key, stage)


def test_android_treatments_match_server():
    android = json.loads(ANDROID_KB.read_text(encoding="utf-8"))["diseases"]
    for key, stage, plan in all_treatments():
        assert android[key]["treatments"][stage] == plan, (key, stage)


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


@pytest.mark.parametrize("current_time, expected", [
    ("2026-07-01T14:15", (91, 3.5)),    # quarter-hour reading -> 14:00 row
    ("2026-07-01T20:00", (None, None)),  # hour missing -> no invented value
])
def test_weather_uses_location_hour_and_never_invents(monkeypatch, tmp_path, current_time, expected):
    data = {
        "current_weather": {"time": current_time, "temperature": 27.0, "windspeed": 5.0},
        "hourly": {
            "time": ["2026-07-01T13:00", "2026-07-01T14:00"],
            "relative_humidity_2m": [60, 91],
            "precipitation": [0.0, 3.5],
        },
    }
    monkeypatch.setattr(weather_client, "_CACHE_FILE", tmp_path / "cache.json")
    monkeypatch.setattr(weather_client.requests, "get", lambda *a, **k: FakeResponse(data))
    reading = weather_client.WeatherClient().get_weather(12.9, 77.6)
    assert (reading.humidity_pct, reading.rainfall_mm) == expected
