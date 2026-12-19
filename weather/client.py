# =============================================================================
# FILE: weather/client.py
#
# WHAT THIS FILE DOES (simple English):
#   Gets the CURRENT weather where the user is, so the treatment advice can
#   take the weather into account (e.g. do not spray before rain; fungi spread
#   fast in warm, humid weather).
#
#   1. Finds the approximate location from the internet connection
#      (IP geolocation via ip-api.com) - no GPS needed.
#   2. Asks Open-Meteo (a free weather API, no key needed) for temperature,
#      humidity, rainfall and wind at that location.
#   3. Keeps results in memory for a few minutes so we do not call the API
#      for every photo.
#   4. Saves the last good reading to logs/weather_cache.json. If the
#      internet is down during a demo, that saved reading is used and is
#      clearly labelled as "cached", never shown as live.
#
#   Tip before a demo:  python -m weather.client --prime
# =============================================================================

"""
CropGuard AI - Real Weather Integration
Uses Open-Meteo (free, no API key) + IP-based geolocation.
"""

import json
import time
from datetime import datetime
from pathlib import Path

import requests
from dataclasses import dataclass
from typing import Dict, List, Optional

# Disk-backed fallback so a dead/blocked network cannot take the demo down.
# Written on every successful live fetch; read only when the live fetch fails.
_CACHE_FILE = Path(__file__).resolve().parent.parent / "logs" / "weather_cache.json"
# Give up on a network call after 4 seconds so the page never hangs.
_NET_TIMEOUT = 4  # seconds - short, so an unreachable API fails fast instead of hanging the UI


# --- LocationData ------------------------------------------------------------
# Latitude/longitude and city of the user.
@dataclass
class LocationData:
    latitude: float
    longitude: float
    city: str
    country: str
    source: str = "ip_api"


# --- WeatherData -------------------------------------------------------------
# The four weather values the recommendation engine uses.
@dataclass
class WeatherData:
    temperature_c: float
    humidity_pct: Optional[float]
    rainfall_mm: Optional[float]
    wind_kph: float
    source: str = "open_meteo"


# --- WeatherClient -----------------------------------------------------------
# Fetches location + weather and handles caching.
class WeatherClient:
    """Client for fetching real weather data."""
    
    def __init__(self):
        self._location_cache: Optional[LocationData] = None
        self._location_cache_time: float = 0
        self._weather_cache: Optional[WeatherData] = None
        self._weather_cache_time: float = 0
        self._hourly_cache = None
        self._hourly_cache_key = None
        self._hourly_cache_time: float = 0
        self.LOCATION_CACHE_TTL = 3600  # 1 hour
        self.WEATHER_CACHE_TTL = 300    # 5 minutes
        self.HOURLY_CACHE_TTL = 1800    # 30 minutes - hourly data changes slowly
    
    # --- WeatherClient.get_location ------------------------------------------
    # Approximate location from the IP address (cached for 1 hour).
    def get_location(self) -> Optional[LocationData]:
        """Get user's approximate location via IP geolocation."""
        # Check cache
        if self._location_cache and (time.time() - self._location_cache_time) < self.LOCATION_CACHE_TTL:
            return self._location_cache
        
        try:
            # Use ip-api.com (free, no key, generous limits)
            resp = requests.get("http://ip-api.com/json/", timeout=_NET_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            
            if data.get("status") == "success":
                loc = LocationData(
                    latitude=data["lat"],
                    longitude=data["lon"],
                    city=data.get("city", "Unknown"),
                    country=data.get("country", "Unknown"),
                    source="ip_api"
                )
                self._location_cache = loc
                self._location_cache_time = time.time()
                return loc
            else:
                print(f"IP geolocation failed: {data.get('message', 'Unknown error')}")
                return None
                
        except Exception as e:
            print(f"IP geolocation error: {e}")
            return None
    
    # --- WeatherClient.get_weather -------------------------------------------
    # Current weather from Open-Meteo for a latitude/longitude
    # (cached for 5 minutes). Also saves a copy to disk.
    def get_weather(self, latitude: float, longitude: float) -> Optional[WeatherData]:
        """Fetch current weather from Open-Meteo."""
        # Check cache
        if self._weather_cache and (time.time() - self._weather_cache_time) < self.WEATHER_CACHE_TTL:
            return self._weather_cache
        
        try:
            params = {
                "latitude": latitude,
                "longitude": longitude,
                "current_weather": "true",
                "hourly": "relative_humidity_2m,precipitation",
                "timezone": "auto",
            }
            resp = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=_NET_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            
            current = data.get("current_weather", {})
            hourly = data.get("hourly", {})
            
            temp = current.get("temperature")
            wind = current.get("windspeed")
            
            if temp is None:
                return None
            
            # Humidity and rain come as hourly lists - pick the value for the
            # current hour, using the location's own clock (not this PC's).
            # A missing value stays None, so the risk is reported as unknown
            # instead of being worked out from a made-up number.
            humidity = None
            rainfall = None
            hour = (current.get("time") or "")[:13] + ":00"
            times = hourly.get("time") or []
            if hour in times:
                idx = times.index(hour)
                humidity = (hourly.get("relative_humidity_2m") or [None] * len(times))[idx]
                rainfall = (hourly.get("precipitation") or [None] * len(times))[idx]
            
            weather = WeatherData(
                temperature_c=temp,
                humidity_pct=humidity,
                rainfall_mm=rainfall,
                wind_kph=wind if wind is not None else 0.0,
                source="open_meteo"
            )
            self._weather_cache = weather
            self._weather_cache_time = time.time()
            self._save_disk_cache(weather, latitude, longitude)
            return weather
            
        except Exception as e:
            print(f"Open-Meteo weather error: {e}")
            return None
    
    # --- WeatherClient.get_hourly_series -------------------------------------
    # Hourly weather for a few days behind and a few days ahead, which is what
    # the infection-risk models need: how LONG the leaf stayed wet, and how warm
    # it was while it did.
    #
    # Times come back in the location's own clock, so "the current hour" is the
    # farmer's hour and not this computer's.
    def get_hourly_series(self, latitude: float, longitude: float):
        """Fetch past 3 days + next 3 days of hourly weather. None on failure."""
        from recommend.risk_models import HourlyWeather

        cache_key = (round(float(latitude), 2), round(float(longitude), 2))
        if (self._hourly_cache and self._hourly_cache_key == cache_key
                and (time.time() - self._hourly_cache_time) < self.HOURLY_CACHE_TTL):
            return self._hourly_cache

        try:
            params = {
                "latitude": latitude,
                "longitude": longitude,
                "hourly": "temperature_2m,relative_humidity_2m,precipitation,"
                          "wind_speed_10m",
                # Both the current and the legacy current_weather blocks are
                # requested: whichever comes back tells us which hour is "now" at
                # the location, which is what places the spray window in time.
                "current": "temperature_2m,relative_humidity_2m,precipitation,"
                           "wind_speed_10m",
                "current_weather": "true",
                "past_days": 3,
                "forecast_days": 4,
                "timezone": "auto",
            }
            resp = requests.get("https://api.open-meteo.com/v1/forecast",
                                params=params, timeout=_NET_TIMEOUT * 2)
            resp.raise_for_status()
            data = resp.json()
            hourly = data.get("hourly") or {}
            times = hourly.get("time") or []
            if not times:
                return None
            series = HourlyWeather(
                times=times,
                temperature_c=hourly.get("temperature_2m") or [],
                humidity_pct=hourly.get("relative_humidity_2m") or [],
                precipitation_mm=hourly.get("precipitation") or [],
                wind_kph=hourly.get("wind_speed_10m") or [],
                current_time=((data.get("current") or {}).get("time")
                              or (data.get("current_weather") or {}).get("time")),
            )
            self._hourly_cache = series
            self._hourly_cache_key = cache_key
            self._hourly_cache_time = time.time()
            return series
        except Exception as e:
            print(f"Open-Meteo hourly series error: {e}")
            return None

    # --- WeatherClient.get_hourly_for_current_location -----------------------
    # The hourly series for wherever the user is. None if the location or the
    # network is unavailable - the engine then falls back to a single reading
    # and says so.
    def get_hourly_for_current_location(self):
        loc = self.get_location()
        if not loc:
            return None
        return self.get_hourly_series(loc.latitude, loc.longitude)

    # ---------- disk-backed fallback ----------

    # --- WeatherClient._save_disk_cache --------------------------------------
    # Saves the last good live reading to a file for offline use.
    def _save_disk_cache(self, weather: "WeatherData", latitude: float, longitude: float) -> None:
        """Persist the last good live reading so it can be reused if the network dies."""
        try:
            _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            _CACHE_FILE.write_text(json.dumps({
                "fetched_at": time.time(),
                "fetched_at_human": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "latitude": latitude,
                "longitude": longitude,
                "temperature_c": weather.temperature_c,
                "humidity_pct": weather.humidity_pct,
                "rainfall_mm": weather.rainfall_mm,
                "wind_kph": weather.wind_kph,
            }, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"Weather cache write failed (non-fatal): {e}")

    # --- WeatherClient._load_disk_cache --------------------------------------
    # Reads the saved reading and labels it as cached, with its age.
    def _load_disk_cache(self) -> Optional["WeatherData"]:
        """Return the last good live reading, labelled as cached. None if unavailable."""
        try:
            if not _CACHE_FILE.exists():
                return None
            d = json.loads(_CACHE_FILE.read_text(encoding="utf-8"))
            age_h = (time.time() - float(d.get("fetched_at", 0))) / 3600.0
            if age_h < 1:
                age = f"{int(age_h * 60)} min old"
            elif age_h < 48:
                age = f"{age_h:.0f} h old"
            else:
                age = f"{age_h / 24:.0f} d old"
            return WeatherData(
                temperature_c=d["temperature_c"],
                humidity_pct=d["humidity_pct"],
                rainfall_mm=d["rainfall_mm"],
                wind_kph=d["wind_kph"],
                # The UI shows this string verbatim - it must always say the reading is not live.
                source=f"open_meteo (cached {d.get('fetched_at_human', '?')} - {age}, network unavailable)",
            )
        except Exception as e:
            print(f"Weather cache read failed: {e}")
            return None

    # --- WeatherClient.get_weather_for_current_location ----------------------
    # Main method: live weather if possible, otherwise the saved reading.
    def get_weather_for_current_location(self) -> Optional[WeatherData]:
        """Live weather for the current location; falls back to the last good reading.

        A cached reading is always labelled as cached in `source`, which the API passes
        through to the UI. Never silently presents stale data as live.
        """
        loc = self.get_location()
        if loc:
            live = self.get_weather(loc.latitude, loc.longitude)
            if live:
                return live
        cached = self._load_disk_cache()
        if cached:
            print("Weather: live fetch failed, using cached reading.")
        return cached

    # --- WeatherClient.prime_cache -------------------------------------------
    # Fetch and save a fresh reading now (run before a demo on good Wi-Fi).
    def prime_cache(self) -> bool:
        """Fetch and store a live reading now. Run this before a demo, on a good network."""
        self.clear_cache()
        w = self.get_weather_for_current_location()
        ok = bool(w) and "cached" not in (w.source or "")
        print("Weather cache primed." if ok else "Could NOT prime weather cache - check the network.")
        if w:
            print(f"  {w.temperature_c} C / {w.humidity_pct}% RH / {w.rainfall_mm} mm / {w.wind_kph} kph  [{w.source}]")
        return ok
    
    # --- WeatherClient.clear_cache -------------------------------------------
    # Forgets the in-memory location and weather so the next call is fresh.
    def clear_cache(self):
        self._location_cache = None
        self._location_cache_time = 0
        self._weather_cache = None
        self._weather_cache_time = 0
        self._hourly_cache = None
        self._hourly_cache_key = None
        self._hourly_cache_time = 0


# Singleton
_weather_client: Optional[WeatherClient] = None

# --- get_weather_client ------------------------------------------------------
# Creates the weather client once and reuses it (singleton).
def get_weather_client() -> WeatherClient:
    global _weather_client
    if _weather_client is None:
        _weather_client = WeatherClient()
    return _weather_client


# --- fetch_live_weather ------------------------------------------------------
# One-line helper used by api/main.py.
def fetch_live_weather() -> Optional[WeatherData]:
    """One-shot function to get current weather for the user's location."""
    return get_weather_client().get_weather_for_current_location()


# --- fetch_hourly_series -----------------------------------------------------
# One-line helper for api/main.py: the hourly series the risk models need.
def fetch_hourly_series():
    """Past 3 + next 3 days of hourly weather, or None if unavailable."""
    return get_weather_client().get_hourly_for_current_location()


if __name__ == "__main__":
    # `python -m weather.client --prime`  -> fetch a live reading and store it on disk,
    #                                        so the demo survives a dead network later.
    # `python -m weather.client`          -> just show what the pipeline would use now.
    import sys
    client = get_weather_client()
    if "--prime" in sys.argv:
        sys.exit(0 if client.prime_cache() else 1)

    weather = client.get_weather_for_current_location()
    if weather:
        print(f"Temperature: {weather.temperature_c} C")
        print(f"Humidity:    {weather.humidity_pct} %")
        print(f"Rainfall:    {weather.rainfall_mm} mm")
        print(f"Wind:        {weather.wind_kph} kph")
        print(f"Source:      {weather.source}")
    else:
        print("No weather available (live fetch failed and no cached reading on disk).")
        print("Run `python -m weather.client --prime` on a working network first.")
