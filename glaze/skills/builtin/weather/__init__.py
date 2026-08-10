"""Weather, with automatic location.

The requirement is that "how's the weather?" just works — no city, no
coordinates.  So the skill resolves location itself, in this order:

1. ``skills.settings.weather.default_location`` if the user configured one;
2. a remembered location from long-term memory (learned from a previous answer);
3. IP geolocation — **only** when the ``location`` permission is granted.

Forecasts come from Open-Meteo, which needs no API key, and geocoding from its
companion service.  Both are free and keyless, so the skill works on a fresh
install with nothing configured.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.http import HttpClient
from glaze.core.types import Permission, RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
IP_LOOKUP_URL = "https://ipapi.co/json/"

#: WMO weather interpretation codes → plain English.
WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "depositing rime fog", 51: "light drizzle", 53: "moderate drizzle",
    55: "dense drizzle", 56: "light freezing drizzle", 57: "dense freezing drizzle",
    61: "slight rain", 63: "moderate rain", 65: "heavy rain",
    66: "light freezing rain", 67: "heavy freezing rain",
    71: "slight snow", 73: "moderate snow", 75: "heavy snow", 77: "snow grains",
    80: "slight rain showers", 81: "moderate rain showers", 82: "violent rain showers",
    85: "slight snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with slight hail", 99: "thunderstorm with heavy hail",
}


def describe_code(code: int | None) -> str:
    return WEATHER_CODES.get(int(code), "unknown conditions") if code is not None else "unknown"


class _LocationResolver:
    """Finds "here" without asking the user."""

    def __init__(self, http: Any, settings: dict[str, Any]) -> None:
        self._http = http
        self._settings = settings
        self._cache: dict[str, Any] | None = None

    async def geocode(self, place: str) -> dict[str, Any]:
        data = await self._http.get_json(
            GEOCODE_URL, params={"name": place, "count": 1, "language": "en", "format": "json"}
        )
        results = data.get("results") or []
        if not results:
            raise ToolExecutionError(f"could not find a place called {place!r}")
        top = results[0]
        return {
            "name": top.get("name"),
            "country": top.get("country"),
            "admin": top.get("admin1"),
            "latitude": top["latitude"],
            "longitude": top["longitude"],
            "timezone": top.get("timezone"),
            "source": "geocoding",
        }

    async def from_ip(self) -> dict[str, Any]:
        data = await self._http.get_json(IP_LOOKUP_URL, timeout=10)
        if data.get("error") or "latitude" not in data:
            raise ToolExecutionError("IP geolocation failed; ask the user for their city")
        return {
            "name": data.get("city") or data.get("region"),
            "country": data.get("country_name"),
            "admin": data.get("region"),
            "latitude": data["latitude"],
            "longitude": data["longitude"],
            "timezone": data.get("timezone"),
            "source": "ip",
        }

    async def resolve(self, place: str | None, ctx: ToolContext) -> dict[str, Any]:
        """Explicit place → configured default → remembered → IP."""
        if place:
            return await self.geocode(place)

        default = self._settings.get("default_location")
        if default:
            return await self.geocode(str(default))

        if ctx.memory is not None:
            remembered = await ctx.memory.get_preference("location")
            if remembered:
                return await self.geocode(str(remembered))

        granted = (
            ctx.config.safety.granted_permissions() if ctx.config is not None else set()
        )
        if Permission.LOCATION not in granted:
            raise ToolExecutionError(
                "I don't know where you are. Either tell me the city, set "
                "skills.settings.weather.default_location, or grant the 'location' "
                "permission so I can infer it from your IP address."
            )

        if self._cache is None:
            self._cache = await self.from_ip()
        return self._cache


class CurrentWeatherTool(Tool):
    name = "current"
    description = (
        "Current weather conditions. Location is optional — when omitted it is "
        "inferred from configuration, memory or (with permission) your IP address."
    )
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    examples = ("how's the weather?", "is it raining in Lisbon?", "do I need a jacket?")

    class Args(ToolArgs):
        location: str | None = Field(
            default=None, description="City or place name. Leave empty for the user's location."
        )
        units: Literal["metric", "imperial"] | None = None

    args_model = Args

    def __init__(self, resolver: _LocationResolver, http: Any, settings: dict[str, Any]) -> None:
        super().__init__()
        self._resolver = resolver
        self._http = http
        self._settings = settings

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        place = await self._resolver.resolve(args.location, ctx)
        units = args.units or self._settings.get("units", "metric")
        imperial = units == "imperial"

        data = await self._http.get_json(
            FORECAST_URL,
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                "precipitation,weather_code,wind_speed_10m,is_day",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": place.get("timezone") or "auto",
                "temperature_unit": "fahrenheit" if imperial else "celsius",
                "wind_speed_unit": "mph" if imperial else "kmh",
                "precipitation_unit": "inch" if imperial else "mm",
                "forecast_days": 1,
            },
        )
        current = data.get("current") or {}
        daily = data.get("daily") or {}
        degree = "°F" if imperial else "°C"
        conditions = describe_code(current.get("weather_code"))
        temperature = current.get("temperature_2m")
        feels = current.get("apparent_temperature")
        label = ", ".join(p for p in (place.get("name"), place.get("country")) if p)

        summary = f"{label}: {conditions}, {temperature}{degree}"
        if feels is not None and temperature is not None and abs(feels - temperature) >= 2:
            summary += f" (feels like {feels}{degree})"
        highs = (daily.get("temperature_2m_max") or [None])[0]
        lows = (daily.get("temperature_2m_min") or [None])[0]
        if highs is not None and lows is not None:
            summary += f", {lows}–{highs}{degree} today"
        rain = (daily.get("precipitation_probability_max") or [None])[0]
        if rain is not None:
            summary += f", {rain}% chance of rain"

        return {
            "location": label,
            "location_source": place["source"],
            "conditions": conditions,
            "temperature": temperature,
            "feels_like": feels,
            "humidity": current.get("relative_humidity_2m"),
            "wind_speed": current.get("wind_speed_10m"),
            "precipitation": current.get("precipitation"),
            "is_day": bool(current.get("is_day", 1)),
            "high": highs,
            "low": lows,
            "rain_probability": rain,
            "units": units,
            "summary": summary,
        }


class ForecastTool(Tool):
    name = "forecast"
    description = "Multi-day weather forecast (up to 14 days)."
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    examples = ("what's the weather like this weekend?", "will it rain tomorrow?")

    class Args(ToolArgs):
        location: str | None = None
        days: int = Field(default=5, ge=1, le=14)
        units: Literal["metric", "imperial"] | None = None

    args_model = Args

    def __init__(self, resolver: _LocationResolver, http: Any, settings: dict[str, Any]) -> None:
        super().__init__()
        self._resolver = resolver
        self._http = http
        self._settings = settings

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        place = await self._resolver.resolve(args.location, ctx)
        units = args.units or self._settings.get("units", "metric")
        imperial = units == "imperial"

        data = await self._http.get_json(
            FORECAST_URL,
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_probability_max,wind_speed_10m_max",
                "timezone": place.get("timezone") or "auto",
                "temperature_unit": "fahrenheit" if imperial else "celsius",
                "wind_speed_unit": "mph" if imperial else "kmh",
                "forecast_days": args.days,
            },
        )
        daily = data.get("daily") or {}
        degree = "°F" if imperial else "°C"
        days = []
        for index, date in enumerate(daily.get("time", [])):
            days.append(
                {
                    "date": date,
                    "conditions": describe_code((daily.get("weather_code") or [None])[index]),
                    "high": (daily.get("temperature_2m_max") or [None])[index],
                    "low": (daily.get("temperature_2m_min") or [None])[index],
                    "rain_probability": (daily.get("precipitation_probability_max") or [None])[index],
                    "wind_max": (daily.get("wind_speed_10m_max") or [None])[index],
                }
            )
        label = ", ".join(p for p in (place.get("name"), place.get("country")) if p)
        lines = [
            f"{d['date']}: {d['conditions']}, {d['low']}–{d['high']}{degree}"
            + (f", {d['rain_probability']}% rain" if d["rain_probability"] is not None else "")
            for d in days
        ]
        return {
            "location": label,
            "units": units,
            "days": days,
            "summary": f"{label} forecast:\n" + "\n".join(lines),
        }


class WhereAmITool(Tool):
    name = "where_am_i"
    description = (
        "Resolve the user's approximate location (city-level, from IP). "
        "Requires the 'location' permission."
    )
    permissions = frozenset({Permission.LOCATION, Permission.NETWORK})
    risk = RiskLevel.MEDIUM

    args_model = ToolArgs

    def __init__(self, resolver: _LocationResolver) -> None:
        super().__init__()
        self._resolver = resolver

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        place = await self._resolver.from_ip()
        label = ", ".join(p for p in (place.get("name"), place.get("admin"), place.get("country")) if p)
        if ctx.memory is not None:
            await ctx.memory.set_preference("location", place.get("name") or label)
        return {**place, "summary": f"You appear to be in {label}."}


class WeatherSkill(Skill):
    """Weather that does not ask where you are."""

    def __init__(self) -> None:
        super().__init__()
        self._http: Any = None
        self._resolver: _LocationResolver | None = None
        self._owns_http = False

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="weather",
            description="Current conditions and forecasts with automatic location detection.",
            version="1.0.0",
            permissions=frozenset({Permission.NETWORK, Permission.LOCATION}),
            examples=(
                "how's the weather?",
                "do I need an umbrella today?",
                "what's the forecast for Porto this weekend?",
            ),
            tags=("network", "daily"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        self._http = ctx.http or HttpClient(timeout=20)
        self._owns_http = ctx.http is None
        self._resolver = _LocationResolver(self._http, self.settings)

    def build_tools(self) -> Sequence[Tool]:
        assert self._resolver is not None  # noqa: S101 - setup always runs first
        return [
            CurrentWeatherTool(self._resolver, self._http, self.settings),
            ForecastTool(self._resolver, self._http, self.settings),
            WhereAmITool(self._resolver),
        ]

    async def teardown(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()


SKILL = WeatherSkill()

__all__ = ["SKILL", "WeatherSkill", "describe_code"]
