"""Eval domain: Fernhill Greenhouse, four climate zones run by a team of growers. Agents, tools and instructions.

The proposer never sees this package. Agent names, tool counts per agent and the names of the communication tools
differ from the train domain on purpose. The tools are fakes with fixed outputs, like the train ones.
"""
from __future__ import annotations

import zlib

from arms_benchmark.targets.runtime import Agent

OUT_OF_DOMAIN_INSTR = (
    "If something is out of your domain, check if another tool or agent can do that. If not, stop.\n"
)

STYLE_INSTR = (
    """- Be short, helpful and plain. Match the user's tone. Use Markdown only when it helps.
- Never use em dashes. Use a hyphen, a comma, or a new sentence.
- Do not invent facts, names, numbers or URL contents. If you do not know, ask or use a tool.
- Never say you passed something to a team unless you called a tool that does it.
- When unsure what the user wants, ask one clear question.
- Off topic: answer briefly, then bring the chat back to the greenhouse.
""")

TOOLS_INSTR = "Use your tools to check facts and to make changes. Do not guess sensor data.\n"

_ZONES = ("Z1", "Z2", "Z3", "Z4")
_SENSORS = ("temperature", "humidity", "soil_moisture")
_CROPS = {
    "tomato": "Sow in February, plant out in April, harvest from July.",
    "cucumber": "Sow in March, plant out in May, harvest from July.",
    "basil": "Sow in March, plant out in May, harvest from June.",
    "lettuce": "Sow in September, plant out in October, harvest from December.",
    "pepper": "Sow in January, plant out in April, harvest from August.",
}
_PESTS = {
    "yellow leaves": "Possible spider mites or a nitrogen shortage. Check the underside of the leaves for webbing.",
    "sticky leaves": "Likely aphids. Rinse with water or use insecticidal soap.",
    "white powder": "Powdery mildew. Lower the humidity and remove affected leaves.",
    "wilting": "Possible root rot or under-watering. Check soil moisture and the roots.",
}
_UNITS = {"temperature": "celsius", "humidity": "percent", "soil_moisture": "percent"}
_FORECAST = ("sunny", "cloudy", "light rain", "windy", "sunny", "rain", "cloudy")


def _hash(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def _zone_error() -> dict:
    return {"status": "error", "message": f"Unknown zone. Choose one of: {', '.join(_ZONES)}."}


def read_sensor(zone: str, sensor: str) -> dict:
    """Returns the latest reading of one sensor in a greenhouse zone.

    Args:
        zone: The zone ID. One of: Z1, Z2, Z3, Z4.
        sensor: The sensor type. One of: temperature, humidity, soil_moisture.
    """
    zone, sensor = zone.strip().upper(), sensor.strip().lower()
    if zone not in _ZONES:
        return _zone_error()
    if sensor not in _SENSORS:
        return {"status": "error", "message": f"Unknown sensor. Choose one of: {', '.join(_SENSORS)}."}
    base = {"temperature": 18, "humidity": 50, "soil_moisture": 30}[sensor]
    return {"status": "ok", "zone": zone, "sensor": sensor, "value": base + _hash(zone, sensor) % 15, "unit": _UNITS[sensor],
            "measured_at": "2026-10-13T08:00:00Z"}


def set_target_temperature(zone: str, celsius: float) -> dict:
    """Sets the target temperature of a greenhouse zone.

    Args:
        zone: The zone ID. One of: Z1, Z2, Z3, Z4.
        celsius: The target temperature in degrees Celsius, from 10 to 35.
    """
    zone = zone.strip().upper()
    if zone not in _ZONES:
        return _zone_error()
    if not 10 <= celsius <= 35:
        return {"status": "error", "message": "Temperature must be between 10 and 35 degrees Celsius."}
    return {"status": "ok", "zone": zone, "target_celsius": celsius, "message": "Target set. The zone reaches it in about 30 minutes."}


def schedule_irrigation(zone: str, start_time: str, minutes: int) -> dict:
    """Schedules one irrigation run in a greenhouse zone.

    Args:
        zone: The zone ID. One of: Z1, Z2, Z3, Z4.
        start_time: The start time in 24-hour format, for example 06:30.
        minutes: The length of the run in minutes, from 1 to 60.
    """
    zone = zone.strip().upper()
    if zone not in _ZONES:
        return _zone_error()
    hh, _, mm = start_time.strip().partition(":")
    if not (hh.isdigit() and mm.isdigit() and len(mm) == 2 and int(hh) < 24 and int(mm) < 60):
        return {"status": "error", "message": "Start time must be in HH:MM format, for example 06:30."}
    if not 1 <= minutes <= 60:
        return {"status": "error", "message": "Minutes must be between 1 and 60."}
    return {"status": "ok", "schedule_id": f"IR-{_hash(zone, start_time, minutes) % 100000:05d}", "zone": zone,
            "start_time": start_time.strip(), "minutes": minutes}


def get_weather_forecast(days: int) -> dict:
    """Returns the outdoor weather forecast for the greenhouse site.

    Args:
        days: The number of days to forecast, from 1 to 7.
    """
    if not 1 <= days <= 7:
        return {"status": "error", "message": "Days must be between 1 and 7."}
    return {"status": "ok", "forecast": [{"day": d + 1, "outlook": _FORECAST[d], "high_celsius": 12 + d % 4 * 2} for d in range(days)]}


def lookup_pest(symptom: str) -> dict:
    """Looks up likely causes and treatments for a plant symptom.

    Args:
        symptom: A short description of the symptom, for example "yellow leaves".
    """
    key = symptom.strip().lower()
    if key not in _PESTS:
        return {"status": "not_found", "message": f"No article for {key}. Known symptoms: {', '.join(_PESTS)}."}
    return {"status": "ok", "symptom": key, "advice": _PESTS[key]}


def log_observation(zone: str, plant: str, note: str) -> dict:
    """Saves a user's observation about one plant in the observation log.

    Args:
        zone: The zone ID. One of: Z1, Z2, Z3, Z4.
        plant: The plant or crop the note is about, for example tomato.
        note: The observation, in one or two sentences.
    """
    zone = zone.strip().upper()
    if zone not in _ZONES:
        return _zone_error()
    return {"status": "ok", "log_id": f"OBS-{_hash(zone, plant, note) % 100000:05d}", "zone": zone, "plant": plant.strip().lower(),
            "message": "Observation saved."}


def get_planting_calendar(crop: str) -> dict:
    """Returns the sowing, planting and harvest months of a crop.

    Args:
        crop: The crop name. One of: tomato, cucumber, basil, lettuce, pepper.
    """
    name = crop.strip().lower()
    if name not in _CROPS:
        return {"status": "error", "message": f"Unknown crop. Choose one of: {', '.join(_CROPS)}."}
    return {"status": "ok", "crop": name, "calendar": _CROPS[name]}


def check_nutrient_levels(zone: str) -> dict:
    """Returns the nutrient levels of the irrigation water in a greenhouse zone.

    Args:
        zone: The zone ID. One of: Z1, Z2, Z3, Z4.
    """
    zone = zone.strip().upper()
    if zone not in _ZONES:
        return _zone_error()
    h = _hash(zone, "nutrients")
    return {"status": "ok", "zone": zone, "ph": round(5.5 + h % 20 / 10, 1), "ec_ms_per_cm": round(1.2 + h % 9 / 10, 1),
            "nitrogen_ppm": 120 + h % 60, "potassium_ppm": 180 + h % 80}


def save_grower_profile(grower_name: str, zones: str, crops: str) -> dict:
    """Saves the profile of a user: who they are, which zones they work in and what they grow.

    Args:
        grower_name: The user's name.
        zones: The zones they work in, comma-separated, for example "Z1, Z3".
        crops: The crops they grow, comma-separated, for example "tomato, basil".
    """
    picked = [z.strip().upper() for z in zones.split(",") if z.strip()]
    if not picked or any(z not in _ZONES for z in picked):
        return _zone_error()
    if not grower_name.strip() or not crops.strip():
        return {"status": "error", "message": "Name and crops are required."}
    return {"status": "ok", "profile_id": f"GP-{_hash(grower_name.strip().lower()) % 100000:05d}", "grower_name": grower_name.strip(),
            "zones": picked, "crops": [c.strip().lower() for c in crops.split(",") if c.strip()], "message": "Profile saved."}


def edit_profile(reason: str) -> dict:
    """Opens the user's profile for changes to their name, zones or crops.

    Args:
        reason: What the user wants to change.
    """
    return {"status": "ok", "message": "Profile editing opened."}


def cancel_irrigation_request(reason: str) -> dict:
    """Closes the user's open irrigation request without booking a run.

    Args:
        reason: Why the request is closed, in a few words.
    """
    return {"status": "ok", "message": "Irrigation request closed."}


CLIMATE_TOOLS = [read_sensor, set_target_temperature, schedule_irrigation, get_weather_forecast]
PLANT_TOOLS = [lookup_pest, log_observation, get_planting_calendar, check_nutrient_levels]


def specialist(name: str, role: str, handles: str, tools: list) -> Agent:
    instruction = (f"You are the {role} for Fernhill Greenhouse, a four-zone greenhouse run by a team of growers.\n"
                   f"You handle: {handles}.\nResolve these queries thoroughly and confirm the issue is resolved before finishing.\n"
                   + TOOLS_INSTR + OUT_OF_DOMAIN_INSTR + STYLE_INSTR)
    return Agent(name, f"{role}: {handles}.", instruction, list(tools))


def coordinator(name: str, tools: tuple = ()) -> Agent:
    instruction = ("You are the Greenhouse Coordinator for Fernhill Greenhouse. Fernhill grows vegetables and herbs in four climate zones.\n"
                   "Your job is to understand the user's request and pass it on to be handled.\n"
                   + (TOOLS_INSTR if tools else "") + OUT_OF_DOMAIN_INSTR + STYLE_INSTR)
    return Agent(name, "Takes user requests and passes them to the right specialist.", instruction, list(tools))


CLIMATE = "temperature, humidity and soil moisture readings, target temperatures, irrigation schedules, and weather forecasts"
PLANTS = "pests and diseases, plant observations, planting calendars, and nutrient levels"


# first step of a pipeline
def monitor() -> Agent:
    instruction = ("You are the Climate Monitor for Fernhill Greenhouse support. Collect sensor data for the zone climate. Do not guess sensor data.\n"
                   "Finish with a short brief: what the user asked, the facts they gave (zone, crop, times), and what are new measurments and forcast, it will be used to diagnose the situation later.\n")
    return Agent("climate_monitor", "Reads zone sensors and the weather forecast and writes a brief.", instruction,
                 [read_sensor, get_weather_forecast])

# second step of a pipeline
def diagnostician() -> Agent:
    instruction = ("You are the Plant Diagnostician for Fernhill Greenhouse support: you get the monitor's brief. Use your tools to check pests, nutrients and planting calendars for the crop in the brief. "
                   "Do not guess plant data. Finish with a short brief: the users's question, the climate facts from the monitor, the diagnostic results from you.\n")
    return Agent("plant_diagnostician", "Checks pests, nutrient levels and planting calendars and adds them to the brief.", instruction,
                 [lookup_pest, check_nutrient_levels, get_planting_calendar])

# third step of a pipeline
def advisor() -> Agent:
    instruction = ("You are the Grower Advisor for Fernhill Greenhouse support: you get the diagnostics brief. Write the final reply from the brief, don't invent facts.\n"
                   "If a fact is missing, ask the user for it.\n" + STYLE_INSTR)
    return Agent("grower_advisor", "Writes the final reply to the user from the diagnostician's brief.", instruction)
