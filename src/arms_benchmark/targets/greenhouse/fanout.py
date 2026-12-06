"""Every user message runs a fixed graph: intake writes a brief, a climate analyst and a plant analyst work on it at the
same time, and an advisor joins both analyses into the reply."""
from arms_benchmark.targets.greenhouse.agents import STYLE_INSTR, check_nutrient_levels, get_planting_calendar, get_weather_forecast
from arms_benchmark.targets.greenhouse.agents import lookup_pest, read_sensor
from arms_benchmark.targets.runtime import Agent, Link, System

INTAKE_INSTR = (
    "You are the intake step of Fernhill Greenhouse support. Fernhill has four zones, Z1 to Z4. Two analysts, one for the "
    "climate and one for the plants, work from your brief, and they see only your last message.\n"
    "Read the conversation and write a short brief: what the user asks now, and every fact they gave (zones, crops, "
    "symptoms, times). Do not answer the user.\n")
ANALYST_INSTR = (
    "You are the {area} analyst of Fernhill Greenhouse support. You get a brief about a user's question. Use your tools "
    "to check the {area} side of it. Do not guess data and do not answer the user. Finish with short findings: what you "
    "checked and what the tools returned. If the brief has nothing for your area, say so in one line.\n")
ADVISOR_INSTR = (
    "You are the advisor of Fernhill Greenhouse support. You get the findings of the climate analyst and the plant analyst, "
    "and your message goes to the user as it is. Write the reply from those findings only. If a fact the user must give "
    "is missing, ask for it. Do not write about the findings or the analysts.\n" + STYLE_INSTR)


SYSTEM = System(
    "greenhouse.fanout",
    [Agent("intake", "Turns the user's message into a brief for the analysts.", INTAKE_INSTR),
     Agent("climate_analyst", "Checks zone readings and the weather for a brief.", ANALYST_INSTR.format(area="climate"),
           [read_sensor, get_weather_forecast]),
     Agent("plant_analyst", "Checks pests, nutrients and planting calendars for a brief.", ANALYST_INSTR.format(area="plant"),
           [lookup_pest, check_nutrient_levels, get_planting_calendar]),
     Agent("advisor", "Writes the reply to the user from both analyses.", ADVISOR_INSTR)],
    [Link("workflow", "intake", "climate_analyst"),
     Link("workflow", "intake", "plant_analyst"),
     Link("workflow", "climate_analyst", "advisor"),
     Link("workflow", "plant_analyst", "advisor")],
    entry="intake",
)
