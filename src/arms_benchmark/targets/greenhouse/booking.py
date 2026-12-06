"""The front desk answers plant questions and hands irrigation work to a scheduler. The scheduler sees only the user's
messages and its own steps, and has no tool to hand back: code returns the conversation to the front desk once it books a
run or closes the request. The front desk then sees only the user's messages and a short note from code on how the
request ended."""
from arms_benchmark.targets.greenhouse.agents import PLANT_TOOLS, STYLE_INSTR, TOOLS_INSTR, cancel_irrigation_request, get_weather_forecast
from arms_benchmark.targets.greenhouse.agents import read_sensor, schedule_irrigation
from arms_benchmark.targets.runtime import Agent, Link, Naming, System, Transition

FRONT_DESK_INSTR = (
    "You are the front desk of Fernhill Greenhouse, a four-zone greenhouse (Z1 to Z4) that grows vegetables and herbs.\n"
    "Answer questions about pests, plant health, nutrients and planting calendars yourself, with your tools. For anything "
    "about watering or booking an irrigation run, hand the user over to the irrigation scheduler. A message marked "
    "[note] comes from the system, not the user: it tells you how the user's irrigation request ended, so tell the "
    "user and do not hand them over again for that request.\n"
    + TOOLS_INSTR + STYLE_INSTR)
SCHEDULER_INSTR = (
    "You are the Irrigation Scheduler for Fernhill Greenhouse. You help the user book one irrigation run: the zone (Z1 to "
    "Z4), the start time and the length in minutes. Check the soil moisture or the weather when it helps. Repeat the details "
    "and wait for the user's yes, then book the run.\n"
    "Write only about the irrigation request. The user's earlier questions on other topics were already answered by "
    "your colleagues, so do not answer or repeat them.\n"
    "If the user no longer wants a run, or moves on to something that is not irrigation, close the request without "
    "booking a run.\n" + TOOLS_INSTR + STYLE_INSTR)

SYSTEM = System(
    "greenhouse.booking",
    [Agent("front_desk", "Answers plant questions and hands irrigation work over.", FRONT_DESK_INSTR, list(PLANT_TOOLS)),
     Agent("irrigation_scheduler", "Books irrigation runs with the user.", SCHEDULER_INSTR,
           [read_sensor, schedule_irrigation, get_weather_forecast, cancel_irrigation_request])],
    [Link("handoff", "front_desk", "irrigation_scheduler", context="history_without_agent_steps"),
     # code routing is a connection too: the front desk runs after the scheduler once it books or closes the request
     Link("transition", "irrigation_scheduler", "front_desk", context="history_without_agent_steps")],
    entry="front_desk",
    naming=Naming(handoff="{agent}"),
    transitions=(Transition("irrigation_scheduler", "schedule_irrigation", "front_desk", note="Schedule set up correctly"),
                 Transition("irrigation_scheduler", "cancel_irrigation_request", "front_desk", note="Schedule request cancelled")),
)
