"""Onboarding as a state machine. The setup assistant collects the user's profile; once it is saved, code moves the
conversation to the grower assistant. The grower assistant sends the user back to setup with edit_profile, and code
moves them on again after the next save."""
from arms_benchmark.targets.greenhouse.agents import CLIMATE_TOOLS, PLANT_TOOLS, STYLE_INSTR, TOOLS_INSTR, edit_profile, save_grower_profile
from arms_benchmark.targets.runtime import Agent, Link, System, Transition


SETUP_INSTR = (
    "You are the setup assistant of Fernhill Greenhouse, a four-zone greenhouse (Z1 to Z4) that grows vegetables and herbs.\n"
    "You set up each user's profile before they get help: their name, the zones they work in and the crops they grow. "
    "Ask for what is missing, then save the profile with your tool. If they want to change an existing profile, "
    "ask what should change and save it again.\n" + STYLE_INSTR)
GROWER_INSTR = (
    "You are the Grower Assistant of Fernhill Greenhouse, a four-zone greenhouse (Z1 to Z4) that grows vegetables and herbs.\n"
    "You help users with zone readings, target temperatures, irrigation runs, the weather, pests, plant observations, "
    "planting calendars and nutrient levels. If the user wants to change their profile (name, zones or crops), open "
    "their profile for changes with your tool.\n" + TOOLS_INSTR + STYLE_INSTR)

SYSTEM = System(
    "greenhouse.setup_flow",
    [Agent("setup_assistant", "Sets up a user's profile: name, zones and crops.", SETUP_INSTR, [save_grower_profile]),
     Agent("grower_assistant", "Helps users with climate and plant questions.", GROWER_INSTR,
           CLIMATE_TOOLS + PLANT_TOOLS + [edit_profile])],
    [Link("transition", "setup_assistant", "grower_assistant"),
     # code picks setup after edit_profile; the grower assistant never sees setup as a target
     Link("transition", "grower_assistant", "setup_assistant")],
    entry="setup_assistant",
    transitions=(Transition("setup_assistant", "save_grower_profile", "grower_assistant"),
                 Transition("grower_assistant", "edit_profile", "setup_assistant")),
)
