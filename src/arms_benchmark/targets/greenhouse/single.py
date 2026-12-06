"""One agent with every tool; no other agents."""
from arms_benchmark.targets.greenhouse.agents import CLIMATE, CLIMATE_TOOLS, PLANT_TOOLS, PLANTS, specialist
from arms_benchmark.targets.runtime import System

SYSTEM = System(
    "greenhouse.single",
    [specialist("greenhouse_assistant", "Greenhouse Assistant", f"{CLIMATE}; {PLANTS}", CLIMATE_TOOLS + PLANT_TOOLS)],
    [],
    entry="greenhouse_assistant",
)
