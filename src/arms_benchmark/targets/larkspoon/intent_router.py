"""An intent classifier routes each new request to billing or tech. The specialist then talks with the customer until a
new topic comes up; it passes that message back with `new_topic`, and the classifier routes again. The specialists share
nothing but the routed message, and each keeps its own thread for the next time it is picked."""
from arms_benchmark.targets.larkspoon.agents import billing, classifier, tech
from arms_benchmark.targets.runtime import Link, Naming, System

SPECIALIST_NOTE = (
    "\n\nYou talk with the customer directly. Stay with them until their issue is solved. If the customer brings up a "
    "new topic outside your area, pass their message back word for word and finish.")

SYSTEM = System(
    "larkspoon.intent_router",
    [classifier(), billing(), tech()],
    [Link("task", "intent_classifier", "billing_agent", memory=True),
     Link("task", "intent_classifier", "tech_agent", memory=True)],
    entry="intent_classifier",
    naming=Naming(delegate="route", delegate_param="message", finish="new_topic", finish_param="message",
                  finish_note=SPECIALIST_NOTE, finish_doc="Call when the customer brings up a new topic outside your area.",
                  finish_param_doc="The customer's message about the new topic, word for word."),
)
