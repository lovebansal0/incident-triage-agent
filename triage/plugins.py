"""Semantic Kernel plugins: the tools the agent is allowed to call.

WHAT TOOL CALLING IS
    A language model can only produce text. "Calling a tool" means: the program tells the
    model which functions exist (name, description, parameters); the model answers with the
    name of a function and arguments as JSON; the program runs the function and sends the
    result back as another message. The model never executes anything itself.

WHAT THE MODEL SEES OF A TOOL
    Only the name, the description and the parameter descriptions written below. They are
    part of the prompt in every request, so they are written like instructions: what the
    tool is for, what to pass, what comes back. A vague description is the most common
    reason a model calls the wrong tool or passes the wrong thing.

HOW A PLUGIN IS DEFINED IN SEMANTIC KERNEL
    A plugin is a class; each method marked with @kernel_function becomes one tool.
    `Annotated[str, "..."]` attaches the description the model reads to a parameter or to
    the return value. Semantic Kernel turns all of this into the JSON schema the model
    API expects.

DESIGN RULES FOLLOWED HERE
    * Every tool is read-only. Nothing the model calls can change the world.
    * Every tool returns compact JSON, because it is cheap in tokens and easy to check.
    * Arguments are clamped (top_k between 1 and 10): the model's arguments are input from
      an untrusted source, like a web form.
    * A wrong argument (an unknown incident id, an unknown service) gets an answer that
      says what is wrong, so the model can correct itself, instead of an exception.
    * The tools wrap the same retrieval and routing code as the deterministic pipeline, so
      anything the agent claims can be checked against that code.
"""
from __future__ import annotations

import json
from typing import Annotated

from semantic_kernel.functions import kernel_function

from .data_gen import SERVICES
from .routing import find_recurrence, predict_owner_structured, predict_root_cause
from .store import KnowledgeBase


def _json(value) -> str:
    """Compact JSON: no spaces after separators, because every character is paid for in tokens."""
    return json.dumps(value, separators=(",", ":"))


def _unknown_incident(incident_id) -> str:
    """The answer when the model passes an id that is not an incident under triage.

    Models do this: they ask for the logs of a past incident they just found, or mistype
    the id. Past incidents are read through search_similar_incidents, not through here.
    """
    return _json({"error": f"unknown incident id {incident_id!r}",
                  "hint": "pass the id of the incident being triaged, exactly as given in the request"})


class IncidentHistoryPlugin:
    """Retrieval over past incidents (the RAG source for "what happened before")."""

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb          # already trimmed to what this user may see (store.KnowledgeBase.for_user)

    @kernel_function(name="search_similar_incidents",
                     description="Find past incidents similar to a description of symptoms, errors and service. "
                                 "Returns id, title, root cause, owner team and resolution for each.")
    def search_similar_incidents(
        self,
        description: Annotated[str, "Symptoms, error messages and the affected service"],
        top_k: Annotated[int, "How many past incidents to return (1-10)"] = 5,
    ) -> Annotated[str, "JSON list of past incidents, best match first"]:
        hits = self.kb.incidents.search(description, max(1, min(int(top_k), 10)))
        return _json([{"id": h.doc["id"], "title": h.doc["title"], "root_cause": h.doc["root_cause"],
                       "owner_team": h.doc["owner_team"], "resolution": h.doc["resolution"]} for h in hits])

    @kernel_function(name="find_recurrence",
                     description="Check whether the incident being triaged repeats a past incident: the same "
                                 "artifact (certificate, build, interface, key id) failing again on the same service.")
    def find_recurrence(
        self, incident_id: Annotated[str, "Id of the incident being triaged, e.g. INC-T-0007"],
    ) -> Annotated[str, "JSON object with the matching past incident, or null"]:
        try:
            incident = self.kb.test_incident(incident_id)
        except KeyError:
            return _unknown_incident(incident_id)
        past = find_recurrence(incident, self.kb.history, self.kb.lexical)
        return _json(None if past is None else {"id": past["id"], "title": past["title"],
                                                "root_cause": past["root_cause"], "resolution": past["resolution"]})


class TroubleshootingGuidePlugin:
    """Retrieval over troubleshooting guides (the RAG source for "what to do")."""

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    @kernel_function(name="search_guides",
                     description="Find troubleshooting guides that match a description of symptoms and log lines.")
    def search_guides(
        self,
        description: Annotated[str, "Symptoms and log lines"],
        top_k: Annotated[int, "How many guides to return (1-3)"] = 2,
    ) -> Annotated[str, "JSON list of guides with mitigation steps and questions to ask"]:
        hits = self.kb.guides.search(description, max(1, min(int(top_k), 3)))
        return _json([{"id": h.doc["id"], "title": h.doc["title"], "owner_team": h.doc["owner_team"],
                       "mitigation": h.doc["mitigation"], "questions": h.doc["questions"]} for h in hits])


class TelemetryPlugin:
    """Live signals for the incident. In this demo the log lines are stored with the incident."""

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    @kernel_function(name="get_recent_logs",
                     description="Fetch the most recent log lines of the service affected by an incident.")
    def get_recent_logs(
        self, incident_id: Annotated[str, "Id of the incident being triaged, e.g. INC-T-0007"],
    ) -> Annotated[str, "JSON list of log lines"]:
        # Log lines are the least trusted text in the system: anyone who can make a service
        # log something can write here. The tool filter screens this output before the model reads it.
        try:
            return _json(self.kb.test_incident(incident_id)["logs"])
        except KeyError:
            return _unknown_incident(incident_id)


class RoutingPlugin:
    """Owner routing: predict the cause from similar incidents, then apply the routing rule."""

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    @kernel_function(name="suggest_owner",
                     description="Suggest the team that should own an incident, with the predicted root cause.")
    def suggest_owner(
        self,
        description: Annotated[str, "Symptoms, error messages and log lines"],
        affected_service: Annotated[str, "Name of the affected service, e.g. edge-gateway"],
    ) -> Annotated[str, "JSON object with owner_team and probable_cause"]:
        # The parameter is not called `service`: Semantic Kernel reserves that name for the AI service.
        if affected_service not in SERVICES:
            # A wrong argument gets an answer the model can act on (the valid values), not an exception.
            return _json({"error": f"unknown service {affected_service!r}", "known_services": sorted(SERVICES)})
        hits = self.kb.incidents.search(description, 5)
        return _json({"owner_team": predict_owner_structured(hits, affected_service, 5),
                      "probable_cause": predict_root_cause(hits, 5)})


def build_plugins(kb: KnowledgeBase) -> dict[str, object]:
    """Plugin name -> instance, in the form ChatCompletionAgent and Kernel.add_plugin accept.

    The names matter: the model sees tools as "<plugin name>-<function name>", and the
    permission table in access.py is written in exactly those names.
    """
    return {"history": IncidentHistoryPlugin(kb), "guides": TroubleshootingGuidePlugin(kb),
            "telemetry": TelemetryPlugin(kb), "routing": RoutingPlugin(kb)}
