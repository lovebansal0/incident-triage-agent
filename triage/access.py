"""Role-based access control: who may call which tool, and who may see which incident.

WHY AN AI SYSTEM NEEDS THIS MORE THAN MOST
    A search box returns documents, and a person who should not see one can be denied it.
    A language model reads documents and then writes. If it has read something the user
    may not see, that content can come out in its answer in its own words, where no filter
    will recognise it. So the question "may this user see this document?" has to be
    answered before the model reads anything.

TWO SEPARATE QUESTIONS, ENFORCED IN TWO SEPARATE PLACES
    1. Tool permissions (by role)   Checked by a Semantic Kernel filter before any tool
                                    runs (filters.py). A viewer can search; a responder
                                    can also read live logs; only an approver can accept
                                    a fix.
    2. Data visibility (by team)    Enforced by building the search indexes from only the
                                    documents the user may see (store.py). Restricted
                                    incidents are never ranked, so they cannot leak through
                                    a result, a score or a vote. Filtering after ranking is
                                    the common shortcut; experiment 9 measures what it costs.

    Roles answer "what may you do", teams answer "what may you know". Keeping them apart
    means an approver from another team still cannot see identity incidents.

Security-sensitive incidents (authentication and certificate failures) are restricted to
the identity team in this demo.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Role(str, Enum):
    VIEWER = "viewer"          # may search past incidents and guides
    RESPONDER = "responder"    # may also read live logs and ask for routing
    APPROVER = "approver"      # may also approve a proposed fix


# Tool names as the model sees them: "<plugin>-<function>". Permissions are an allow-list:
# a tool that is not named here cannot be called by anyone, including one added later by mistake.
_SEARCH = frozenset({"history-search_similar_incidents", "guides-search_guides"})
_RESPOND = _SEARCH | {"history-find_recurrence", "telemetry-get_recent_logs", "routing-suggest_owner"}
TOOL_PERMISSIONS: dict[Role, frozenset[str]] = {Role.VIEWER: _SEARCH, Role.RESPONDER: _RESPOND,
                                                Role.APPROVER: _RESPOND}

RESTRICTED_CAUSES = frozenset({"auth_token_failure", "cert_expiry"})
RESTRICTED_TO_TEAM = "platform-identity"


@dataclass(frozen=True)
class User:
    name: str
    role: Role
    team: str


# Default identity for the command line: an identity-team approver, who may see everything.
ADMIN = User("local-admin", Role.APPROVER, RESTRICTED_TO_TEAM)


def can_call(user: User, tool: str) -> bool:
    return tool in TOOL_PERMISSIONS[user.role]


def can_approve(user: User) -> bool:
    """Approval is not a tool the model can call. It is a decision only a person with this role can record."""
    return user.role is Role.APPROVER


def can_see(user: User, document: dict) -> bool:
    """Past incidents and guides about restricted causes are visible to the identity team only."""
    return document.get("root_cause") not in RESTRICTED_CAUSES or user.team == RESTRICTED_TO_TEAM
