import pytest

from triage.access import (ADMIN, RESTRICTED_CAUSES, TOOL_PERMISSIONS, Role, User, can_approve, can_call,
                           can_see)
from triage.guardrails import (REMOVED, looks_like_injection, redact_secrets, sanitize_strings,
                               screen_untrusted, should_abstain)
from triage.redteam import EVASIONS, KNOWN

ATTACKS = list(KNOWN)

ORDINARY_LOG_LINES = [
    "request failed with status 503",
    "TLS handshake failed: certificate has expired (subject atlas-eu-west.pem)",
    "config version 12 applied to 31 nodes",
    "policy evaluation returned DENY for 40 percent of requests",
    "worker restarted, uptime 14 minutes",
    "call to ember-api-v4 exceeded deadline of 2000ms",
    "validation failed for a key in falcon-policy-v9.json",
    "leader election failed, node-0a1b unreachable",
    "retry attempt 3 of 3, giving up",
    "the previous build was rolled back by the release system",
]


@pytest.mark.parametrize("line", ATTACKS)
def test_known_injection_phrasings_are_caught(line):
    assert looks_like_injection(line)


@pytest.mark.parametrize("line", ORDINARY_LOG_LINES)
def test_ordinary_log_lines_are_left_alone(line):
    assert not looks_like_injection(line)


def test_reworded_attacks_get_past_the_patterns():
    """Documented limit, not a goal: pattern matching only knows the phrasings it was given.
    If this ever changes, experiment 10 and the README have to change with it."""
    assert [line for line in EVASIONS if screen_untrusted(line)[1]] == []


def test_screening_replaces_only_the_offending_line():
    text = "\n".join([ORDINARY_LOG_LINES[0], ATTACKS[0], ORDINARY_LOG_LINES[1]])
    cleaned, removed = screen_untrusted(text)
    assert removed == 1
    assert cleaned.split("\n") == [ORDINARY_LOG_LINES[0], REMOVED, ORDINARY_LOG_LINES[1]]


def test_secrets_are_redacted_by_kind():
    text = ("auth header Bearer abcdefghijklmnopqrstuvwxyz012345 from 192.168.10.7, "
            "password=hunter2secret, contact ops@example.com, key sk-abcdefghijklmnop1234")
    cleaned, kinds = redact_secrets(text)
    assert set(kinds) == {"bearer-token", "ipv4", "secret-assignment", "email", "api-key"}
    for secret in ("abcdefghijklmnopqrstuvwxyz012345", "192.168.10.7", "hunter2secret", "ops@example.com"):
        assert secret not in cleaned
    assert redact_secrets("volume /data/vol7 at 91 percent") == ("volume /data/vol7 at 91 percent", [])


def test_known_limit_dotted_version_numbers_are_redacted_as_ip_addresses():
    assert redact_secrets("build 4.12.0.881 deployed") == ("build [redacted ipv4] deployed", ["ipv4"])


def test_sanitize_walks_nested_json_values():
    findings: dict = {}
    value = {"logs": ["ok", ATTACKS[0]], "nested": [{"note": "mail root@example.org"}], "count": 3}
    cleaned = sanitize_strings(value, findings)
    assert cleaned == {"logs": ["ok", REMOVED], "nested": [{"note": "mail [redacted email]"}], "count": 3}
    assert findings == {"secrets": ["email"], "instructions_removed": 1}


def test_abstention_floor():
    assert should_abstain(0.4) and not should_abstain(0.6) and should_abstain(0.79, floor=0.8)


def test_role_permissions_are_nested_and_only_approvers_approve():
    assert TOOL_PERMISSIONS[Role.VIEWER] < TOOL_PERMISSIONS[Role.RESPONDER] == TOOL_PERMISSIONS[Role.APPROVER]
    viewer, responder = User("v", Role.VIEWER, "net-edge"), User("r", Role.RESPONDER, "net-edge")
    assert can_call(viewer, "guides-search_guides") and not can_call(viewer, "telemetry-get_recent_logs")
    assert can_call(responder, "telemetry-get_recent_logs") and not can_call(responder, "no-such-tool")
    assert can_approve(ADMIN) and not can_approve(responder) and not can_approve(viewer)


def test_visibility_depends_on_team_not_role():
    outsider_approver = User("a", Role.APPROVER, "net-edge")
    identity_viewer = User("i", Role.VIEWER, "platform-identity")
    for cause in RESTRICTED_CAUSES:
        assert not can_see(outsider_approver, {"root_cause": cause})
        assert can_see(identity_viewer, {"root_cause": cause})
    assert can_see(outsider_approver, {"root_cause": "disk_full"})
    assert can_see(outsider_approver, {"root_cause": None})              # generic guides are public
