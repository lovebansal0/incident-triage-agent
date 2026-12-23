"""Synthetic incident data generator (seeded and deterministic).

Everything produced here is invented for this demo. No incident, service name,
log line or configuration from any real company is used.

The generator is built so that retrieval is not trivial:

* Paraphrase gap. Every symptom has four phrasings. Past incidents favour the
  first two, new incidents favour the last two, so exact keyword overlap is low.
* Thin reports. Many titles are just the alert name, the suspected cause is stated
  only half the time, and only half of the log lines are specific to the fault.
* Shared vocabulary. Generic sentences ("error rate crossed the threshold")
  appear in every category.
* Wrong hypotheses. Some incidents mention a symptom of another category that
  was suspected and not confirmed.
* Recurrences. About 30% of new incidents repeat a past incident and reuse its
  specific artifact (a certificate name, a build id, an interface). Some recur in
  another region, and some reports do not name the artifact at all.

These knobs were adjusted after a first version proved too easy (every method scored
above 95%). The absolute numbers are therefore a design choice and say nothing about
real incidents; only comparisons between methods on the same data are informative.

WHY SYNTHETIC DATA AT ALL
    Real incident reports are confidential, and an evaluation needs labels (the true root
    cause, the true owner, which incident repeats which). A generator gives both: text that
    can be published and labels that are known because the generator chose them.

HOW TO READ THIS FILE
    The settings come first, then the 12 root-cause categories (what each looks like in
    words and in logs, and how it is fixed), then three functions: `_incident_text` writes
    one report, `generate` builds the whole dataset, `write` saves it.

THE ONE RULE THAT KEEPS THE EVALUATION HONEST
    A past incident carries its root cause and owner at the top level, because a resolved
    incident is known. A new (test) incident carries them only under "labels", and nothing
    that builds a query or a prompt ever reads that key.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

# One seed drives every random choice below, so the same code always writes the same files.
SEED = 20261220
N_HISTORY_PER_CATEGORY = 40
N_TEST_PER_CATEGORY = 30
RECURRENCE_RATE = 0.30          # share of new incidents that repeat a past one
RECURRENCE_OTHER_REGION = 0.20  # share of recurrences that happen in a different region
RECURRENCE_NAMES_ARTIFACT = 0.90  # share of recurrences whose report names the artifact
CONFUSER_RATE = 0.30            # share of incidents that mention a wrong hypothesis
GENERIC_TITLE_RATE = 0.40       # share of titles that are only an alert name
CAUSE_STATED_RATE = 0.50        # share of reports that state the suspected cause
SPECIFIC_LOG_RATE = 0.50        # chance that a sampled log line is specific to the fault
ARTIFACT_NAMED_RATE = 0.85      # share of ordinary reports that name the artifact
HISTORY_FORM_WEIGHTS = (0.45, 0.45, 0.05, 0.05)   # past incidents favour phrasings 1-2
TEST_FORM_WEIGHTS = (0.05, 0.05, 0.45, 0.45)      # new incidents favour phrasings 3-4

SERVICE_TEAM = "<service-team>"   # owner is the team that owns the affected service

SERVICES = {
    "edge-gateway": "net-edge",
    "route-controller": "net-routing",
    "dns-resolver": "net-dns",
    "vpn-concentrator": "net-vpn",
    "load-balancer": "net-edge",
    "telemetry-ingest": "platform-data",
    "config-service": "platform-config",
    "auth-proxy": "platform-identity",
}
REGIONS = ("us-east", "us-west", "eu-west", "eu-north", "ap-south", "ap-east")
WORDS = ("atlas", "borealis", "cobalt", "delta", "ember", "falcon", "garnet", "harbor", "indigo",
         "juniper", "kestrel", "lumen", "meridian", "nimbus", "onyx", "pioneer", "quartz", "raven",
         "sierra", "tundra")


@dataclass(frozen=True)
class Category:
    """One root cause: how it is described, what it logs, who owns it and how it is fixed."""
    key: str
    title: str
    owner: str                               # a fixed team, or SERVICE_TEAM
    concepts: tuple[tuple[str, ...], ...]    # 3 symptom groups x 4 phrasings
    logs: tuple[str, ...]
    mitigation: tuple[str, ...]
    questions: tuple[str, ...]
    trigger: str                             # template of the specific artifact involved


CATEGORIES: tuple[Category, ...] = (
    Category(
        "config_rollout", "Bad configuration rollout", "platform-config",
        (("a configuration push", "the config rollout", "a settings change", "an updated policy file"),
         ("requests being rejected", "a spike in denied calls", "valid traffic getting refused",
          "clients receiving policy errors"),
         ("right after the change window", "minutes after the rollout began", "following the latest update",
          "once the new version was applied")),
        ("config version {n} applied to {m} nodes", "validation failed for a key in {trigger}",
         "policy evaluation returned DENY for {n} percent of requests"),
        ("Roll back to the last known good configuration version.",
         "Freeze the configuration pipeline until the faulty change is identified.",
         "Validate the change against the schema in a canary ring before re-applying."),
        ("Which configuration change went out in the last two hours?",
         "Was the change validated in a canary ring first?"),
        "{word}-policy-v{n}.json"),
    Category(
        "cert_expiry", "Certificate expiry", "platform-identity",
        (("an expired certificate", "a TLS cert past its validity date", "a lapsed server certificate",
          "certificate validity ending"),
         ("handshake failures", "TLS negotiation errors", "secure connections being dropped",
          "clients unable to establish encrypted sessions"),
         ("at the top of the hour", "all at once across nodes", "simultaneously in every zone",
          "at a precise cut-off time")),
        ("TLS handshake failed: certificate has expired (subject {trigger})",
         "x509: certificate not valid after the listed date", "{n} handshake errors in the last minute"),
        ("Rotate the expired certificate and reload the listeners.",
         "Confirm the new certificate chain is served on every node.",
         "Add the certificate to expiry monitoring with a 30-day alert."),
        ("When does the current certificate expire and who owns rotation?",
         "Are all nodes serving the same certificate chain?"),
        "{word}-{region}.pem"),
    Category(
        "route_flap", "Route flapping", "net-routing",
        (("routes flapping", "prefixes being withdrawn and re-announced", "unstable route advertisements",
          "routing sessions resetting"),
         ("intermittent reachability", "destinations going unreachable in bursts", "traffic blackholing on and off",
          "periodic loss of connectivity"),
         ("every few minutes", "in a repeating cycle", "on a regular interval", "with a steady rhythm")),
        ("routing session to {trigger} changed state Established -> Idle", "prefix withdrawn by {trigger}",
         "{n} route updates processed in 10s"),
        ("Dampen or shut the unstable peering session.",
         "Pin traffic to the stable path while the session is investigated.",
         "Check the peer for a hold-timer or policy mismatch before re-enabling."),
        ("Which peering session is changing state?", "Did a routing policy change precede the instability?"),
        "peer-{n}-{m}"),
    Category(
        "dns_failure", "DNS resolution failure", "net-dns",
        (("name resolution failing", "DNS lookups timing out", "hostnames not resolving",
          "the resolver returning SERVFAIL"),
         ("services unable to find their dependencies", "clients that cannot locate endpoints",
          "connection attempts failing before they start", "endpoint discovery breaking"),
         ("for one zone only", "limited to a single domain suffix", "affecting a specific record set",
          "scoped to one namespace")),
        ("resolver timeout for {trigger} after 5000ms", "SERVFAIL returned for zone {trigger}",
         "cache miss ratio at {n} percent"),
        ("Fail the affected zone over to the secondary resolvers.",
         "Flush the resolver cache for the affected zone.",
         "Verify zone delegation and the health of the authoritative servers."),
        ("Which zone or record set is failing to resolve?", "Do the authoritative servers answer directly?"),
        "{word}-{n}.internal.example"),
    Category(
        "memory_leak", "Memory leak and out-of-memory restarts", SERVICE_TEAM,
        (("memory climbing steadily", "resident memory growing without bound", "heap usage creeping up",
          "a slow memory leak"),
         ("processes being killed for memory", "instances restarting on their own",
          "workers crashing and coming back", "replicas evicted under memory pressure"),
         ("over several hours", "gradually since the last restart", "in a sawtooth pattern",
          "building up through the day")),
        ("process {trigger} killed: out of memory (rss {n}0 MB)", "heap usage {n} percent, GC pause {m} ms",
         "worker restarted, uptime {m} minutes"),
        ("Restart the affected instances in a rolling fashion to restore headroom.",
         "Capture a heap profile from a growing instance before it restarts.",
         "Roll back to the previous build if the growth started with a release."),
        ("When did memory start growing, and does it line up with a release?",
         "Is growth tied to a specific request type or tenant?"),
        "{word}-worker-{n}"),
    Category(
        "disk_full", "Disk full", SERVICE_TEAM,
        (("disk filling up", "the volume running out of space", "no free space on the data drive",
          "storage at capacity"),
         ("writes failing", "the service unable to persist data", "log rotation stalling",
          "new files being rejected"),
         ("on a subset of nodes", "on the oldest hosts", "on machines with small volumes",
          "on nodes that missed cleanup")),
        ("write failed: no space left on device ({trigger})", "volume {trigger} at {n} percent",
         "log rotation skipped: insufficient space"),
        ("Free space by purging rotated logs and temporary files.",
         "Move the node out of rotation until the volume is below the threshold.",
         "Fix the cleanup job and add a disk usage alert at 80 percent."),
        ("Which volume is full and what is consuming it?", "Did the cleanup job run on the affected nodes?"),
        "/data/vol{n}"),
    Category(
        "dependency_timeout", "Downstream dependency timeout", SERVICE_TEAM,
        (("a downstream dependency responding slowly", "calls to a backing service timing out",
          "an upstream API taking too long", "a dependent system not answering in time"),
         ("request queues backing up", "threads waiting on outbound calls", "retries piling up",
          "callers hitting deadline exceeded"),
         ("while our own hosts look healthy", "with normal CPU and memory locally",
          "although local resources are fine", "without any local resource pressure")),
        ("call to {trigger} exceeded deadline of 2000ms", "circuit breaker OPEN for {trigger}",
         "{n} retries queued for outbound calls"),
        ("Open the circuit breaker and serve the degraded path.",
         "Reduce the retry budget to stop amplifying load on the dependency.",
         "Engage the owning team of the slow dependency with the trace ids."),
        ("Which dependency is slow, and is its owner already engaged?",
         "Are retries amplifying the load on the dependency?"),
        "{word}-api-v{n}"),
    Category(
        "capacity_saturation", "Capacity saturation", SERVICE_TEAM,
        (("a surge in traffic", "request volume well above forecast", "an unexpected load spike",
          "demand exceeding provisioned capacity"),
         ("CPU pinned at the limit", "all instances saturated", "no headroom left on the fleet",
          "autoscaling already at its maximum"),
         ("during the regional peak", "at the busiest hour", "as a large tenant ramped up",
          "when a batch workload started")),
        ("cpu utilization {n} percent across {m} instances", "autoscaler at max replicas ({trigger})",
         "request rate above provisioned capacity"),
        ("Scale out the pool manually beyond the autoscaler ceiling.",
         "Apply rate limits to the largest callers to protect the fleet.",
         "Shift a share of traffic to a neighbouring region."),
        ("Is the load organic growth or a single caller?", "Is the autoscaler already at its ceiling?"),
        "pool-{word}-{n}"),
    Category(
        "bad_deployment", "Bad deployment or regression", SERVICE_TEAM,
        (("a new build", "the latest release", "a freshly deployed version", "the most recent binary"),
         ("crashing on startup", "throwing unhandled exceptions", "failing health checks",
          "returning errors on a code path that worked before"),
         ("only on upgraded nodes", "in the rings that took the release", "on hosts running the new version",
          "wherever the rollout has reached")),
        ("unhandled exception in {trigger}", "health probe failed on {trigger}",
         "{n} instances on the new build, {m} failing"),
        ("Halt the rollout and roll back to the previous build.",
         "Compare failing and healthy nodes by build version.",
         "Add the failing path to pre-deployment validation before retrying."),
        ("Which build is on the failing nodes?", "How far has the rollout progressed?"),
        "build-2026.{n}.{m}"),
    Category(
        "link_packet_loss", "Link packet loss or hardware fault", "dc-ops",
        (("packet loss on a link", "a degraded network link", "frames being dropped on an interface",
          "CRC errors on a port"),
         ("retransmissions climbing", "throughput collapsing", "latency jitter between sites",
          "connections stalling mid-transfer"),
         ("between two sites", "on one path only", "on a single uplink", "for traffic crossing one device")),
        ("interface {trigger} input errors {n}, CRC {m}", "packet loss {n} percent on {trigger}",
         "link {trigger} changed state {m} times"),
        ("Drain traffic from the degraded link.",
         "Open a hardware ticket to replace the optic or cable.",
         "Return the link to service only after an error-free soak period."),
        ("Which interface shows input or CRC errors?", "Is loss limited to one path or device?"),
        "et-{n}/{m}/{n}"),
    Category(
        "auth_token_failure", "Authentication token failures", "platform-identity",
        (("authentication tokens being rejected", "sign-in tokens failing validation",
          "401 responses for valid callers", "token signature checks failing"),
         ("callers locked out", "service-to-service calls unauthorized", "users asked to sign in repeatedly",
          "access denied for known clients"),
         ("after a signing key rotation", "since the key set was refreshed",
          "following an identity provider change", "once the old key was retired")),
        ("token validation failed: unknown key id {trigger}", "401 Unauthorized returned for {n} percent of calls",
         "key set refresh failed, using cached keys"),
        ("Refresh the signing key set on all validators.",
         "Re-publish the previous signing key until every validator has the new one.",
         "Extend key overlap during rotations so old tokens stay valid."),
        ("Was a signing key rotated recently?", "Do all validators hold the current key set?"),
        "kid-{hex}"),
    Category(
        "quorum_loss", "Cluster quorum loss", "platform-cluster",
        (("the cluster losing quorum", "a majority of nodes down", "the management plane unresponsive",
          "system services unable to elect a leader"),
         ("management commands timing out", "the control plane not answering", "upgrades stuck midway",
          "health queries hanging"),
         ("after a rolling upgrade", "following a node configuration change",
          "once several nodes restarted together", "when seed nodes went offline")),
        ("quorum lost: {n} of {m} nodes reachable", "leader election failed, {trigger} unreachable",
         "{trigger} did not rejoin after restart"),
        ("Stop all mutating operations on the cluster.",
         "Bring seed nodes back first until a majority is reachable.",
         "Roll the triggering change back through the deployment pipeline, not by hand."),
        ("How many nodes are up, and are the seed nodes among them?",
         "Which change or upgrade was in flight when quorum was lost?"),
        "node-{hex}"),
)
CATEGORY_BY_KEY = {c.key: c for c in CATEGORIES}

NOISE_SENTENCES = (
    "Customers reported intermittent failures.",
    "Latency increased in the affected region.",
    "The availability alert paged the on-call engineer.",
    "Error rate crossed the alert threshold.",
    "Multiple tenants are impacted.",
    "Dashboards show elevated errors.",
    "The issue was first noticed by synthetic probes.",
    "Impact appears limited to one region.",
    "No customer communication has gone out yet.",
    "Timeouts and retries are visible in client logs.",
)
GENERIC_LOGS = (
    "request failed with status 503",
    "timeout waiting for response after 30000ms",
    "retry attempt 3 of 3, giving up",
    "connection reset by peer",
    "health check degraded",
)
LEADS = ("We are seeing", "On-call observed", "Monitoring shows", "Reports mention", "Engineers noticed")

GENERIC_TSGS = (
    ("General triage checklist", ("Confirm customer impact and scope.", "Check recent changes in the region.",
                                  "Compare healthy and unhealthy instances.", "Decide whether to roll back.")),
    ("Paging and communication policy", ("Page the owning team for any Sev 2 incident.",
                                         "Post a status update every 30 minutes.",
                                         "Name an incident commander for multi-team incidents.")),
    ("Post-incident review template", ("Record the timeline of detection and mitigation.",
                                       "List contributing factors without blame.",
                                       "File follow-up items with owners and dates.")),
)


def _fill(template: str, rng: random.Random, trigger: str = "") -> str:
    """Replace the placeholders of a template with random values ({trigger} with the given artifact)."""
    return (template.replace("{trigger}", trigger)
            .replace("{word}", rng.choice(WORDS))
            .replace("{region}", rng.choice(REGIONS))
            .replace("{hex}", f"{rng.randrange(16 ** 4):04x}")
            .replace("{n}", str(rng.randint(2, 97)))
            .replace("{m}", str(rng.randint(2, 48))))


def owner_for(category: Category, service: str) -> str:
    """Team that should own an incident of this category on this service."""
    return SERVICES[service] if category.owner == SERVICE_TEAM else category.owner


def _incident_text(rng: random.Random, cat: Category, service: str, region: str, trigger: str,
                   weights: tuple[float, ...], artifact_rate: float) -> dict:
    """Title, summary and logs for one incident of the given category."""
    def form(group: int) -> str:
        """One of the four phrasings of a symptom group, picked with the given weights.
        Past and new incidents use different weights: that is the paraphrase gap."""
        return rng.choices(cat.concepts[group], weights=weights, k=1)[0]

    cause, effect = form(0), form(1)
    if rng.random() < GENERIC_TITLE_RATE:
        title = rng.choice((f"{service}: availability alert ({region})", f"{service} error rate high in {region}",
                            f"Degraded {service} in {region}"))
    else:
        title = rng.choice((f"{service}: {effect} ({region})", f"{effect.capitalize()} on {service} in {region}",
                            f"{service} degraded in {region}: {effect}"))

    sentences = [f"{rng.choice(LEADS)} {effect}" + (f" {form(2)}." if rng.random() < 0.5 else ".")]
    if rng.random() < CAUSE_STATED_RATE:
        sentences.append(f"{rng.choice(LEADS)} {cause}.")
    sentences += rng.sample(NOISE_SENTENCES, k=rng.randint(1, 2))
    if rng.random() < CONFUSER_RATE:
        # A wrong hypothesis: the report mentions a symptom of a different cause.
        other = rng.choice([c for c in CATEGORIES if c.key != cat.key])
        sentences.append(f"Initially suspected {rng.choice(other.concepts[0])}, not confirmed.")
    if rng.random() < artifact_rate:
        sentences.append(f"Related artifact: {trigger}.")
    rng.shuffle(sentences)

    # Two log lines that are each either specific to this cause or generic, plus one that is always generic.
    logs = [_fill(t, rng, trigger) if rng.random() < SPECIFIC_LOG_RATE else _fill(rng.choice(GENERIC_LOGS), rng)
            for t in rng.sample(cat.logs, k=2)]
    logs.append(_fill(rng.choice(GENERIC_LOGS), rng))
    return {"title": title, "summary": " ".join(sentences), "logs": logs}


def generate(seed: int = SEED) -> dict[str, list[dict]]:
    """Return {'history': [...], 'test': [...], 'tsgs': [...]}; same seed, same data."""
    rng = random.Random(seed)

    # 1. Guides: one per root cause, then three generic ones that match no cause (distractors).
    tsgs = []
    for i, cat in enumerate(CATEGORIES, start=1):
        tsgs.append({
            "id": f"TSG-{i:03d}", "title": f"Troubleshooting guide: {cat.title}", "root_cause": cat.key,
            "owner_team": "owning team of the affected service" if cat.owner == SERVICE_TEAM else cat.owner,
            # Guides are written in the author's own words: the first two phrasings only.
            "symptoms": [f"{g[0].capitalize()}." for g in cat.concepts[:2]] + [f"{cat.concepts[1][1].capitalize()}."],
            "diagnosis": [f"Look for log lines such as: {_fill(t, rng, 'the affected artifact')}" for t in cat.logs],
            "mitigation": list(cat.mitigation),
            "questions": list(cat.questions),
        })
    for j, (title, steps) in enumerate(GENERIC_TSGS, start=len(CATEGORIES) + 1):
        tsgs.append({"id": f"TSG-{j:03d}", "title": title, "root_cause": None, "owner_team": None,
                     "symptoms": [], "diagnosis": [], "mitigation": list(steps), "questions": []})
    tsg_id = {t["root_cause"]: t["id"] for t in tsgs if t["root_cause"]}

    # 2. Past incidents: resolved, so each carries its root cause, owner, guide and resolution.
    history = []
    for cat in CATEGORIES:
        for _ in range(N_HISTORY_PER_CATEGORY):
            service, region = rng.choice(list(SERVICES)), rng.choice(REGIONS)
            trigger = _fill(cat.trigger, rng)
            inc = _incident_text(rng, cat, service, region, trigger, HISTORY_FORM_WEIGHTS, ARTIFACT_NAMED_RATE)
            inc.update(service=service, region=region, severity=rng.choice((2, 3, 3, 4)), root_cause=cat.key,
                       owner_team=owner_for(cat, service), tsg_id=tsg_id[cat.key], trigger=trigger,
                       resolution=f"Root cause: {cat.title.lower()}. {rng.choice(cat.mitigation)}")
            history.append(inc)
    rng.shuffle(history)
    for i, inc in enumerate(history, start=1):
        inc["id"] = f"INC-H-{i:04d}"

    by_category: dict[str, list[dict]] = {}
    for inc in history:
        by_category.setdefault(inc["root_cause"], []).append(inc)

    # 3. New incidents: the truth goes under "labels" and is only read by the scoring code.
    test = []
    for cat in CATEGORIES:
        for _ in range(N_TEST_PER_CATEGORY):
            duplicate_of = None
            if rng.random() < RECURRENCE_RATE:
                # A recurrence copies the service and the artifact of one past incident.
                past = rng.choice(by_category[cat.key])
                service, region, trigger, duplicate_of = past["service"], past["region"], past["trigger"], past["id"]
                if rng.random() < RECURRENCE_OTHER_REGION:
                    region = rng.choice([r for r in REGIONS if r != region])
            else:
                service, region = rng.choice(list(SERVICES)), rng.choice(REGIONS)
                trigger = _fill(cat.trigger, rng)
            inc = _incident_text(rng, cat, service, region, trigger, TEST_FORM_WEIGHTS,
                                 RECURRENCE_NAMES_ARTIFACT if duplicate_of else ARTIFACT_NAMED_RATE)
            inc.update(service=service, region=region, severity=rng.choice((2, 3, 3, 4)),
                       labels={"root_cause": cat.key, "owner_team": owner_for(cat, service),
                               "tsg_id": tsg_id[cat.key], "duplicate_of": duplicate_of})
            test.append(inc)
    rng.shuffle(test)
    for i, inc in enumerate(test, start=1):
        inc["id"] = f"INC-T-{i:04d}"
        inc["split"] = "dev" if i % 2 else "eval"     # thresholds are chosen on dev, reported on eval
    return {"history": history, "test": test, "tsgs": tsgs}


def write(out_dir: str | Path = "data", seed: int = SEED) -> dict[str, int]:
    """Generate the dataset and write it as JSON Lines files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = generate(seed)
    for name, rows in (("incidents_history", data["history"]), ("incidents_test", data["test"]),
                       ("tsgs", data["tsgs"])):
        # newline="\n": the same bytes on every platform, so "same seed, same data" can be tested.
        with open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
    return {k: len(v) for k, v in data.items()}
