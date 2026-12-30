"""Root-cause classes and the first checks each one suggests.

The classes describe what set an outage off, not where it hurt. One incident can have several.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Cause:
    id: str
    name: str
    definition: str
    checks: tuple[str, ...]


_CAUSES = (
    Cause(
        "config",
        "Configuration change",
        "A setting, policy, route, rule or flag was changed, and the new value was wrong.",
        (
            "List configuration, flag, routing and firewall changes in the hour before onset.",
            "Diff the running configuration against the last known good version.",
            "Revert the newest change, even if it looks unrelated.",
        ),
    ),
    Cause(
        "bug",
        "Software defect",
        "Code did the wrong thing: a crash, race, leak or logic error, new or long dormant.",
        (
            "Compare the first error with deploy times, including slow rollouts from days ago.",
            "Read the first stack trace, not the most common one.",
            "Look for one input, tenant or message that every crash has in common.",
        ),
    ),
    Cause(
        "load",
        "Overload",
        "More work arrived than the system could do, often made worse by retries.",
        (
            "Compare request rate, queue depth and connection counts with the same time last week.",
            "Check whether clients retry without backoff, and shed or rate limit that traffic.",
            "Find the slowest shared dependency before adding capacity in front of it.",
        ),
    ),
    Cause(
        "limit",
        "Hard limit reached",
        "A counter, quota, file size, memory or descriptor limit was reached.",
        (
            "Check integer key ranges, transaction ID age and sequence values.",
            "Check file descriptor, thread, connection and provider quota limits.",
            "Look for a metric that rose slowly for weeks and then stopped.",
        ),
    ),
    Cause(
        "upgrade",
        "Upgrade or migration",
        "A version upgrade, schema change or migration behaved differently from what was expected.",
        (
            "List upgrades, schema changes and image rebuilds from the last few days.",
            "Check for mixed versions running side by side.",
            "Check locks, stale statistics and data written in the new format before rolling back.",
        ),
    ),
    Cause(
        "network",
        "Network fault",
        "Links, switches or routes failed, or split the system into parts.",
        (
            "Measure packet loss between racks, zones and providers, not only to the internet.",
            "Compare the membership view of several cluster nodes.",
            "Look for a device that is half broken and take it out of service.",
        ),
    ),
    Cause(
        "failover",
        "Failover or split brain",
        "Automatic promotion, leader election or replication made things worse.",
        (
            "Confirm that exactly one primary or leader exists.",
            "Compare replication positions before allowing writes.",
            "Pause automatic failover until the state is understood.",
        ),
    ),
    Cause(
        "power",
        "Facility power",
        "A site lost utility power, generators or UPS.",
        (
            "Ask the facility or cloud provider for power status in the affected zone.",
            "Move traffic to another zone before repairing hosts.",
            "Check for services that quietly depend on the dark site.",
        ),
    ),
    Cause(
        "hardware",
        "Hardware or cooling failure",
        "Disks, memory, switches, controllers or cooling failed.",
        (
            "Group the errors by host, rack, disk model and firmware version.",
            "Check temperatures and hardware error logs.",
            "Verify backups before any repair that rebuilds an array.",
        ),
    ),
    Cause(
        "human",
        "Operator action",
        "Someone ran a command or a script that did more than intended.",
        (
            "Ask in the incident channel what anyone ran by hand in the last hour.",
            "Read shell, console and audit logs for deletes, restarts and truncates.",
            "Stop scheduled cleanup jobs, and protect the remaining copies and backups.",
        ),
    ),
    Cause(
        "security",
        "Attack or compromise",
        "Someone hostile flooded, broke into or abused the system.",
        (
            "Check audit logs for new keys, users and sessions from unfamiliar addresses.",
            "Group inbound traffic by source, path and protocol.",
            "Rotate the exposed credentials and keep the evidence.",
        ),
    ),
    Cause(
        "dependency",
        "Third-party failure",
        "A provider or an upstream service that the system depends on failed.",
        (
            "Check status pages of the cloud, DNS, telecom, identity and payment providers.",
            "Group the failures by the external service that each feature calls.",
            "Switch to the fallback provider or turn off the affected feature.",
        ),
    ),
    Cause(
        "time",
        "Time or expiry",
        "A certificate, signature or date boundary passed, or the clock jumped.",
        (
            "Check expiry dates of certificates, signing keys and tokens, including intermediates.",
            "Check whether onset matches midnight UTC, a leap day or a leap second.",
            "Compare clocks across hosts.",
        ),
    ),
)

CAUSES: dict[str, Cause] = {cause.id: cause for cause in _CAUSES}
