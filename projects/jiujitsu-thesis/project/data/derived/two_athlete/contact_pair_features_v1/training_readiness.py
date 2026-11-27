"""Readiness flags and leakage checks, not a training-data accuracy validator."""
from public_bjj_prepare import training_blockers


def readiness_blockers(row):
    blockers = training_blockers(row)
    groups = row.get("group_ids")
    if not isinstance(groups, list) or not groups or any(not isinstance(g, str) or not g.strip() for g in groups):
        blockers.append("group_ids_missing")
    return blockers


def validate_group_splits(rows):
    owners = {}
    for row in rows:
        if readiness_blockers(row):
            raise ValueError("Unreviewed candidate cannot enter a training split")
        for group in row["group_ids"]:
            if group in owners and owners[group] != row["split"]:
                raise ValueError("Bout/athlete/camera group leakage across splits")
            owners[group] = row["split"]
    return owners
