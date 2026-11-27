"""Group leakage audit and duration-weighted independent annotation agreement."""

from collections import defaultdict

CONCERNS = ["concern_absent", "concern_present", "indeterminate"]


def grouping(inventory):
    sources = inventory["sources"]
    ids = [s["source_id"] for s in sources]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source IDs")
    parent = {identity: identity for identity in ids}

    def find(identity):
        while parent[identity] != identity:
            parent[identity] = parent[parent[identity]]
            identity = parent[identity]
        return identity

    seen = {}
    incomplete = []
    for source in sources:
        identity = source["source_id"]
        review = source.get("review", {})
        tokens = []
        for field in ("bout_id", "session_id", "original_group_id"):
            value = review.get(field)
            if isinstance(value, str) and value.strip() and value.lower() != "unknown":
                tokens.append((field, value))
        athletes = review.get("athlete_ids", [])
        known_athletes = [a for a in athletes if isinstance(a, str) and a.strip() and a.lower() != "unknown"]
        tokens.extend(("athlete_id", a) for a in known_athletes)
        if not any(field in ("bout_id", "session_id") for field, _ in tokens) or len(set(known_athletes)) < 2:
            incomplete.append(identity)
        for token in tokens:
            if token in seen:
                left, right = find(identity), find(seen[token])
                parent[max(left, right)] = min(left, right)
            else:
                seen[token] = identity
    groups = defaultdict(list)
    for identity in ids:
        groups[find(identity)].append(identity)
    return {"groups": [{"group_id": "group_" + root, "source_ids": sorted(members)}
                       for root, members in sorted(groups.items())],
            "sources_with_incomplete_group_metadata": incomplete,
            "athlete_disjoint_claim_supported": bool(ids) and not incomplete,
            "note": "Connected components only; no train/test allocation. Missing or unrecognized identity links may remain."}


def agreement(dataset, first, second):
    annotators = {a["annotator_id"]: a for a in dataset["annotators"]}
    if first == second:
        raise ValueError("Choose two different annotators")
    for name in (first, second):
        row = annotators.get(name)
        if not row or row.get("kind") != "independent" or row.get("confirmed") is not True:
            raise ValueError("Agreement requires two confirmed independent annotators")
    by_attempt = defaultdict(lambda: {first: [], second: []})
    for row in dataset["intervals"]:
        if row["annotator_id"] in (first, second):
            by_attempt[row["attempt_id"]][row["annotator_id"]].append(row)
    matrix = [[0.0] * 3 for _ in range(3)]
    requested = 0.0
    paired = 0.0
    attempts = []
    # Sweep boundaries rather than expanding intervals into pseudo-independent frames.
    for identity, annotations in by_attempt.items():
        boundaries = sorted({time for rows in annotations.values() for row in rows
                             for time in (row["start_s"], row["end_s"])})
        common = 0.0
        for start, end in zip(boundaries, boundaries[1:]):
            active = []
            for name in (first, second):
                candidates = [r for r in annotations[name] if r["start_s"] <= start and end <= r["end_s"]]
                if len(candidates) > 1:
                    raise ValueError("Overlapping annotations; validate first")
                active.append(candidates[0] if candidates else None)
            duration = end - start
            if any(active):
                requested += duration
            if all(active):
                paired += duration
                common += duration
                i, j = [CONCERNS.index(r["concern"]) for r in active]
                matrix[i][j] += duration
        if common:
            attempts.append(identity)
    binary = [row[:2] for row in matrix[:2]]
    n = sum(map(sum, binary))
    observed = (binary[0][0] + binary[1][1]) / n if n else None
    expected = sum(sum(binary[i]) * sum(row[i] for row in binary) for i in range(2)) / n**2 if n else None
    kappa = (observed - expected) / (1 - expected) if n and expected < 1 - 1e-12 else None
    positives = 2 * binary[1][1] + binary[0][1] + binary[1][0]
    union = binary[1][1] + binary[0][1] + binary[1][0]
    return {
        "annotators": [first, second], "units": "attempt_seconds",
        "paired_attempt_count": len(attempts), "attempt_ids": sorted(attempts),
        "union_annotated_duration_s": requested, "paired_duration_s": paired,
        "paired_coverage": paired / requested if requested else None,
        "concern_order": CONCERNS, "three_class_confusion_duration_s": matrix,
        "paired_determinate_duration_s": n,
        "paired_indeterminate_fraction": (paired - n) / paired if paired else None,
        "determinate_agreement": observed, "duration_weighted_cohen_kappa": kappa,
        "positive_agreement": 2 * binary[1][1] / positives if positives else None,
        "positive_time_iou_on_paired_determinate_support": binary[1][1] / union if union else None,
        "note": "Duration-weighted descriptive pilot metrics; no frame independence, confidence interval, or event matching is claimed. Empty/undefined metrics are null.",
    }
