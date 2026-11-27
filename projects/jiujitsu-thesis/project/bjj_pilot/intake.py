"""Candidate discovery records and independent reviewer work files."""

import copy
import hashlib
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

from .media import utc_now
from .validation import validate


def canonical_url(value):
    parts = urlsplit(value.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
        raise ValueError("Candidate URL must be an HTTP(S) URL without embedded credentials")
    host = parts.hostname.lower()
    query = parse_qs(parts.query)
    video_id = None
    if host in ("youtu.be", "www.youtu.be"):
        video_id = parts.path.strip("/").split("/")[0]
    elif host in ("youtube.com", "www.youtube.com", "m.youtube.com"):
        if parts.path == "/watch":
            video_id = query.get("v", [None])[0]
        elif parts.path.startswith(("/shorts/", "/embed/", "/live/")):
            video_id = parts.path.split("/")[2]
        if not video_id:
            raise ValueError("Use an individual YouTube video URL, not a channel or playlist")
    if video_id:
        if len(video_id) != 11 or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in video_id):
            raise ValueError("Invalid YouTube video ID")
        return "https://www.youtube.com/watch?" + urlencode({"v": video_id})
    if host in ("youtu.be", "www.youtu.be"):
        raise ValueError("Missing YouTube video ID")
    # Preserve meaningful query fields on other hosts. Only fragments are removed.
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path or "/", parts.query, ""))


def add_candidate(registry, url, title, provider, notes=""):
    if registry.get("schema_version") != "1.0" or not isinstance(registry.get("candidates"), list):
        raise ValueError("Unsupported candidate registry")
    canonical = canonical_url(url)
    if not title.strip() or not provider.strip():
        raise ValueError("Title and provider are required")
    result = copy.deepcopy(registry)
    for row in result["candidates"]:
        if row["canonical_url"] == canonical:
            if url not in row["discovered_urls"]:
                row["discovered_urls"].append(url)
            return result, row["candidate_id"], False
    identity = "candidate_" + hashlib.sha256(canonical.encode()).hexdigest()[:16]
    result["candidates"].append({
        "candidate_id": identity, "canonical_url": canonical,
        "discovered_urls": [url], "title": title.strip(), "provider": provider.strip(),
        "registered_at": utc_now(), "notes": notes,
        "review": {
            "status": "unreviewed", "reviewer_id": None,
            "heel_hook_attempt": "unknown", "single_shot": "unknown",
            "original_speed": "unknown", "lower_limb_visibility": "unknown",
            "usage_status": "unreviewed", "selection_reason": "",
            "playback_ranges_s": [], "source_id": None,
        },
    })
    return result, identity, True


def candidate_summary(registry):
    rows = registry["candidates"]
    statuses = {}
    for row in rows:
        status = row.get("review", {}).get("status", "unreviewed")
        statuses[status] = statuses.get(status, 0) + 1
    return {"candidate_count": len(rows), "review_status_counts": statuses,
            "linked_source_count": sum(bool(r.get("review", {}).get("source_id")) for r in rows),
            "note": "Links are discovery records, not acquired video or verified research data"}


def reviewer_dataset(dataset, inventory, protocol, reviewer_id, expertise):
    checked = validate(dataset, inventory, protocol)
    if not checked["valid"]:
        raise ValueError("Input dataset is invalid: " + "; ".join(checked["errors"]))
    if not reviewer_id.strip() or not expertise.strip():
        raise ValueError("Reviewer ID and expertise are required")
    clips = [row for row in dataset["clips"] if row["selection"] == "included"]
    clip_ids = {row["clip_id"] for row in clips}
    attempts = [row for row in dataset["attempts"] if row["clip_id"] in clip_ids]
    if not attempts:
        raise ValueError("At least one included clip with a reviewed attempt boundary is required")
    clip_fields = ("clip_id", "source_id", "shot_id", "start_s", "end_s", "athlete_ids",
                   "single_camera_verified", "left_censored", "right_censored")
    attempt_fields = ("attempt_id", "clip_id", "start_s", "end_s", "attacker_id", "defender_id",
                      "target_side", "subtype")
    output_clips = [{key: copy.deepcopy(row[key]) for key in clip_fields} for row in clips]
    for row in output_clips:
        row.update(selection="included", selection_reason="")
    return {
        "schema_version": "1.0", "dataset_kind": "independent_reviewer_work_file",
        "assignment": {
            "reviewer_id": reviewer_id, "created_at": utc_now(),
            "status": "assigned_not_annotated", "input_labels_removed": True,
            "note": "Confirm participant details before marking confirmed=true. Attempt metadata is supplied context and must be checked by the expert.",
        },
        "clips": output_clips,
        "attempts": [{key: copy.deepcopy(row[key]) for key in attempt_fields} for row in attempts],
        "annotators": [{"annotator_id": reviewer_id, "kind": "independent", "expertise": expertise,
                        "confirmed": False}],
        "intervals": [], "keypoints": [], "events": [],
    }
