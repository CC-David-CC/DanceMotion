"""Check a reviewer export against the original recordings, clock alignment and rubric."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path

from import_session import alignment, digest, inspect


RUBRIC = Path(__file__).with_name("action-rubric.json")


def verify(session_file, review_file):
    session = json.loads(session_file.read_text())
    review = json.loads(review_file.read_text())
    rubric = json.loads(RUBRIC.read_text())
    expected = dict(format="dancecoach-action-review-v1", rubric_version=rubric["version"], rubric_sha256=digest(RUBRIC),
                    session_id=session["session_id"], kind=session["kind"], session_sha256=digest(session_file))
    if any(review.get(k) != v for k, v in expected.items()):
        raise ValueError("Review does not match this session and rubric")
    if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip() or review.get("reviewer_role") not in rubric["reviewer_role"]:
        raise ValueError("Missing reviewer identity or role")
    if not isinstance(review.get("labels"), list) or not review["labels"]:
        raise ValueError("No review intervals")
    cameras = session["cameras"]
    for camera in cameras:
        original = inspect(session_file.parent / camera["file"])
        if any(original[k] != camera[k] for k in ("sha256", "pts", "stream")):
            raise ValueError(f"Original recording differs from session for {camera['id']}")
    timing = alignment(cameras, [c["cue_frames"] for c in cameras], session["max_skew_ms"] / 1000)
    if timing != session["timing"]:
        raise ValueError("Session timing differs from original exposure clocks and cue marks")
    samples = timing["samples"]
    seen, current = set(), set()
    for item in review["labels"]:
        label_id, revises = item["id"], item["supersedes"]
        if not isinstance(label_id, str) or not label_id.strip() or label_id in seen:
            raise ValueError("Expected a distinct interval identifier")
        stamp_utc = item["authored_at_utc"]
        if not stamp_utc.endswith("Z") or datetime.fromisoformat(stamp_utc.replace("Z", "+00:00")).utcoffset() != timedelta(0):
            raise ValueError("Expected a UTC timestamp from the reviewer's device")
        if revises is not None and revises not in current:
            raise ValueError("Revision does not refer to a current interval")
        for key in ("action", "extent", "side", "confidence"):
            if item[key] not in rubric[key]:
                raise ValueError(f"Unknown {key}")
        if item["subject"] not in [*session["subjects"], "__unidentified"]:
            raise ValueError("Unknown dancer")
        if not isinstance(item["observation"], str) or not item["observation"].strip():
            raise ValueError("Missing observation or uncertainty explanation")
        lo, hi = item["start_frame"], item["end_frame"]
        if type(lo) is not int or type(hi) is not int or not samples[0]["primary_frame"] <= lo <= hi <= samples[-1]["primary_frame"]:
            raise ValueError("Invalid primary exposure interval")
        rows = samples[lo - samples[0]["primary_frame"]:hi - samples[0]["primary_frame"] + 1]
        if item["start_s"] != rows[0]["time_s"] or item["end_s"] != rows[-1]["time_s"]:
            raise ValueError("Interval times differ from the primary exposure clock")
        for i, (view, camera) in enumerate(zip(item["views"], cameras, strict=True)):
            frames = [r["primary_frame" if i == 0 else "other_frame"] for r in rows]
            frames = [f for f in frames if f is not None]
            def stamp(frame):
                return dict(frame=frame, pts=str(camera["pts"][frame]))
            expected_view = dict(camera=camera["id"], sha256=camera["sha256"], time_base=camera["stream"]["time_base"],
                                 matched_ticks=len(frames), distinct_frames=len(set(frames)),
                                 first=stamp(frames[0]) if frames else None, last=stamp(frames[-1]) if frames else None)
            if any(view[k] != v for k, v in expected_view.items()):
                raise ValueError("View evidence differs from the aligned source exposures")
            if view["visibility"] not in rubric["visibility"] or (view["visibility"] == "unavailable") != (not frames):
                raise ValueError("View visibility contradicts exposure availability")
        seen.add(label_id)
        current.discard(revises)
        current.add(label_id)
    return dict(kind=session["kind"], session_id=session["session_id"], reviewer=review["reviewer"],
                role=review["reviewer_role"], rubric=rubric["version"], recorded_intervals=len(seen),
                current_intervals=len(current), sha256=digest(review_file))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.session, args.review), indent=2))
