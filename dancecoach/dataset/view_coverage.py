"""Count synchronized landmark observations for each declared subset of cameras."""
import argparse
import hashlib
import json
from pathlib import Path


def summarize(index_path):
    index = json.loads(index_path.read_text())
    views = {}
    reference = None
    for camera, capture in index["views"].items():
        path = index_path.parent / capture
        labels = json.loads(path.with_name("landmarks.json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != labels["capture_sha256"]:
            raise ValueError(f"Capture hash mismatch for {camera}")
        samples = labels["samples"]
        frames = [s["frame"] for s in samples]
        if frames != index["frames"] or labels["subject"] != index["subject"]:
            raise ValueError(f"Unaligned subject or frames for {camera}")
        world = [(s["video_s"], [j["world_m"] for j in s["landmarks"]]) for s in samples]
        identity = (labels["joint_ids"], world)
        if reference is not None and identity != reference:
            raise ValueError(f"Unaligned joint coordinates for {camera}")
        reference = identity
        views[camera] = [j["center_ray"] for s in samples for j in s["landmarks"]]
    results = []
    for group in index["groups"]:
        counts = [sum(status == "target_marker" for status in ray)
                  for ray in zip(*(views[c] for c in group), strict=True)]
        results.append(dict(cameras=group, joint_frames=len(counts), visible_in_one_or_more=sum(n>=1 for n in counts),
                            visible_in_two_or_more=sum(n>=2 for n in counts),
                            visible_view_counts_by_frame=[counts[i:i+len(reference[0])]
                                                       for i in range(0,len(counts),len(reference[0]))]))
    return dict(performance=index["performance"], frames=index["frames"], joint_ids=reference[0],
                rule="The center ray hits this specific joint marker. Coincident marker hits are excluded.",
                groups=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.index),indent=2)+"\n")
