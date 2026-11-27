"""Record SHA-256 manifests for the native Blender captures on their storage host."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def inventory(folder):
    meta = json.loads((folder / "inventory.json").read_text())
    if folder.resolve() != Path(meta["full_capture_directory"]):
        raise ValueError(f"Expected native capture at {meta['full_capture_directory']}")
    files = []
    frames = meta["frames_per_camera"]
    for room in meta["rooms"]:
        scene = folder / room
        files.extend(scene / f for f in (f"{room}.blend", "capture-50hz.json", "joint-view-labels.npz", "wrist-surfaces.npz"))
        for camera in meta["cameras"]:
            view = scene / "50hz" / camera
            expected = [view / f"{tick:04d}.png" for tick in range(frames)]
            if sorted(view.glob("*.png")) != expected:
                raise ValueError(f"Incomplete or unexpected frame sequence in {view}")
            files.extend(expected)
    images = len(meta["rooms"]) * len(meta["cameras"]) * frames
    assert images == meta["images"]
    files.extend(p for p in folder.iterdir() if p.is_file() and p.suffix in {".json", ".jsonl", ".npz", ".xml"})
    manifest = folder / "native-files.sha256"
    pending = manifest.with_suffix(".partial")
    size = 0
    with pending.open("w") as output:
        for path in sorted(files):
            size += path.stat().st_size
            print(f"{checksum(path)}  {path.relative_to(folder)}", file=output)
    pending.replace(manifest)
    return dict(directory=str(folder.resolve()), manifest=manifest.name, sha256=checksum(manifest),
                bytes=size, files=len(files), images=images, blender_scenes=len(meta["rooms"]))


if __name__ == "__main__":
    matrix = json.loads((HERE / "dart-rig-skin-captures.json").read_text())
    records = [inventory((HERE / row["inventory"]).parent)
               for builds in matrix["actions"].values() for row in builds.values()]
    counts = {k: sum(r[k] for r in records) for k in ("images", "blender_scenes", "bytes", "files")}
    assert counts["images"] == matrix["images"]
    (HERE / "dart-rig-skin-storage.json").write_text(json.dumps(dict(host="llm-60", captures=records, **counts), indent=2) + "\n")
    print(counts)
