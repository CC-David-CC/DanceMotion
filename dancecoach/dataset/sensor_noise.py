"""Apply an independent Gaussian noise proxy to clean, display-encoded RGB samples."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply(capture_path):
    capture = json.loads(capture_path.read_text())
    sigma = capture["design"]["read_noise_std_8bit"]
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Expected a nonnegative finite standard deviation")
    output = capture_path.parent / "rgb-noise"
    output.mkdir(exist_ok=True)
    samples = []
    for sample in capture["samples"]:
        source = capture_path.parent / sample["filename"]
        if digest(source) != sample["sha256"]:
            raise ValueError(f"Source checksum mismatch for {source}")
        with Image.open(source) as image:
            clean = np.array(image.convert("RGB"), dtype=np.float32)
        key = f"rgb-noise-v1/{capture['camera_id']}/{sample['frame']}/{sample['sha256']}"
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
        generator = np.random.Generator(np.random.PCG64(seed))
        noise = generator.standard_normal(clean.shape, dtype=np.float32) * sigma
        rgb = np.clip(np.rint(clean + noise), 0, 255).astype(np.uint8)
        dest = output / source.name
        Image.fromarray(rgb).save(dest)
        samples.append(dict(frame=sample["frame"], video_s=sample["video_s"], filename=dest.name,
                            source_sha256=sample["sha256"], sha256=digest(dest), seed=seed,
                            rms_difference_8bit=float(np.sqrt(np.mean((rgb-clean)**2)))))
    result = dict(method="Independent additive Gaussian per 8-bit output RGB channel, rounded and clipped",
                  camera_id=capture["camera_id"], capture_sha256=digest(capture_path),
                  requested_std_8bit=sigma, numpy_version=np.__version__, samples=samples)
    (output/"manifest.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures",nargs="+",type=Path)
    for path in parser.parse_args().captures:
        apply(path)
