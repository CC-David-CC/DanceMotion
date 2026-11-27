"""Encode one verified, complete camera stream and check the resulting video.

Sparse inspection samples are deliberately rejected: their original timestamps
must not become a false consecutive 24-fps animation. Requires existing FFmpeg
and ffprobe; installs nothing. Uses the exact ordered PNGs in the observations.
"""

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from scene_contract import require_name
from verify_releve_sequence import verify_observations

ROOT = Path(__file__).resolve().parents[1]


def encode(observation_path, camera_name, overwrite=False):
    observation_path = observation_path.expanduser().resolve()
    observation_path.relative_to(ROOT)
    observation_bytes = observation_path.read_bytes()
    data = json.loads(observation_bytes)
    source = (ROOT / data["source_manifest"]).resolve()
    source.relative_to(ROOT)
    source_bytes = source.read_bytes()
    clip = json.loads(source_bytes)
    verify_observations(clip, data, ROOT)
    expected = list(range(1, len(clip["frames"]) + 1))
    if [frame["frame"] for frame in data["frames"]] != expected:
        raise ValueError("A sparse smoke sample cannot be encoded as consecutive video; render all 96 frames")
    require_name(camera_name, "Camera name")
    if camera_name not in data["cameras"]:
        raise ValueError(f"Unknown camera: {camera_name}")
    paths = [(ROOT / frame["views"][camera_name]["image"]).resolve() for frame in data["frames"]]
    output = paths[0].parent / f"{camera_name}.mp4"
    output.resolve().relative_to(ROOT)
    if len({path.parent for path in paths}) != 1:
        raise ValueError("Expected one render directory for this stream")
    output.relative_to((ROOT / "renders").resolve())
    if output.is_symlink() or (output.exists() and not output.is_file()):
        raise ValueError(f"Refusing nonregular video destination: {output}")
    if output.exists() and not overwrite:
        raise ValueError(f"Video exists: {output}; use --overwrite for this generated video")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("This step needs the already-installed ffmpeg and ffprobe commands")
    fps = clip["fps"]
    width, height = data["cameras"][camera_name]["resolution"]
    if width % 2 or height % 2:
        raise ValueError("This yuv420p video profile requires even image dimensions")
    fd, temporary_name = tempfile.mkstemp(prefix=f".{camera_name}-", suffix=".mp4", dir=output.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        command = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin", "-y",
                   "-f", "image2pipe", "-vcodec", "png", "-framerate", str(fps), "-i", "pipe:0",
                   "-frames:v", str(len(paths)), "-an", "-c:v", "libx264",
                   "-threads", "2", "-preset", "veryfast", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            try:
                try:
                    for frame, path in zip(data["frames"], paths):
                        content = path.read_bytes()
                        recorded = frame["views"][camera_name]["sha256"]
                        if hashlib.sha256(content).hexdigest() != recorded:
                            raise RuntimeError(f"Image changed during encoding: {path}")
                        process.stdin.write(content)
                    process.stdin.close()
                except BrokenPipeError:
                    # Preserve FFmpeg's actual diagnostic instead of a pipe traceback.
                    pass
                returncode = process.wait()
                if returncode:
                    errors.seek(0)
                    raise RuntimeError("FFmpeg failed:\n" + errors.read().decode("utf-8", errors="replace"))
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                raise
            finally:
                if process.stdin and not process.stdin.closed:
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames,duration",
             "-of", "json", str(temporary)], capture_output=True, text=True, check=True)
        stream = json.loads(probe.stdout)["streams"][0]
        if (int(stream["nb_read_frames"]) != len(paths)
                or stream["width"] != width or stream["height"] != height
                or Fraction(stream["avg_frame_rate"]) != fps
                or not math.isclose(float(stream["duration"]), len(paths) / fps, abs_tol=1e-5)):
            raise RuntimeError(f"Encoded video timing/coverage mismatch: {stream}")
        if source.read_bytes() != source_bytes or observation_path.read_bytes() != observation_bytes:
            raise RuntimeError("Source or observations changed during encoding; video was not committed")
        if output.exists() and not overwrite:
            raise RuntimeError(f"Video appeared during encoding; preserving it: {output}")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print("RELEVE_VIDEO_VERIFIED")
    print("Camera:", camera_name, "Frames:", len(paths), "FPS:", fps, "Duration:", len(paths) / fps, "s")
    print("Video:", output)
    print("Video SHA256:", hashlib.sha256(output.read_bytes()).hexdigest())
    print("Open this video locally to check playback; encoding verification does not establish visual acceptance.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path, nargs="?", default=ROOT / "data/releve_sequence_observations.json")
    parser.add_argument("--camera", default="front")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    encode(args.observations, args.camera, args.overwrite)


if __name__ == "__main__":
    main()
