"""Record two synthetic Blender views through Page 3 and audit timing against visible source IDs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from PIL import Image, ImageStat
from playwright.sync_api import expect, sync_playwright

from check_cue_review import onsets, seek
from frame_review import prepare
from import_session import digest, ingest


HERE = Path(__file__).resolve().parent
SITE = HERE.parents[1] / "site"
ORIGIN = "http://localhost:8132"


def simulated_camera(source, destination, start, stride):
    # Bottom band encodes the original 50 Hz Blender exposure, before browser capture.
    filters = ["drawbox=x=0:y=264:w=204:h=24:color=black:t=fill"]
    for bit in range(9):
        expression = f"mod(floor(({start}+{stride}*n)/{2**bit}),2)"
        filters.append(f"drawbox=x={4+18*bit}:y=268:w=14:h=16:color=white:t=fill:enable='{expression}'")
    filters.extend(["drawbox=x=166:y=268:w=14:h=16:color=white:t=fill",
                    "tpad=start_mode=clone:start_duration=1.2:stop_mode=clone:stop_duration=1"])
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-vf", ",".join(filters),
                    "-an", "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", str(destination)], check=True)


def record(playwright, camera, directory, output):
    browser = playwright.chromium.launch(executable_path=shutil.which("chromium"), downloads_path=directory,
        args=["--no-sandbox", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
              "--use-file-for-fake-video-capture="+str(camera)])
    requests = []
    try:
        page = browser.new_page()
        def serve(route):
            path = urlsplit(route.request.url).path
            requests.append((route.request.method, path))
            if path == "/dancecoach/private/takes" and route.request.method == "GET":
                route.fulfill(json=[])
            elif path in ("/dancecoach/3/", "/dancecoach/3/record.js", "/dancecoach/lab.css"):
                relative = path.removeprefix("/dancecoach/")
                route.fulfill(path=SITE / (relative+"index.html" if relative.endswith("/") else relative))
            else:
                route.abort()
        page.route(ORIGIN+"/**", serve)
        page.goto(ORIGIN+"/dancecoach/3/")
        page.locator("#record").click()
        expect(page.locator("#stop")).to_be_enabled()
        page.wait_for_function("document.querySelector('video').currentTime >= 11.6", timeout=25000)
        page.locator("#stop").click()
        page.locator("#keep").click()
        expect(page.locator("[role=status]").first).to_have_text("Draft saved on this device.")
        page.reload()
        expect(page.locator("[role=status]").first).to_have_text("Draft saved on this device.")
        with page.expect_download() as result:
            page.locator("#save-video").click()
        name = result.value.suggested_filename
        target = output.with_suffix(Path(name).suffix)
        result.value.save_as(target)
        assert all(method == "GET" for method, _ in requests)
        return target
    finally:
        browser.close()


def frame_ids(folder):
    values = []
    for path in sorted(folder.glob("*.jpg")):
        with Image.open(path) as image:
            width, height = image.size
            def brightness(x):
                box = tuple(round(v*s) for v,s in zip((x,272,x+5,279),(width/384,height/288)*2))
                return ImageStat.Stat(image.crop(box).convert("L")).mean[0]
            assert brightness(170)>220 and brightness(190)<40, f"Unreadable exposure band at {path.name}: {image.size}, white={brightness(170)}, black={brightness(190)}"
            bits = [brightness(8+18*i) for i in range(9)]
            assert all(v>220 or v<40 for v in bits)
            values.append(sum(1<<i for i,v in enumerate(bits) if v>220))
    return values


def verify_saved(bundle):
    report=json.loads((bundle/"verification.json").read_text())
    session=bundle/"session"
    old=json.loads((session/"session.json").read_text())
    sources=json.loads((bundle/"source-exposures.json").read_text())
    with TemporaryDirectory(dir=bundle.parent) as tmp:
        root=Path(tmp)
        spec={key:old[key] for key in ("kind","session_id","subjects","max_skew_ms","cue_labels")}
        spec["cameras"]=[dict(id=c["id"],media=str((session/c["file"]).resolve())) for c in old["cameras"]]
        specfile=root/"spec.json"
        specfile.write_text(json.dumps(spec))
        timing=ingest(specfile,root/"session",session/"cue-marks.json")
        rebuilt=json.loads((root/"session/session.json").read_text())
        assert rebuilt==old
        assert [c["sha256"] for c in rebuilt["cameras"]]==report["original_hashes"]
        prepare(root/"session/session.json",root/"review",session=True)
        ids=[]
        for i,camera in enumerate(old["cameras"],1):
            directory=root/"review"/f"frames-{i}"
            row=frame_ids(directory)
            assert row==sources["frames_per_camera"][camera["id"]]
            assert onsets(directory)==camera["cue_frames"]
            ids.append(row)
        counts=Counter(ids[1][s["other_frame"]]-ids[0][s["primary_frame"]]
                       for s in timing["samples"] if s["other_frame"] is not None)
        assert dict(counts)=={int(k):v for k,v in report["source_exposure_difference_histogram"].items()}
        assert counts[0]==report["exact_source_exposure_pairs"]
        assert sum(counts.values())==timing["paired_ticks"]==report["paired_frames"]
        print(f"Reproduced {counts[0]} exact Blender exposure pairs from the saved browser recordings.")


def check(output):
    if output.exists():
        raise FileExistsError(output)
    sample = HERE/"visible-cue-rehearsal/session"
    with TemporaryDirectory(dir=output.parent) as tmp, sync_playwright() as playwright:
        root=Path(tmp)
        files=[]
        for i,(start,stride) in enumerate(((0,1),(15,2)),1):
            source = root/f"virtual-{i}.y4m"
            simulated_camera(sample/f"camera-{i}.mp4", source,start,stride)
            files.append(record(playwright,source,root/"downloads",root/f"browser-{i}"))
            source.unlink()
        spec = dict(kind="synthetic-rehearsal", session_id="page3-virtual-camera-pair",
                    subjects=["dancer_001","dancer_002"], max_skew_ms=12,
                    cue_labels=["First lamp onset","Second lamp onset","Third lamp onset"],
                    cameras=[dict(id=name, media=file.name) for name,file in zip(("front","side"),files)])
        specfile=root/"input.json"
        specfile.write_text(json.dumps(spec))
        sheet=root/"worksheet"
        prepare(specfile,sheet)
        lights=[onsets(sheet/f"frames-{i}") for i in (1,2)]
        assert all(len(row)==3 for row in lights), lights
        ids=[frame_ids(sheet/f"frames-{i}") for i in (1,2)]
        browser=playwright.chromium.launch(executable_path=shutil.which("chromium"), downloads_path=root/"downloads",
                                          args=["--no-sandbox"])
        page=browser.new_page()
        page.goto((sheet/"index.html").as_uri())
        for i,row in enumerate(lights):
            panel=page.locator("#views section").nth(i)
            for cue,index in enumerate(row):
                seek(panel.locator("input"),index)
                expect(panel.locator(".frame-info")).to_contain_text(f"Frame {index} ·")
                panel.locator(".cues button").nth(cue).click()
        page.locator("#reviewer").fill("synthetic flash detector")
        marks=root/"marks.json"
        with page.expect_download() as result:
            page.locator("#download").click()
        result.value.save_as(marks)
        browser.close()
        bundle=root/"bundle"
        bundle.mkdir()
        timing=ingest(specfile,bundle/"session",marks)
        (bundle/"source-exposures.json").write_text(json.dumps(dict(source_rate_hz=50,
            source_media_sha256=[digest(sample/f"camera-{i}.mp4") for i in (1,2)],
            decoder="9-bit Blender frame ID in lower band, before virtual camera capture",
            frames_per_camera=dict(zip(("front","side"),ids))))+"\n")
        delta=Counter()
        for pair in timing["samples"]:
            if pair["other_frame"] is not None:
                delta[ids[1][pair["other_frame"]]-ids[0][pair["primary_frame"]]]+=1
        assert sum(delta.values())==timing["paired_ticks"]
        prepare(bundle/"session/session.json",bundle/"review",session=True)
        report=dict(origin=spec["kind"],browser="Chromium simulated camera, local Page 3",
                    recorder_script_sha256=digest(SITE/"3/record.js"), original_hashes=[digest(file) for file in files],
                    original_frames=list(map(len,ids)), marked_flash_frames=lights,
                    source_exposure_at_marks=[[row[i] for i in indices] for row,indices in zip(ids,lights)],
                    source_rate_hz=50, temporal_tolerance_ms=spec["max_skew_ms"],
                    independent_check_error_ms=1000*timing["independent_check_error_s"],
                    independent_check_pass=timing["independent_check_pass"],primary_frames=len(timing["samples"]),
                    paired_frames=timing["paired_ticks"], exact_source_exposure_pairs=delta[0],
                    source_exposure_difference_histogram=dict(sorted(delta.items())))
        (bundle/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
        bundle.rename(output)
        print(json.dumps(report, indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--verify",action="store_true",help="Recheck a saved run from its original browser recordings")
    args=parser.parse_args()
    (verify_saved if args.verify else check)(args.output.resolve())
