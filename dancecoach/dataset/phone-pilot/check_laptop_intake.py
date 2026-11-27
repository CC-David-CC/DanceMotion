"""Drive the laptop workflow with two original Page 3 virtual-camera recordings."""
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from import_session import digest
from verify_action_review import verify


HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "browser-camera-rehearsal"
SOURCE = FIXTURE / "session"
ORIGINAL = json.loads((SOURCE / "session.json").read_text())


@contextmanager
def laptop(folder):
    proc = subprocess.Popen(["uv","run","--offline","--script",str(HERE/"laptop_intake.py"),str(folder),"--no-browser"],
                            stdout=subprocess.PIPE,text=True)
    try:
        url = proc.stdout.readline().strip()
        if not url.startswith("http://127.0.0.1:"):
            raise RuntimeError("Laptop workspace did not start")
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=6)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def mark(page, camera, cue, frame):
    panel = page.locator("#views section").nth(camera)
    panel.locator("input[type=range]").evaluate("(s,n)=>{s.value=n;s.dispatchEvent(new Event('input'))}",frame)
    expect(panel.locator(".frame-info")).to_contain_text(f"Frame {frame} ·")
    panel.locator(".cues button").nth(cue).click()


def run():
    errors,external=[],[]
    with TemporaryDirectory(dir=HERE) as temp, sync_playwright() as pw:
        work=Path(temp)/"paired-take"
        browser=pw.chromium.launch(executable_path=shutil.which("chromium"),args=["--no-sandbox"],downloads_path=Path(temp)/"downloads")
        page=browser.new_page(viewport={"width":1100,"height":800})
        page.on("pageerror",lambda error:errors.append(str(error)))
        page.on("request",lambda req:external.append(urlsplit(req.url).hostname) if urlsplit(req.url).hostname not in (None,"127.0.0.1") else None)
        originals=[SOURCE / cam["file"] for cam in ORIGINAL["cameras"]]
        with laptop(work) as url:
            page.goto(url)
            page.locator("[name=kind]").select_option("synthetic-rehearsal")
            page.locator("[name=session_id]").fill("two-phone-laptop-rehearsal")
            page.locator("[name=dancer_aliases]").fill("dancer_001, dancer_002")
            for i in (1,2):
                page.locator(f"[name=camera{i}]").set_input_files(originals[0])
            page.get_by_role("button",name="Prepare cue worksheet").click()
            expect(page.locator("#state")).to_contain_text("same recording")
            assert not (work/"intake").exists()
            page.locator("[name=camera2]").set_input_files(originals[1])
            page.get_by_role("button",name="Prepare cue worksheet").click()
            expect(page.locator("#heading")).to_have_text("Mark the three shared cues",timeout=30000)
            expect(page.locator("#views h2").first).to_contain_text("Front")
            for i,cam in enumerate(ORIGINAL["cameras"]):
                for j,frame in enumerate(cam["cue_frames"]):
                    mark(page,i,j,frame + (2 if i==1 and j==1 else 0))
            page.locator("#reviewer").fill("synthetic-cue-reviewer")
            page.locator("#align").click()
            expect(page.locator("#pair-summary")).to_contain_text("0 of 471",timeout=30000)
            failed=page.url.split("/")[-2]
            page.locator("#other-page").click()
            expect(page.locator("#reviewer")).to_have_value("synthetic-cue-reviewer")
            expect(page.locator(".frame-info").last).to_contain_text(f"Frame {ORIGINAL['cameras'][1]['cue_frames'][1]+2} ·")
            mark(page,1,1,ORIGINAL["cameras"][1]["cue_frames"][1])
            page.locator("#align").click()
            expect(page.locator("#pair-summary")).to_contain_text("236 of 471",timeout=30000)
            identity=page.url.split("/")[-2]
            assert identity!=failed
            destination=work/"alignments"/identity
            record=json.loads((destination/"session/session.json").read_text())
            assert record["timing"]==ORIGINAL["timing"]
            for actual,original in zip(record["cameras"],ORIGINAL["cameras"],strict=True):
                assert digest(destination/"session"/actual["file"])==original["sha256"]==actual["sha256"]
                assert actual["pts"]==original["pts"]
            page.locator("#annotation-link").click()
            expect(page.locator("#mode")).to_have_value("all")
            page.locator("#next").click()
            expect(page.locator("#clock")).to_contain_text("single view")
            page.locator("#mark-first").click()
            page.locator("#mark-last").click()
            page.locator("#annotator").fill("scripted reviewer")
            for field,val in (("role","fixture"),("action","unclear"),("extent","unclear"),("confidence","unjudgeable"),
                              ("subject","__unidentified"),("side","unclear")):
                page.locator("#"+field).select_option(val)
            page.locator("#visibility select").first.select_option("unclear")
            expect(page.locator("#visibility select").last).to_have_value("unavailable")
            page.locator("#observation").fill("Synthetic test of an interval with only the primary exposure.")
            page.locator("#add-label").click()
            for _ in range(2):
                with page.expect_response(lambda r:r.url.endswith("/review") and r.request.method=="POST") as saved:
                    page.locator("#store-review").click()
                assert saved.value.ok
                expect(page.locator("#label-status")).to_contain_text("Verified and saved 1")
            stored,=(destination/"verified-reviews").glob("*.json")
            result=verify(destination/"session/session.json",stored)
            assert result["sha256"]==stored.stem and result["role"]=="fixture"
        with laptop(work) as url:
            page.goto(url)
            expect(page.get_by_role("link",name="Replay",exact=True)).to_have_count(2)
            expect(page.locator("main")).to_contain_text("1 saved review version(s)")
            page.get_by_role("link",name="Replay",exact=True).last.click()
            expect(page.locator("#pair-summary")).to_contain_text("236 of 471")
            page.set_viewport_size({"width":390,"height":844})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors and not external
        browser.close()
    report=dict(origin="Two original WebM files recorded by Page 3 virtual cameras. Scripted review.",
                camera_sha256=[c["sha256"] for c in ORIGINAL["cameras"]],matching_original_timestamp_vectors=True,
                rejected_duplicate_camera=True,failed_middle_cue_pairs=0,corrected_pairs=236,primary_only=235,
                annotated_primary_frame=ORIGINAL["timing"]["samples"][1]["primary_frame"],
                verified_review_role=result["role"],versions_after_repeated_save=1,reopened_alignment_versions=2,
                recovered_after_restart=True,external_http_requests=0)
    (FIXTURE/"laptop-intake-verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    run()
