"""Exercise offline cue marking and review in Chromium on two synthetic camera recordings."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageStat
from playwright.sync_api import expect, sync_playwright

from frame_review import prepare
from import_session import digest, ingest


HERE=Path(__file__).resolve().parent


def camera_sample(source, output, intervals, uneven):
    visible="+".join(f"between(n,{lo},{hi})" for lo,hi in intervals)
    filters=f"drawbox=x=8:y=8:w=42:h=42:color=white:t=fill:enable='{visible}'"
    if uneven:
        # Keep every camera frame. Move selected PTS by 4 ms and use a nonzero media origin.
        filters+=",settb=1/1000,setpts='PTS+2000+4*eq(mod(N,7),4)'"
    subprocess.run(["ffmpeg","-v","error","-copyts","-i",str(source),"-vf",filters,"-an","-c:v","libx264","-crf","15",
                    "-pix_fmt","yuv420p","-enc_time_base","1/1000","-fps_mode","passthrough","-video_track_timescale","1000",
                    str(output)],check=True)


def onsets(directory):
    lit=[]
    for path in sorted(directory.glob("*.jpg")):
        with Image.open(path) as image:
            lit.append(min(ImageStat.Stat(image.crop((14,14,44,44))).mean)>245)
    return [i for i,value in enumerate(lit) if value and not (i and lit[i-1])]


def seek(slider,frame):
    slider.evaluate("(el,idx)=>{el.value=idx;el.dispatchEvent(new Event('input',{bubbles:true}));}",frame)


def check(destination):
    if destination.exists():
        raise FileExistsError(destination)
    inputs=HERE/"synthetic-wave-raise"
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp, sync_playwright() as playwright:
        root=Path(tmp).resolve()
        bundle=root/"bundle"
        bundle.mkdir(mode=0o700)
        for number,name,intervals in [(1,"front",[(25,29),(255,259),(495,499)]),(2,"side",[(5,7),(120,122),(240,242)])]:
            camera_sample(inputs/f"camera-{number}.mp4",root/f"{name}.mp4",intervals,number==2)
        spec=dict(kind="synthetic-rehearsal",session_id="three-visible-cues",max_skew_ms=12,
                  subjects=["dancer_001","dancer_002"],cue_labels=["First lamp onset","Second lamp onset","Third lamp onset"],
                  cameras=[dict(id="front",media="front.mp4"),dict(id="side",media="side.mp4")])
        specfile=root/"input.json"
        specfile.write_text(json.dumps(spec,indent=2)+"\n")
        worksheet=root/"worksheet"
        prepare(specfile,worksheet)
        observed=[onsets(worksheet/f"frames-{c}") for c in (1,2)]
        assert observed==[[25,255,495],[5,120,240]]
        browser=playwright.chromium.launch(executable_path=shutil.which("chromium"),downloads_path=root/"downloads",args=["--no-sandbox"])
        page=browser.new_page(viewport={"width":1024,"height":768})
        external=[]
        page.on("request",lambda request:external.append(request.url) if request.url.startswith(("http:","https:")) else None)
        page.goto((worksheet/"index.html").as_uri())
        expect(page.locator("#download")).to_be_disabled()
        for i,frames in enumerate(observed):
            panel=page.locator("#views section").nth(i)
            for cue,index in enumerate(frames):
                seek(panel.locator("input"),index-1)
                expect(panel.locator(".frame-info")).to_contain_text(f"Frame {index-1} ·")
                panel.locator(".forward").click()
                expect(panel.locator("img")).to_have_attribute("alt",f"{spec['cameras'][i]['id']} frame {index}")
                panel.locator(".cues button").nth(cue).click()
        page.locator("#reviewer").fill("automated synthetic fixture")
        with page.expect_download() as result:
            page.locator("#download").click()
        export=root/"marks.json"
        result.value.save_as(export)
        session=bundle/"session"
        timing=ingest(specfile,session,export)
        record=json.loads((session/"session.json").read_text())
        assert record["cue_review"]["sha256"]==digest(export)
        assert timing["paired_ticks"]==236 and timing["independent_check_pass"]
        camera=record["cameras"][1]
        assert camera["pts"][0]==2000 and set(b-a for a,b in zip(camera["pts"],camera["pts"][1:]))=={36,40,44}
        for cam in record["cameras"]:
            assert digest(session/cam["file"])==digest(root/(cam["id"]+".mp4"))
        prepare(session/"session.json",bundle/"review",session=True)
        page.goto((bundle/"review/index.html").as_uri())
        expect(page.locator("#mode")).to_have_value("paired")
        page.locator("#next").click()
        expect(page.locator(".frame-info").nth(0)).to_contain_text("Frame 27 ·")
        page.locator("#mode").select_option("all")
        page.locator("#prev").click()
        expect(page.locator("#clock")).to_contain_text("single view")
        expect(page.locator("figure img").nth(1)).to_be_hidden()
        page.locator("#next").click()
        expect(page.locator("figure img").nth(1)).to_be_visible()
        expect(page.locator("#clock")).to_contain_text("paired")
        page.locator("#mode").select_option("paired")
        page.locator("#play").click()
        page.wait_for_function("Number(document.getElementById('position').value)>6")
        page.locator("#play").click()
        page.set_viewport_size({"width":390,"height":844})
        assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
        browser.close()
        assert not external
        # A real independent-cue disagreement preserves the originals and withholds pair assignments.
        marks=json.loads(export.read_text())
        marks["cameras"][1]["cue_frames"][1]+=2
        marks["cameras"][1]["cue_pts"][1]=str(camera["pts"][122])
        bad=root/"bad.json"
        bad.write_text(json.dumps(marks))
        failed=ingest(specfile,root/"bad-cue-session",bad)
        assert not failed["independent_check_pass"] and failed["paired_ticks"]==0
        for field,changed in [("sha256","0"*64),("cue_pts",["0","0","0"])]:
            bad_marks=json.loads(export.read_text())
            bad_marks["cameras"][1][field]=changed
            bad.write_text(json.dumps(bad_marks))
            try:
                ingest(specfile,root/"rejected",bad)
            except ValueError:
                assert not (root/"rejected").exists()
            else:
                raise AssertionError("Mismatched cue provenance was accepted")
        verification=dict(origin=spec["kind"],synthetic_input_hashes=[digest(inputs/f"camera-{i}.mp4") for i in (1,2)],
                          cue_frames_detected_from_visible_lights=observed,browser_export_sha256=digest(export),
                          second_camera_origin_seconds=2.0,second_camera_frame_intervals_ms=[36,40,44],
                          independent_cue_error_s=timing["independent_check_error_s"],qualified_pairs=timing["paired_ticks"],
                          primary_only=len(timing["samples"])-timing["paired_ticks"],wrong_cue_error_s=failed["independent_check_error_s"],
                          wrong_cue_pairs=failed["paired_ticks"],rejected_edits=["camera hash","original timestamp"],
                          browser=["marked both cameras","downloaded marks","paired playback","unpaired image hidden","390 px layout"],
                          external_requests=external)
        (bundle/"verification.json").write_text(json.dumps(verification,indent=2)+"\n")
        bundle.rename(destination)
        print(verification)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    check(parser.parse_args().output.resolve())
