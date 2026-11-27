"""Exercise the five local replay choices, peak seeks and loop boundary in Chromium."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from playwright.sync_api import expect, sync_playwright


def verify(folder):
    records=json.loads((folder/"replays.json").read_text())["actions"]
    report={}
    errors=[]
    requests=[]
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(executable_path=shutil.which("chromium"),args=["--no-sandbox"])
        page=browser.new_page()
        page.on("pageerror",lambda error:errors.append(str(error)))
        page.on("request",lambda request:requests.append(request.url) if request.url.startswith(("https:","http:")) else None)
        page.goto((folder/"index.html").as_uri())
        video=page.locator("#movie")
        for action,record in records.items():
            blob=folder/record["file"]
            assert hashlib.sha256(blob.read_bytes()).hexdigest()==record["sha256"]
            page.locator("#choice").select_option(action)
            expect(video).to_have_attribute("src",record["file"])
            page.wait_for_function("movie.readyState>=2 && movie.videoWidth===1152")
            data=page.evaluate("JSON.parse(document.querySelector('#records').textContent)")[action]
            expect(page.locator("#prompt")).to_contain_text(data["prompt"])
            expect(page.locator("#rows tr")).to_have_count(3)
            duration=video.evaluate("v=>v.duration")
            assert abs(duration-511/50)<.001
            checked=[]
            for i,rig in enumerate(data["rigs"]):
                if "time_s" in rig:
                    page.locator("#rows button").nth(i).click()
                    page.wait_for_function("t=>!movie.seeking && Math.abs(movie.currentTime-t)<.002",arg=rig["time_s"])
                    checked.append(rig["time_s"])
            report[action]=dict(duration_s=duration,peak_seeks_s=checked)
        video.evaluate("v=>{v.currentTime=v.duration-.12;return v.play()}")
        page.wait_for_function("!movie.paused && movie.currentTime<.5")
        page.locator("#loop").uncheck()
        assert not video.evaluate("v=>v.loop")
        video.evaluate("v=>{v.currentTime=v.duration-.12;return v.play()}")
        page.wait_for_function("movie.ended")
        for image in ("crown-comparison.png","wrist-camera-pair.png"):
            link=page.locator('a[href="'+image+'"]')
            assert (folder/link.get_attribute("href")).is_file()
            link.click()
            assert page.locator("img").evaluate("img=>img.naturalWidth")>0
            page.go_back()
        page.set_viewport_size({"width":390,"height":844})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        browser.close()
    assert not errors and not requests
    result=dict(actions=report,loop_wrap=True,loop_disabled_ended=True,phone_width_px=390,offline=True)
    (folder/"browser-check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    verify(parser.parse_args().folder.resolve())
