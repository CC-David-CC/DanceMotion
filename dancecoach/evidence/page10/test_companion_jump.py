"""Check exact companion-only JPEG evidence on the deployed review page."""
from pathlib import Path
import json
import shutil
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

here=Path(__file__).resolve().parent
folder=here/"corrected-phone-rehearsal"
review_file=folder/"dancecoach-answer-review.json"
review=json.loads(review_file.read_text())
pair=review["intervals"][1]["companion_view"]["first_complementary"]
with TemporaryDirectory(dir=Path.home()) as downloads, sync_playwright() as p:
    browser=p.chromium.launch(downloads_path=downloads,executable_path=shutil.which("chromium"),args=["--no-sandbox"])
    page=browser.new_page()
    page.goto("https://arpa.net.ai/dancecoach/10/review/")
    for field,path in [("reference",folder/"dancecoach-reference-times.json"),("timing",folder/"dancecoach-room-timing.json"),("teacher",review_file)]:
        page.locator("#"+field).set_input_files(path)
    panel=page.locator('.saved-phrase[data-interval="retry"]')
    jump=panel.get_by_role("button",name="Inspect wrist measured only in camera 2")
    jump.click()
    caption=panel.locator("p").first
    expect(caption).to_contain_text("only in camera 2")
    for camera,key in [(1,"primary_frame"),(2,"frame")]:
        frame=pair[key]
        canvas=panel.locator(f'canvas[aria-label="Camera {camera} frame {frame}"]')
        image=review["replay_media"]["images"][f"{camera}/{frame}"]
        assert canvas.evaluate("""async (canvas,data)=>{
          const bytes=Uint8Array.from(atob(data.split(',')[1]),c=>c.charCodeAt(0));
          const bitmap=await createImageBitmap(new Blob([bytes],{type:'image/jpeg'}));
          const copy=document.createElement('canvas');copy.width=bitmap.width;copy.height=bitmap.height;
          copy.getContext('2d').drawImage(bitmap,0,0);bitmap.close();
          return copy.toDataURL()===canvas.toDataURL();
        }""",image)
    panel.get_by_text("Review dancer identity in these two images").click()
    panel.get_by_label("Do both images show the intended dancer?").select_option("Same dancer")
    for camera,visibility in [(1,"Hidden"),(2,"Visible")]:
        panel.get_by_label(f"Camera {camera} · right wrist").select_option(visibility)
    with page.expect_download() as download:
        panel.get_by_role("button",name="Download pair review").click()
    judgment=json.loads(Path(download.value.path()).read_text())
    assert judgment["room_id"]==review["timing"]["room_id"] and judgment["turn_id"]==review["timing"]["turn_id"]
    assert judgment["interval"]=="retry" and judgment["intended_dancer"]=="Same dancer"
    assert [(s["camera"],s["frame"],s["wrist_visibility"]) for s in judgment["samples"]]==[(1,pair["primary_frame"],"Hidden"),(2,pair["frame"],"Visible")]
    assert abs(judgment["separation_upper_ms"]-(abs(pair["gap_ms"])+pair["error_ms"]))<.001
    panel.get_by_label("Select retry snapshot").fill("0")
    upload=panel.get_by_label("Open a saved retry pair review")
    upload.set_input_files(download.value.path())
    expect(panel.get_by_text("Loaded the saved judgment for frames 57 and 57.")).to_be_visible()
    expect(panel.get_by_label("Do both images show the intended dancer?")).to_have_value("Same dancer")
    for camera,visibility in [(1,"Hidden"),(2,"Visible")]:
        expect(panel.get_by_label(f"Camera {camera} · right wrist")).to_have_value(visibility)
        expect(panel.locator(f'canvas[aria-label="Camera {camera} frame 57"]')).to_be_visible()
    message=caption.inner_text()
    for altered in [dict(judgment,turn_id="another answer"),dict(judgment,separation_upper_ms=0)]:
        upload.set_input_files(dict(name="different.json",mimeType="application/json",buffer=json.dumps(altered).encode()))
        expect(panel.get_by_text("Could not match this review to the cited images and timing.")).to_be_visible()
        expect(panel.get_by_label("Do both images show the intended dancer?")).to_have_value("")
    pair["frame"]+=1
    page.locator("#teacher").set_input_files(dict(name="mismatched.json",mimeType="application/json",buffer=json.dumps(review).encode()))
    expect(jump).to_have_count(0)
    expect(panel.get_by_role("button",name="Inspect retry peak")).to_be_visible()
    # Move the companion timing outside the allowed window while preserving both stored JPEGs.
    timing=json.loads((folder/"dancecoach-room-timing.json").read_text())
    row=next(row for row in timing["observations"][1] if row["frame"]==judgment["samples"][1]["frame"])
    row["clock_error_ms"]=251
    page.locator("#timing").set_input_files(dict(name="over-bound.json",mimeType="application/json",buffer=json.dumps(timing).encode()))
    scrub=panel.get_by_label("Select retry snapshot")
    frames=review["replay_media"]["intervals"]["retry"]["frames"]
    index=next(i for i,f in enumerate(frames) if f["frame"]==pair["primary_frame"])
    scrub.fill(str(index))
    expect(panel.locator(f'canvas[aria-label="Camera 2 frame {row["frame"]}"]')).to_be_visible()
    expect(panel.get_by_text("Review dancer identity in these two images")).to_be_hidden()
    result=dict(saved_judgment_reopened=True,wrong_turn_and_bound_rejected=True,over_bound_pair_review_withheld=True,source="Corrected two-camera synthetic rehearsal exports",caption=message,matched_both_jpegs=True,
                mismatched_pair_withheld=True,scripted_reviewer_judgment=judgment)
    (here/"companion-jump-browser.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
