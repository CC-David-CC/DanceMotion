"""Hold one upload open while the reviewer's preview freezes."""
import json
from pathlib import Path
import shutil

from playwright.sync_api import expect, sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=shutil.which("chromium"),
        args=["--no-sandbox","--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream"])
    laptop = browser.new_page()
    laptop.goto("https://arpa.net.ai/dancecoach/9/live/")
    laptop.locator("#create").click()
    expect(laptop.locator("#views a")).to_have_count(2)
    try:
        phone = browser.new_page()
        phone.goto(laptop.locator("#views a").first.get_attribute("href"))
        phone.evaluate("""() => {
          const send=window.fetch.bind(window);
          window.fetch=async(url,opts)=>{
            if(window.hold && opts?.method==='PUT'){
              window.hold=false;document.querySelector('video').pause();
              await new Promise(resolve=>window.releaseUpload=resolve);
            }
            return send(url,opts);
          };
        }""")
        phone.locator("#start").click()
        phone.get_by_text("Mark reference intervals",exact=True).click()
        mark, cue = phone.locator("#mark-reference"), phone.locator("#mark-cue")
        expect(mark).to_be_enabled()
        phone.evaluate("window.hold=true")
        expect(mark).to_be_disabled(timeout=6000)
        expect(cue).to_be_disabled()
        assert phone.evaluate("typeof releaseUpload==='function'")
        expect(mark).to_have_text("Mark original start")
        phone.evaluate("async()=>{await document.querySelector('video').play();releaseUpload()}")
        expect(mark).to_be_enabled()
        cue.click()
        mark.click()
        expect(mark).to_have_text("Mark original end")
        for _ in range(3):
            mark.click()
        phone.evaluate("""() => {
            const create=URL.createObjectURL.bind(URL);
            URL.createObjectURL=blob=>{window.exportText=blob.text();return create(blob)};
        }""")
        with phone.expect_download() as download:
            phone.locator("#save-reference").click()
        assert download.value.suggested_filename=="dancecoach-reference-times.json"
        reference=json.loads(phone.evaluate("window.exportText"))
        ages=[entry["sample_age_at_tap_ms"] for entry in reference["marks"]]
        ages.append(reference["phrases"]["original"]["cue_mark"]["sample_age_at_tap_ms"])
        assert len(ages)==5 and all(0<=age<=1500 for age in ages)
        phone.locator("#stop").click()
    finally:
        laptop.locator("#close").click()
        expect(laptop.locator("#views a")).to_have_count(0)
    result=dict(source="Virtual camera in deployed Chromium room, paused preview and pending upload",
                cue_and_boundary_disabled=True, original_start_preserved=True, fresh_frame_restored_marking=True, downloaded_sample_ages_ms=ages)
    Path(__file__).with_name("reference-upload-stall-browser.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
