"""Restore consented reviewer marks, keep slots isolated and exercise forgetting."""
from pathlib import Path
import json
import shutil

from playwright.sync_api import expect, sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=shutil.which("chromium"),args=["--no-sandbox","--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream"])
    laptop=browser.new_page()
    laptop.goto("https://arpa.net.ai/dancecoach/9/live/")
    laptop.locator("#create").click()
    links=laptop.locator("#views a")
    expect(links).to_have_count(2)
    try:
        phone=browser.new_page()
        urls=[a.get_attribute("href") for a in links.all()]
        phone.goto(urls[0])
        details=phone.get_by_text("Mark reference intervals",exact=True)
        mark=phone.locator("#mark-reference")
        details.click()
        phone.locator("#retain-reference").check()
        phone.locator("#start").click()
        phone.locator("#reference-dancer").fill("Fixture A")
        phone.locator("#reference-cue").fill("First bell")
        phone.locator("#mark-cue").click()
        mark.click()
        mark.click()
        phone.locator("#retap-reference").click()
        phone.reload()
        details.click()
        expect(mark).to_have_text("Mark retry start")
        expect(mark).to_be_disabled()
        phone.goto(urls[1])
        expect(phone.locator("h1")).to_have_text("Camera 2")
        details.click()
        expect(mark).to_have_text("Mark original start")
        expect(phone.locator("#retain-reference")).not_to_be_checked()
        phone.goto(urls[0])
        expect(phone.locator("h1")).to_have_text("Camera 1")
        details.click()
        expect(mark).to_have_text("Mark retry start")
        phone.locator("#start").click()
        phone.locator("#reference-dancer").fill("Fixture A")
        mark.click()
        mark.click()
        phone.evaluate("""() => {const f=URL.createObjectURL.bind(URL);URL.createObjectURL=b=>{window.out=b.text();return f(b)}}""")
        with phone.expect_download():
            phone.locator("#save-reference").click()
        record=json.loads(phone.evaluate("out"))
        assert record["phrases"]["original"]["cue"]=="First bell"
        assert record["phrases"]["original"]["cue_mark"]["room_ms"]<=record["marks"][0]["room_ms"]
        correction,=record["boundary_revisions"]
        assert correction["previous"]["boundary"]=="original end"
        assert correction["previous"]["room_ms"]<correction["replacement"]["room_ms"]
        assert correction["replacement"]==record["marks"][1]
        times=[m["room_ms"] for m in record["marks"]]
        assert len(times)==4 and all(a<b for a,b in zip(times,times[1:]))
        phone.locator("#retain-reference").uncheck()
        phone.reload()
        details.click()
        expect(mark).to_have_text("Mark original start")
    finally:
        laptop.locator("#close").click()
    evidence=dict(fixture="Deployed virtual camera, same browser tab",original_restored=True,
        other_slot_isolated=True,downloaded_boundaries=4,cue_preserved=True,retapped_original_end_preserved=True,forget_verified=True)
    Path(__file__).with_name("reference-reload-browser.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print(evidence)
