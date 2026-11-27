"""Exercise the public results entry and two portrait sender pages in Chromium."""
import json
import shutil
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=shutil.which("chromium"),
                                args=["--no-sandbox", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"])
    laptop = browser.new_page()
    laptop.goto("https://arpa.net.ai/dancecoach/10/")
    laptop.get_by_role("link", name="Open rehearsal results or try a recorded example").click()
    laptop.locator("#example").click()
    expect(laptop.locator("#example-note")).to_be_visible()
    laptop.goto("https://arpa.net.ai/dancecoach/9/live/")
    laptop.locator("#create").click()
    expect(laptop.locator("#views a")).to_have_count(2)
    senders = []
    try:
        for slot, link in enumerate(laptop.locator("#views a").all(), 1):
            phone = browser.new_page(viewport={"width":360, "height":640}, is_mobile=True, has_touch=True)
            phone.goto(link.get_attribute("href"))
            expect(phone.locator("h1")).to_have_text(f"Camera {slot}")
            start = phone.locator("#start")
            expect(start).to_be_in_viewport(ratio=1)
            assert phone.evaluate("document.documentElement.scrollWidth") == 360
            start.tap()
            expect(phone.locator("#stop")).to_be_enabled()
            senders.append(dict(slot=slot, start_fully_visible=True))
        frames = laptop.locator("#views > section > p:first-of-type")
        for label in frames.all():
            expect(label).to_contain_text("Frame ", timeout=20000)
        expect(frames).to_have_count(2)
    finally:
        laptop.locator("#close").click()
        expect(laptop.locator("#views a")).to_have_count(0)
    report = dict(source="Chromium virtual cameras, emulated 360 × 640 portrait viewport",
                  results_example_opened=True, senders=senders, camera_slots_received=2, room_closed=True)
    Path(__file__).with_name("phone-entry-browser.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)
