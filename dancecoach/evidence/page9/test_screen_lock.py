"""Exercise phone wake-lock lifecycle independently of the headless OS power policy."""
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
        phone = browser.new_page(viewport={"width":360,"height":640}, is_mobile=True)
        phone.add_init_script("""window.locks=[];window.deny=false;
        Object.defineProperty(navigator,'wakeLock',{value:{request:async()=>{
          if(window.deny)throw new Error('unavailable');
          const lock=new EventTarget();
          lock.release=async()=>{lock.released=true;lock.dispatchEvent(new Event('release'))};
          window.locks.push(lock);return lock;
        }}});""")
        phone.goto(laptop.locator("#views a").first.get_attribute("href"))
        start, stop = phone.locator("#start"), phone.locator("#stop")
        hint = phone.locator("#screen-status")
        label = laptop.locator("#views > section > p:first-of-type").first
        start.click()
        expect(hint).to_contain_text("Keeping the screen awake")
        expect(label).to_contain_text("Frame ")
        phone.evaluate("window.locks[0].release()")
        expect(hint).to_contain_text("Screen can sleep")
        phone.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        expect(hint).to_contain_text("Keeping the screen awake")
        stop.click()
        expect(hint).to_have_text("")
        assert phone.evaluate("locks.length===2 && locks.every(lock=>lock.released)")
        expect(label).to_contain_text("no new snapshot", timeout=10000)
        phone.evaluate("window.deny=true")
        start.click()
        expect(hint).to_contain_text("Keep this phone unlocked")
        expect(label).to_contain_text("Frame ",timeout=10000)
        stop.click()
    finally:
        laptop.locator("#close").click()
        expect(laptop.locator("#views a")).to_have_count(0)
    result=dict(source="Deployed page, Chromium virtual camera and simulated wake-lock API",
                acquired=True,reacquired_on_visible=True,released_on_stop=True,
                laptop_flagged_stale=True,sharing_resumed_with_lock_denied=True)
    Path(__file__).with_name("screen-lock-browser.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
