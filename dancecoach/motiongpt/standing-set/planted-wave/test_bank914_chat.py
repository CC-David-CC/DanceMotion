import json
from pathlib import Path
import shutil

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=shutil.which("chromium"), args=["--no-sandbox"])
    page = browser.new_page()
    page.goto("https://arpa.net.ai/dancecoach/6/", wait_until="domcontentloaded")
    answers = []
    for i, question in enumerate(("How many waves did the cameras report on seed 914, and how many did the simulator measure?", "Show me the second camera-reported wave.")):
        page.locator("#question").fill(question)
        page.locator("form button").click()
        article = page.locator("#history article").nth(i)
        article.wait_for(timeout=60000)
        answers.append(dict(question=question, answer=article.locator("p").inner_text(),
                            citations=article.locator("a").evaluate_all("els => els.map(el => el.getAttribute('href'))")))
    print(answers, flush=True)
    link = article.locator('a[href="bank914-wrist-overlay.mp4#t=1.74,3.9"]')
    link.click(timeout=5000)
    video = article.locator("video").last
    video.evaluate("v => v.readyState >= 2 && !v.seeking ? true : new Promise(resolve => v.addEventListener('seeked', resolve, {once:true}))")
    seek = video.evaluate("v=>v.currentTime")
    assert abs(seek - 1.74) < .04
    evidence = dict(answers=answers, seek_s=seek)
    Path(__file__).with_name("bank914-chat-browser.json").write_text(json.dumps(evidence, indent=2)+"\n")
    print(evidence)
