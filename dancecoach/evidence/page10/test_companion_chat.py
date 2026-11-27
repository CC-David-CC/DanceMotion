"""Ask a model about companion coverage and resolve a short follow-up to both views."""
import json
from pathlib import Path
import shutil

from playwright.sync_api import expect, sync_playwright

with sync_playwright() as p:
    b=p.chromium.launch(executable_path=shutil.which("chromium"),args=["--no-sandbox"])
    page=b.new_page()
    page.goto("https://arpa.net.ai/dancecoach/10/review/")
    page.locator("#example").click()
    evidence=[]
    for i,q in enumerate(["When the primary camera couldn't measure the wrist on the retry, what did camera 2 see in the first such pair?",
                          "Show me that frame. How far apart in time were those two camera samples?"]):
        page.locator("#example-chat textarea").fill(q)
        page.locator("#example-chat form button").click()
        article=page.locator("#example-answers article").nth(i)
        button=article.get_by_role("button",name="Inspect retry · camera 1 frame 84 and camera 2 frame 84",exact=True)
        button.click(timeout=30000)
        panel=page.locator('.saved-phrase[data-interval="retry"]')
        for cam in (1,2):
            expect(panel.locator(f'canvas[aria-label="Camera {cam} frame 84"]')).to_be_visible()
        evidence.append(dict(question=q,answer=article.locator("p").inner_text(),citation=button.inner_text()))
    print(evidence)
    assert all("frame 83" not in e["answer"].lower() for e in evidence)
    assert "below" in evidence[0]["answer"]
    assert "12" in evidence[1]["answer"] and "16" in evidence[1]["answer"]
    Path(__file__).with_name("companion-chat-browser.json").write_text(json.dumps(evidence,indent=2)+"\n")
