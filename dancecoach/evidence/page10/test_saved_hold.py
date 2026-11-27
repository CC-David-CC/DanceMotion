"""Exercise the deployed saved-review player with scripted heights and archived camera images."""
import json
import shutil
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    page=browser.new_page()
    page.goto('https://arpa.net.ai/dancecoach/10/review/')
    page.evaluate("""async ()=>{
      const [timing,,teacher]=await (await fetch('./simulated-raise.json')).json();
      const {showSavedReplay}=await import('./replay.js');
      const rows=timing.observations[0];
      const e=teacher.intervals[0],frames=teacher.replay_media.intervals.original.frames;
      e.wrist_samples=frames.map((f,i)=>{
        f.wrist_measured=true;
        return {seq:f.frame,timeBasis:'phone sampling',draw_ms:rows.find(r=>r.frame===f.frame).draw_ms,
          cameraSource:1,imageOrientation:0,level:i>=1 && i<=3?.5:0};
      });
      const parent=document.createElement('section');parent.id='tested';document.body.append(parent);
      window.displayHold=(mode)=>{
        parent.replaceChildren();
        const review=structuredClone(teacher);
        if(mode==='text')delete review.replay_media;
        if(mode==='mismatch')review.intervals[0].wrist_samples[1].draw_ms++;
        showSavedReplay(parent,review,timing.phrase_questions[0],rows);
      };
      displayHold('images');
    }""")
    root=page.locator('#tested')
    expect(root).to_contain_text('frames 7–9')
    root.get_by_role('button',name='Replay original sampled hold').click()
    expect(root.locator('canvas[aria-label="Camera 1 frame 9"]').first).to_be_visible()
    page.wait_for_timeout(350)
    expect(root.locator('canvas[aria-label="Camera 1 frame 9"]').first).to_be_visible()
    page.evaluate("displayHold('text')")
    expect(root).to_contain_text('minimum 0.500 projected arm lengths')
    expect(root.locator('button')).to_have_count(0)
    page.evaluate("displayHold('mismatch')")
    expect(root).not_to_contain_text('Sampled wrist hold, frames')
    Path(__file__).with_name('saved-hold.json').write_text(json.dumps(dict(
        fixture='Archived review and JPEGs with scripted wrist heights',frames=[7,8,9],
        minimum_projected_arm_lengths=.5,stopped_on_last_sample=True,works_without_media=True,
        mismatched_draw_time_withheld=True),indent=2)+'\n')
