"""Verify late-camera citation matching during real review-file import using a scripted receipt."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from playwright.sync_api import expect,sync_playwright

here=Path(__file__).resolve().parent
timing,_,teacher=json.loads((here.parents[1]/'site/10/review/simulated-raise.json').read_text())
frames=teacher['replay_media']['intervals']['original']['frames']
paired=[f for f in frames if f.get('companion')]
for f in paired:f['companion']['after_end_ms']=0
row=paired[-1]
o=row['companion']
o['after_end_ms']=398.75
event=next(e for e in teacher['intervals'] if e['id']=='original')
event['companion_receipt']=dict(camera=o['camera'],timed_pairs=len(paired),paired_samples=len(paired),
    after_mark=1,primary_frame=row['frame'],companion_frame=o['frame'],received_after_mark_ms=398.8,
    sampling_offset_ms=o['gap_ms'])
with TemporaryDirectory(dir=Path.home()) as tmp,sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    page=b.new_page()
    tp,rp=(Path(tmp)/k for k in ('timing.json','review.json'))
    def load():
        tp.write_text(json.dumps(timing));rp.write_text(json.dumps(teacher))
        page.goto('https://arpa.net.ai/dancecoach/10/review/')
        page.locator('#timing').set_input_files(tp)
        page.locator('#teacher').set_input_files(rp)
    load()
    section=page.locator('section[data-interval=original]')
    inspect=section.get_by_role('button',name='Inspect late arrival')
    inspect.click()
    expect(section.get_by_label(f"Camera 1 frame {row['frame']}",exact=True)).to_be_visible()
    expect(section.get_by_label(f"Camera 2 frame {o['frame']}",exact=True)).to_be_visible()
    expect(section).to_contain_text('companion received 399 ms after the end mark')
    next(r for r in timing['observations'][1] if r['frame']==o['frame'])['draw_ms']+=100
    load()
    expect(section).to_contain_text('could not confirm the late-arrival citation')
    expect(inspect).to_have_count(0)
    (here/'saved-late-companion.json').write_text(json.dumps(dict(
        fixture='Archived rehearsal file import with scripted companion receipt',
        primary=row['frame'],companion=o['frame'],after_end_ms=o['after_end_ms'],
        mismatched_camera_time_withheld=True),indent=2)+'\n')
