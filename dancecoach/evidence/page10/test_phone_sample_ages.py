"""Inspect imported phone measurements in scored, unscored and historical rehearsals."""
import json
from pathlib import Path
import shutil

from playwright.sync_api import expect, sync_playwright

here=Path(__file__).resolve().parent
timing,reference,*_=json.loads((here.parents[1]/"site/10/review/simulated-raise.json").read_text())

def upload(page, field, data):
    page.locator("#"+field).set_input_files(dict(name=field+".json",mimeType="application/json",
                                                  buffer=json.dumps(data).encode()))

with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=shutil.which("chromium"),args=["--no-sandbox"])
    page=browser.new_page()
    page.goto("https://arpa.net.ai/dancecoach/10/review/")
    upload(page,"timing",timing)
    upload(page,"reference",reference)
    summary=page.get_by_text("Phone preview age at reviewer taps",exact=True)
    summary.click()
    expect(page.get_by_text("Original · cue unmarked · start unavailable · end unavailable",exact=True)).to_be_visible()
    for mark,age in zip(reference["marks"],[0,100,75,1499],strict=True):
        mark["sample_age_at_tap_ms"]=age
    reference["phrases"]["original"]["cue_mark"]=dict(room_ms=reference["marks"][0]["room_ms"],sample_age_at_tap_ms=21)
    end=reference["marks"][1]
    first=dict(end,room_ms=end["room_ms"]-3000)
    middle=dict(end,room_ms=end["room_ms"]-200)
    reference["boundary_revisions"]=[dict(previous=first,replacement=middle),dict(previous=middle,replacement=end)]
    upload(page,"reference",reference)
    summary.click()
    expect(page.get_by_text("Reviewer replaced original end at",exact=False)).to_have_count(2)
    comparison=page.get_by_text("Same cited frames scored against first taps",exact=False)
    expect(comparison).to_contain_text("below the 70% criterion")
    expect(comparison).to_contain_text("93.32% (met the 70% criterion)")
    scored_comparison=comparison.inner_text()
    expected=["Original · cue 21 ms · start 0 ms · end 100 ms","Retry · cue unmarked · start 75 ms · end 1499 ms"]
    for line in expected:
        expect(page.get_by_text(line,exact=True)).to_be_visible()
    timing["phrase_questions"]=[]
    upload(page,"timing",timing)
    expect(page.get_by_text("No scored questions used this camera.")).to_be_visible()
    summary.click()
    for line in expected:
        expect(page.get_by_text(line,exact=True)).to_be_visible()
    result=dict(source="Simulated rehearsal exports with test tap ages in deployed Chromium review",
                scored=expected,unscored=expected,historical_ages_unavailable=True,correction_displayed=True, same_citation_comparison=scored_comparison)
    (here/"phone-sample-ages-browser.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
