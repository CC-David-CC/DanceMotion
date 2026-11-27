"""Exercise an offline review, an uncertain single-view interval, and a later correction."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from verify_action_review import verify


HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "browser-camera-rehearsal"
SESSION = FIXTURE / "session/session.json"
REVIEW = FIXTURE / "review"


def run():
    session = json.loads(SESSION.read_text())
    samples = session["timing"]["samples"]
    with TemporaryDirectory(dir=HERE) as temp, sync_playwright() as pw:
        scratch = Path(temp)
        browser = pw.chromium.launch(executable_path=shutil.which("chromium"), downloads_path=scratch/"downloads", args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 390, "height": 844})
        errors, external = [], []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda req: external.append(req.url) if req.url.startswith(("http:", "https:")) else None)
        page.goto((REVIEW / "index.html").as_uri())
        page.locator("#annotation-link").click()
        page.locator("#mode").select_option("all")

        def seek(index):
            page.locator("#position").evaluate("(el,i)=>{el.value=i;el.dispatchEvent(new Event('input'))}", index)
            expect(page.locator(".frame-info").first).to_contain_text(f"Frame {samples[index]['primary_frame']} ·")

        def select_fields(subject, action, side, confidence, states, note):
            for key, val in zip(("subject", "action", "side", "confidence"), (subject, action, side, confidence), strict=True):
                page.locator("#" + key).select_option(val)
            page.locator("#extent").select_option("unclear" if confidence=="unjudgeable" else "partial")
            for i, val in enumerate(states):
                page.locator("#visibility select").nth(i).select_option(val)
            page.locator("#observation").fill(note)

        def export(path):
            with page.expect_download() as result:
                page.locator("#save-labels").click()
            result.value.save_as(path)

        def mark(i, button):
            seek(i)
            page.locator("#mark-" + button).click()

        page.locator("#annotator").fill("browser-fixture")
        page.locator("#role").select_option("fixture")
        mark(20, "first")
        mark(12, "last")
        page.locator("#add-label").click()
        expect(page.locator("#label-status")).to_contain_text("chronological")
        mark(18, "first")
        mark(30, "last")
        select_fields("dancer_001", "other", "unclear", "uncertain", ["visible","partial"], "Scripted evidence-link test.")
        page.locator("#add-label").click()
        expect(page.locator("#labels li")).to_have_count(1)
        missing = next(i for i, row in enumerate(samples) if row["other_frame"] is None)
        mark(missing, "first")
        mark(missing, "last")
        expect(page.locator("#visibility select").nth(1)).to_have_value("unavailable")
        select_fields("__unidentified", "unclear", "unclear", "unjudgeable", ["unclear","unavailable"], "Only the primary exposure is available.")
        page.locator("#add-label").click()
        expect(page.locator("#labels li")).to_have_count(2)
        first = scratch/"first.json"
        export(first)
        assert verify(SESSION, first)["current_intervals"] == 2
        page.reload()
        data = json.loads(first.read_text())
        prior = data["labels"][0]
        data["labels"][0]["views"][0]["first"]["pts"]="-5"
        invalid = scratch/"wrong-frame.json"
        invalid.write_text(json.dumps(data))
        page.locator("#load-labels").set_input_files(invalid)
        expect(page.locator("#label-status")).to_contain_text("different footage")
        expect(page.locator("#labels li")).to_have_count(0)
        page.locator("#load-labels").set_input_files(first)
        expect(page.locator("#labels li")).to_have_count(2)
        page.locator("#labels li").last.get_by_role("button",name="Last").click()
        expect(page.locator("#clock")).to_contain_text("single view")
        mark(19, "first")
        mark(32, "last")
        select_fields("dancer_002", "other", "unclear", "uncertain", ["visible","partial"], "Scripted correction to dancer and interval.")
        page.locator("#supersedes").select_option(prior["id"])
        page.locator("#add-label").click()
        expect(page.locator("#labels li").first).to_contain_text("(revised)")
        saved = scratch/"revised.json"
        export(saved)
        report = verify(SESSION, saved)
        assert report["current_intervals"] == 2 and report["recorded_intervals"] == 3
        result = json.loads(saved.read_text())
        assert result["labels"][:2] == json.loads(first.read_text())["labels"]
        assert result["labels"][-1]["supersedes"] == prior["id"]
        rejects = []
        for target,key,value in [("review","session_sha256","other"),("first","pts","-1"),
                                 ("view","sha256","other"),("view","matched_ticks",0),
                                 ("missing","visibility","visible"),("revision","supersedes","wrong")]:
            changed=json.loads(saved.read_text())
            a,b,c=changed["labels"]
            mapping={"review":changed,"first":a["views"][0]["first"],"view":a["views"][1],
                     "missing":b["views"][1],"revision":c}
            mapping[target][key]=value
            invalid.write_text(json.dumps(changed))
            try:
                verify(SESSION, invalid)
            except ValueError:
                rejects.append(key)
            else:
                raise AssertionError(f"Accepted changed {target}/{key}")
        assert not errors and not external
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        browser.close()
        out=FIXTURE/"action-review-check"
        out.mkdir(exist_ok=True)
        shutil.copyfile(saved,out/"scripted-review.json")
        report.update(rejected_changes=rejects,offline=True,phone_width_px=390,
                      origin="Automated worksheet exercise on the two virtual camera recordings")
        (out/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
        print(report)


if __name__=="__main__":
    run()
