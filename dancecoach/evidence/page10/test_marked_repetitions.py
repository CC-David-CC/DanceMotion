"""Two virtual phone senders, reviewer marks and evidence-linked follow-up on the public site."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
from playwright.sync_api import expect,sync_playwright

with TemporaryDirectory(dir=Path(__file__).resolve().parent) as downloads,sync_playwright() as p:
    browser=p.chromium.launch(downloads_path=downloads,executable_path=shutil.which("chromium"),args=[
        "--no-sandbox","--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream"])
    laptop=browser.new_page()
    laptop.goto("https://arpa.net.ai/dancecoach/10/")
    laptop.get_by_role("link",name="Mark and replay two repetitions with your phones").click()
    laptop.locator("#create").click()
    marks=[]
    answers=[]
    try:
        phones=laptop.locator("#views a")
        expect(phones).to_have_count(2)
        for link in phones.all():
            phone=browser.new_page(viewport={"width":360,"height":640},is_mobile=True,has_touch=True)
            phone.goto(link.get_attribute("href"))
            phone.locator("#start").tap()
        for label in laptop.locator("#views > section > p:first-of-type").all():
            expect(label).to_contain_text("Frame ",timeout=25000)
        expect(laptop.locator("#pose")).not_to_be_checked()
        for kind in ("original","retry"):
            laptop.locator("#begin-"+kind).click()
            laptop.wait_for_timeout(4000)
            laptop.locator("#end-interval").click()
            note=laptop.locator("#interval-note")
            expect(note).to_contain_text(kind+" · reviewer-marked interval",timeout=10000)
            expect(note).to_contain_text("Camera 2 paired")
            marks.append(note.inner_text())
        for question,kind in (("Show me the second marked repetition.","retry"),
                              ("I meant the first one. Show me that instead.","original"),
                              ("Show me that one again.","original")):
            form=laptop.locator("#phrase-chat")
            form.locator("textarea").fill(question)
            form.locator("button").click()
            articles=laptop.locator("#phrase-answers article")
            expect(articles).to_have_count(len(answers)+1,timeout=60000)
            article=articles.last
            link=article.get_by_role("button",name="Replay "+kind+" · frames",exact=False)
            other="original" if kind=="retry" else "retry"
            expect(article.get_by_role("button",name="Replay "+other+" · frames",exact=False)).to_have_count(0)
            link.click()
            expect(laptop.locator("#interval-other")).to_be_visible(timeout=5000)
            answers.append(dict(question=question,answer=article.locator("p").first.inner_text(),evidence=link.inner_text()))
        with TemporaryDirectory(dir=downloads) as tmp:
            def download(button, name):
                with laptop.expect_download() as pending:
                    laptop.locator(button).click()
                path=Path(tmp)/name
                pending.value.save_as(path)
                return path,json.loads(path.read_text())

            _,timing=download("#download-timing","timing.json")
            assert "marked_repetitions" not in timing
            _,redacted=download("#save-marked","marks.json")
            assert all("dialogue" not in turn for turn in redacted["phrase_questions"])
            laptop.locator("#include-transcript").check()
            path,record=download("#save-marked","conversation.json")
            laptop.locator("#close").click()
            expect(laptop.locator("#close")).to_be_hidden()
            review=browser.new_page()
            review.goto("https://arpa.net.ai/dancecoach/10/review/")
            review.context.set_offline(True)
            review.locator("#timing").set_input_files(path)
            print("Import:", review.locator("#status").inner_text(), flush=True)
            expect(review.locator("#turn option")).to_have_count(len(answers))
            media=record["marked_repetitions"]["replay_media"]["intervals"]
            replays=[]
            for i,(turn,kind) in enumerate(zip(answers,("retry","original","original"),strict=True)):
                review.locator("#turn").select_option(str(i))
                expect(review.locator("#results")).to_contain_text(turn["answer"])
                review.get_by_role("button",name="Replay marked "+kind+" · frames").click()
                panel=review.locator("#marked-replay [data-interval="+kind+"]")
                frames=media[kind]["frames"]
                index=next(j for j,f in enumerate(frames) if f.get("companion"))
                frame=frames[index]
                # Scrub to a paired sample and verify that both decoded canvas images match the file.
                panel.get_by_role("slider").evaluate("(s,i)=>{s.value=i;s.dispatchEvent(new Event('input'))}",index)
                for canvas,key in zip(panel.locator("canvas").all(),[frame["image"],frame["companion"]["image"]],strict=True):
                    slot,seq=key.split("/")
                    expect(canvas).to_have_attribute("aria-label",f"Camera {slot} frame {seq}")
                    same=canvas.evaluate("""async (c,src)=>{
                        const bytes=Uint8Array.from(atob(src.split(',')[1]),c=>c.charCodeAt(0));
                        const img=await createImageBitmap(new Blob([bytes],{type:'image/jpeg'}));
                        const copy=document.createElement('canvas');copy.width=img.width;copy.height=img.height;
                        copy.getContext('2d').drawImage(img,0,0);img.close();
                        return copy.toDataURL()===c.toDataURL();
                    }""",record["marked_repetitions"]["replay_media"]["images"][key])
                    assert same,key
                replays.append(dict(question=turn["question"],interval=kind,primary=frame["image"],companion=frame["companion"]["image"]))
            # A companion frame from a different sampling time must not reopen as a valid pair.
            pair=next(f["companion"] for f in media["retry"]["frames"] if f.get("companion"))
            pair["gap_ms"]+=1000
            changed=Path(tmp)/"mismatched.json"
            changed.write_text(json.dumps(record))
            review.locator("#timing").set_input_files(changed)
            expect(review.locator("#status")).to_contain_text("does not match the room timing")
            expect(review.locator("#marked-replay canvas")).to_have_count(0)
            review.close()
            saved=dict(source="Two virtual phone senders",room_closed_before_replay=True,reopened_offline=True,wrong_pair_timing_rejected=True,matched_decoded_pixels=True,
                       ordinary_timing_excludes_marked_images=True,default_marked_export_omits_dialogue=True,turns=replays)
            Path(__file__).with_name("saved-marked-repetitions-browser.json").write_text(json.dumps(saved,indent=2)+"\n")
    finally:
        if laptop.locator("#close").is_visible():laptop.locator("#close").click()
        browser.close()
    result=dict(capture="Two Chromium virtual camera streams; reviewer-marked sample intervals",marks=marks,answers=answers)
    Path(__file__).with_name("marked-repetitions-browser.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
