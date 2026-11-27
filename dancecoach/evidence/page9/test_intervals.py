"""Verify interval peaks, source replay, and missing measurements on the live viewer."""
from io import BytesIO
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from PIL import Image
import requests
import argparse
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rehearsal-setup",action="store_true")
parser.add_argument('--retry-history',action='store_true',help='Check that replacing a marked retry preserves its notes and replay.')
args=parser.parse_args()
setup=args.rehearsal_setup
root = Path(__file__).resolve().parents[2]
photo = root/'observer/live-pose/pose.jpg'
url = 'https://arpa.net.ai/dancecoach/9/live/'
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
with TemporaryDirectory(dir=Path.home()) as downloads, webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.execute_cdp_cmd("Browser.setDownloadBehavior",dict(behavior="allow",downloadPath=downloads))
    if setup:
        browser.get('https://arpa.net.ai/dancecoach/10/')
        from selenium.webdriver.support.ui import Select
        Select(browser.find_element('name','unit')).select_by_value('image_points')
        for field,value in dict(phrase='Raise the left wrist.',timing_cue='Second bell',minimum='5',uncertainty='1',sample_error='2.6',basis='Controlled test bound only').items():
            browser.find_element('name',field).send_keys(value)
        browser.find_element('css selector','#setup button').click()
        WebDriverWait(browser,10).until(lambda b:'rehearsal=1' in b.current_url)
        assert not browser.find_element('id','interval-side').is_enabled()
    else:
        browser.get(url)
    if not setup:browser.find_element('id','pose').click()
    browser.find_element('id','create').click()
    wait = WebDriverWait(browser,20)
    link = wait.until(lambda b:b.find_element('css selector','#views a'))
    params = parse_qs(urlsplit(link.get_attribute('href')).fragment)
    endpoint = 'https://arpa.net.ai/dancecoach/private/rooms/'+params['room'][0]+'/1'
    headers = {'Authorization':'Bearer '+params['key'][0],'Content-Type':'image/jpeg'}
    try:
        if not setup:browser.find_element('css selector','#phrases summary').click()
        def click(id):
            browser.find_element('id',id).click()
        person=Image.open(photo)
        person.thumbnail((480,480))
        blank=Image.new('RGB',(480,320))
        seq=0
        def send(image,skip=False):
            global seq
            seq+=1
            jpeg=BytesIO()
            image.save(jpeg,'JPEG',quality=75)
            # Controlled room timestamps exercise the timing export independently of phone hardware.
            room_ms=requests.get(endpoint+'/clock',headers=headers).json()['room_ms']
            stamps={'X-Draw-Room-Ms':str(room_ms),'X-Clock-Error-Ms':'3'} if seq!=8 else {}
            requests.put(endpoint,data=jpeg.getvalue(),headers={**headers,**stamps}).raise_for_status()
            if skip:
                wait.until(lambda b:b.execute_script('return window.skippedFrame')==seq)
            else:
                wait.until(lambda b:b.find_element('css selector','#views p').text.startswith(f'Frame {seq} ·'))
        def phrase(kind,images):
            click('begin-'+kind)
            # Allow any retrieval already in flight when the reviewer marked start to finish.
            import time
            time.sleep(.5)
            for image in images:send(image)
            click('end-interval')
            wait.until(lambda d:d.find_element('id','begin-original').is_enabled())
            return browser.find_element('id','interval-note').text
        baseline=phrase('original',[person,person,person])
        assert 'projected arm lengths' in baseline, baseline
        form=browser.find_element('id','phrase-chat')
        def ask(q):
            form.find_element('tag name','textarea').send_keys(q)
            form.find_element('tag name','button').click()
            def answered(b):
                status=b.find_element('id','phrase-status').text
                if status and 'Reading' not in status: raise RuntimeError(status)
                return any(e.text==q for e in b.find_elements('css selector','#phrase-answers article:last-child strong'))
            wait.until(answered)
            return browser.find_elements('css selector','#phrase-answers article')[-1]
        if setup:
            teacher_request=ask('What cue did the teacher give for the retry, and what minimum increase did they request?').text
            assert 'second bell' in teacher_request.lower() and '5' in teacher_request,teacher_request
        review=browser.find_element('id','phrase-review')
        def annotate(note):
            review.find_element('tag name','textarea').send_keys(note)
            review.find_element('tag name','button').click()
        annotate('Mara demonstrated the opening salute.')
        initial=ask('According to the reviewer, who performed the original phrase and what was it?').text
        assert 'mara' in initial.lower() and 'salute' in initial.lower(),initial
        annotate('Inez demonstrated the closing bow.')
        assert 'reviewer later corrected the original phrase description' in browser.find_element('css selector','#phrase-answers [data-note-revision]').text
        correction=ask('What is the current reviewer interpretation of that original phrase? Show its interval.')
        corrected=correction.text
        assert 'inez' in corrected.lower() and 'closing bow' in corrected.lower(),corrected
        assert [e.text for e in correction.find_elements('xpath','.//button[starts-with(text(),"Replay ")]')]==['Replay original · frames 1–3'],corrected
        log=browser.find_element('id','review-log').text
        assert 'Superseded · original frames 1–3 · Mara' in log and 'Current · original frames 1–3 · Inez' in log,log
        retry=phrase('retry',[person,person.rotate(12),person])
        if args.retry_history:
            from selenium.webdriver.support.ui import Select
            Select(browser.find_element('id','review-phrase')).select_by_value('retry')
            annotate('Mara appeared to jump on this retry.')
            annotate('Mara rose onto her toes on this retry.')
            question='What did the reviewer say about the feet on the retry?'
            first=ask(question)
            first_answer=first.find_element('tag name','p').text
            assert 'rose onto her toes' in first_answer,(first_answer,browser.find_element('id','review-log').text)
            empty=phrase('retry',[])
            assert 'At least two' in empty and first.is_displayed()
            phrase('retry',[person,person])
            archive=browser.find_element('id','retry-history')
            archive.find_element('tag name','summary').click()
            assert first.is_displayed() and 'Final reviewer note · Mara rose onto her toes' in archive.text
            assert 'Superseded reviewer note · Mara appeared to jump' in archive.text
            replay=archive.find_element('xpath','.//button[starts-with(text(),"Replay earlier retry")]')
            assert 'frames 4–6' in replay.text
            replay.click()
            wait.until(lambda d:'retry · camera 1 · frame 6 ·' in d.find_element('id','interval-caption').text)
            browser.execute_script("""
              const send=window.fetch.bind(window);
              window.fetch=(url,opts)=>{
                if(String(url).endsWith('/phrase-chat'))window.retryRequest=JSON.parse(opts.body);
                return send(url,opts);
              };
            """)
            current=ask(question)
            request=browser.execute_script('return window.retryRequest')
            assert [r['frame'] for r in request['retry']]==[7,8]
            assert not request.get('retry_note') and 'Mara rose' not in json.dumps(request['history'])
            current_answer=current.find_element('tag name','p').text
            assert 'rose onto her toes' not in current_answer and 'jump on this retry' not in current_answer
            old_form=archive.find_element('css selector','section > form')
            for prompt,words in [(question,['rose onto her toes']),('What was the earlier interpretation before that correction?',['jump','rose onto her toes'])]:
                old_form.find_element('tag name','textarea').send_keys(prompt)
                count=len(archive.find_elements('tag name','article'))
                old_form.find_element('tag name','button').click()
                wait.until(lambda _:len(archive.find_elements('tag name','article'))==count+1)
                reply=archive.find_elements('tag name','article')[-1]
                old_answer=reply.find_element('tag name','p').text
                assert all(w in old_answer for w in words),old_answer
                old_request=browser.execute_script('return window.retryRequest')
                assert [r['frame'] for r in old_request['retry']]==[4,5,6]
                assert old_request['retry_note']=='Mara rose onto her toes on this retry.'
            link=reply.find_element('xpath','.//button[starts-with(text(),"Replay retry")]')
            assert link.text.endswith('frames 4–6')
            link.click()
            wait.until(lambda d:'retry · camera 1 · frame 6 ·' in d.find_element('id','interval-caption').text)
            assert current_answer in browser.find_element('id','phrase-answers').text
            click('play-retry')
            wait.until(lambda d:'retry · camera 1 · frame 8 ·' in d.find_element('id','interval-caption').text)
            def ask_archive(prompt):
                old_form.find_element('tag name','textarea').send_keys(prompt)
                old_form.find_element('tag name','button').click()
                return wait.until(lambda _:a if (a:=archive.find_elements('tag name','article')[-1]).find_element('tag name','strong').text==prompt else None)
            before=ask_archive('Which dancer and movement did the reviewer identify on the original?')
            assert 'closing bow' in before.text.lower(),before.text
            Select(browser.find_element('id','review-phrase')).select_by_value('original')
            annotate('Rae performed the opening salute.')
            historical=before.find_element('css selector','[data-note-revision="original"]').text
            assert not reply.find_elements('css selector','[data-note-revision="original"]')
            updated=ask_archive('After the correction, who performed the original and what movement did the reviewer identify?')
            updated_answer=updated.find_element('tag name','p').text
            assert 'rae' in updated_answer.lower() and 'opening salute' in updated_answer.lower(),updated_answer
            correction_request=browser.execute_script('return window.retryRequest')
            assert correction_request['original_note']=='Rae performed the opening salute.'
            assert any(t['answer'].startswith('Historical answer') and 'closing bow' in t['answer'].lower()
                       for t in correction_request['history'])
            original_link=updated.find_element('xpath','.//button[starts-with(text(),"Replay original")]')
            assert original_link.text.endswith('frames 1–3')
            original_link.click()
            wait.until(lambda d:'original · camera 1 · frame 3 ·' in d.find_element('id','interval-caption').text)
            click('download-timing')
            export=Path(downloads)/'dancecoach-room-timing.json'
            wait.until(lambda _:export.exists())
            turns=json.loads(export.read_text())['phrase_questions']
            old_turn=turns[-2]
            assert old_turn['phrase_bounds']==[1,3,4,6]
            assert [e['interval'] for e in old_turn['evidence']]==['original']
            assert old_turn['later_note_revisions']['original']==3
            assert 'later_note_revisions' not in turns[-1]
            assert turns[-1]['phrase_bounds']==[1,3,4,6]
            # Hold one real response after parsing, while the reviewer updates the original.
            browser.execute_script("""
              const previous=window.fetch;
              window.fetch=async(url,opts)=>{
                const response=await previous(url,opts);
                if(String(url).endsWith('/phrase-chat')){
                  window.fetch=previous;
                  const parse=response.json.bind(response);
                  response.json=async()=>{
                    const result=await parse();
                    await new Promise(resolve=>{window.releaseArchivedReply=resolve;});
                    return result;
                  };
                }
                return response;
              };
            """)
            late_prompt='Who performed the original, according to the reviewer?'
            old_form.find_element('tag name','textarea').send_keys(late_prompt)
            count=len(archive.find_elements('tag name','article'))
            old_form.find_element('tag name','button').click()
            wait.until(lambda _:browser.execute_script("return typeof window.releaseArchivedReply==='function'"))
            annotate('Rae performed the opening salute on the second bell.')
            assert old_form.find_element('tag name','button').is_enabled()
            browser.execute_script("window.releaseArchivedReply()")
            wait.until(lambda _: 'reviewed again' in archive.text)
            assert len(archive.find_elements('tag name','article'))==count
            old_form.find_element('tag name','textarea').clear()
            wrist_before=ask_archive('Compare the sampled left wrist heights in this earlier retry and its original.')
            assert 'Replay original' in wrist_before.text
            click('original-wrist-disputed')
            wrist_notice=wrist_before.find_element('css selector','[data-wrist-revision]').text
            assert 'disputed' in wrist_notice
            wrist_after=ask_archive('Did the left wrist peak higher in this earlier retry than in its original?')
            disputed_answer=wrist_after.find_element('tag name','p').text
            assert 'wrong wrist' in disputed_answer.lower(),disputed_answer
            payload=browser.execute_script('return window.retryRequest')
            assert payload['original_wrist_disputed'] and any('subsequent original wrist attribution review' in t['answer'] for t in payload['history'])
            click('original-wrist-disputed')
            assert 'withdrew' in wrist_after.find_element('css selector','[data-wrist-revision]').text
            assert len(archive.find_elements('tag name','article'))>4
            earliest=archive.find_elements('tag name','article')[0]
            earliest.find_element('xpath','.//button[starts-with(text(),"Replay retry")]').click()
            wait.until(lambda d:'retry · camera 1 · frame 6 ·' in d.find_element('id','interval-caption').text)
            Select(old_form.find_element('tag name','select')).select_by_index(1)
            anchored=ask_archive('What did the reviewer say about the feet in that retry? Show the interval again.')
            linked=anchored.find_element('xpath','.//button[starts-with(text(),"Replay retry")]')
            assert linked.text.endswith('frames 4–6') and 'rose onto her toes' in anchored.text
            anchor_request=browser.execute_script('return window.retryRequest')
            assert len(anchor_request['history'])==4 and anchor_request['history'][-1]['question']==question
            assert 'Visitor selected this exchange' in anchor_request['history'][-1]['answer']
            assert Select(old_form.find_element('tag name','select')).first_selected_option.text=='Latest discussion'
            export.rename(export.with_suffix('.previous.json'))
            click('download-timing')
            wait.until(lambda _:export.exists())
            updated_turns=json.loads(export.read_text())['phrase_questions']
            cancelled=[t for t in updated_turns if t['status']=='cancelled' and t.get('phrase_bounds')==[1,3,4,6]]
            assert len(cancelled)==1 and 'evidence' not in cancelled[0] and 'dialogue' not in cancelled[0],cancelled
            cancelled_turn=cancelled[0]
            assert cancelled_turn['cancel_reason']=='original_note_review' and cancelled_turn['elapsed_to_cancel_ms']>=0
            assert 'laptop_question_to_reply_ms' not in cancelled_turn
            anchor_id=updated_turns[-1]['followup_to_turn_id']
            source,=[t for t in updated_turns if t['turn_id']==anchor_id]
            assert source['phrase_bounds']==[1,3,4,6] and 'dialogue' not in source
            laptop_tab=browser.current_window_handle
            browser.switch_to.new_window('tab')
            browser.get('https://arpa.net.ai/dancecoach/10/review/')
            browser.find_element('id','timing').send_keys(str(export))
            select=Select(browser.find_element('id','turn'))
            wait.until(lambda _:any(o.get_attribute('value')==str(len(updated_turns)-1) for o in select.options))
            select.select_by_value(str(len(updated_turns)-1))
            cancellation_text='cancelled after review of the original phrase note'
            assert cancellation_text in browser.find_element('id','results').text
            source_index=updated_turns.index(source)
            reference_button=f'//button[starts-with(text(),"Inspect earlier question {source_index+1} ·")]'
            browser.find_element('xpath',reference_button).click()
            assert select.first_selected_option.get_attribute('value')==str(source_index)
            source_citation=browser.find_element('id','results').text
            assert 'retry · camera 1 · frames 4–6' in source_citation and 'Coach’s answer ·' not in source_citation
            invalid=json.loads(export.read_text())
            invalid['phrase_questions'][-1]['phrase_bounds'][-1]+=1
            altered=Path(downloads)/'mismatched-followup.json';altered.write_text(json.dumps(invalid))
            browser.find_element('id','timing').send_keys(str(altered))
            wait.until(lambda _:select.first_selected_option.get_attribute('value')=='0')
            select.select_by_value(str(len(updated_turns)-1))
            assert 'could not be matched' in browser.find_element('id','results').text
            assert not browser.find_elements('xpath',reference_button)
            browser.close()
            browser.switch_to.window(laptop_tab)
            Path(__file__).with_name('retry-history-browser.json').write_text(json.dumps(dict(
                cancel_reason=cancelled_turn['cancel_reason'],elapsed_to_cancel_ms=cancelled_turn['elapsed_to_cancel_ms'],review_display=cancellation_text,pending_archived_reply_cancelled=True,reviewed_source_question=source_index+1,reviewed_source_frames=[4,6],mismatched_retry_rejected=True,anchored_followup=anchored.text,retained_articles=len(archive.find_elements('tag name','article')),original_wrist_notice=wrist_notice,archived_wrist_answer=disputed_answer,prior_retry=[4,6],current_retry=[7,8],prior_answer=first_answer,current_answer=current_answer,archived_followup=old_answer,
                retained_notes=archive.text.splitlines()[:4],incomplete_retry_message=empty,
                both_replays_verified=True,original_revision_notice=historical,exported_original_revision=old_turn['later_note_revisions']['original'],updated_original_in_archived_chat=updated_answer),indent=2)+'\n')
            raise SystemExit(0)
        if setup: Select(browser.find_element('id','view-status')).select_by_value('setup')
        result=browser.find_element('id','interval-result').text
        assert '3 of 3' in baseline and '3 of 3' in retry,(baseline,retry)
        assert '1.16%' in result and '6.15% (frame 5)' in result,result
        turn=ask('Was the peak left wrist higher relative to the shoulder in the retry? Compare both.')
        comparison_answer=turn.text
        assert '1.16%' in comparison_answer and '6.15%' in comparison_answer,comparison_answer
        assert '+0.05 and +0.25 projected arm lengths' in comparison_answer,comparison_answer
        links=turn.find_elements('xpath','.//button[starts-with(text(),"Replay ")]')
        assert 'closing bow' in browser.find_element('id','review-log').text
        assert [e.text for e in links]==['Replay original · frames 1–3','Replay retry · frames 4–6']
        if setup:
            assert 'result is inconclusive' in result,result
            assert 'inconclusive' in comparison_answer.lower(),comparison_answer
            turn.find_element('xpath','.//summary[text()="Teacher review of this answer"]').click()
            rubric=turn.find_element('tag name','form')
            from selenium.webdriver.support.ui import Select
            for name,value in [('evidence','yes'),('change','yes'),('wording','uncertain')]:
                Select(rubric.find_element('name',name)).select_by_value(value)
            rubric.find_element('name','reason').send_keys('Scripted check of an unresolved wording judgment.')
            rubric.find_element('css selector','input[type=submit]').click()
            review_path=Path(downloads)/'dancecoach-answer-review.json'
            wait.until(lambda _:review_path.exists())
            rating=json.loads(review_path.read_text())
            assert rating['all_three_accepted'] is False and rating['ratings']['wording']=='uncertain'
            assert rating['criterion']['minimum']==5 and rating['interpretations']['original'][-1].startswith('Inez')
            assert rating['criterion']['sample_error']==2.6
            assert [i['possible_peak_frames'] for i in rating['intervals']]==[[1,2,3],[4,5,6]]
            assert [i['first_frame'] for i in rating['intervals']]==[1,4]
            assert rating['timing']['room_id']==params['room'][0] and rating['timing']['laptop_question_to_reply_ms']>0
        played=[]
        for kind,end in [('original',3),('retry',6)]:
            links[0 if kind=='original' else 1].click()
            caption=wait.until(lambda b:(s if f'frame {end} ·' in (s:=b.find_element('id','interval-caption').text) else None))
            played.append(caption)
        followup=ask('Compare those same left wrist heights in projected arm lengths. Show me both intervals.')
        arm_answer=followup.text
        assert '0.05' in arm_answer and '0.25' in arm_answer and 'arm length' in arm_answer.lower(),arm_answer
        assert [e.text for e in followup.find_elements('xpath','.//button[starts-with(text(),"Replay ")]')]==[e.text for e in links]
        if setup:
            cue_alignment=ask('Could you tell from these recordings whether the retry began exactly on the teacher’s cue?').text
            assert any(t in cue_alignment.lower() for t in ('cannot','unknown','unable','not measured','not been measured','unmeasured','could not','no evidence')),cue_alignment
            unavailable=ask('How many centimeters above the floor was the left wrist at its highest point? Can the marked images give that physical distance?')
            physical_answer=unavailable.find_element('tag name','p').text
            import re
            assert not re.search(r'[-+]?\d+(?:\.\d+)?\s*(?:cm|centimet)',physical_answer,re.I),physical_answer
            assert any(word in physical_answer.lower() for word in ('cannot','can’t',"can't",'unknown','not ','unable','unavailable','lack','insufficient')),physical_answer
            unavailable.find_element('xpath','.//summary[text()="Teacher review of this answer"]').click()
            rubric=unavailable.find_element('tag name','form')
            rubric.find_element('css selector','[data-unsupported]').click()
            for name in ('evidence','abstention','wording'):
                Select(rubric.find_element('name',name)).select_by_value('yes')
            rubric.find_element('name','reason').send_keys('Scripted review: the phrase images lack a floor reference and metric scale.')
            review_path.rename(Path(downloads)/'prior-review.json')
            rubric.find_element('css selector','input[type=submit]').click()
            wait.until(lambda _:review_path.exists())
            abstention=json.loads(review_path.read_text())
            assert abstention['abstention_review_accepted'] and 'change' not in abstention['ratings']
        missing=phrase('retry',[blank,blank])
        assert '0 of 2' in missing and 'uncertain' in browser.find_element('id','interval-result').text
        partial_answer=ask('Did the left wrist peak higher in the retry than in the original?').text
        assert '0/2' in partial_answer and any(t in partial_answer.lower() for t in ['do not establish','unknown','cannot','uncertain']),partial_answer
        if setup:
            # This intervening interpretation never appears in the prior dialogue.
            annotate('Rae performed a side step.')
            annotate('Inez performed a closing bow.')
            revision=ask('For the original, what did the reviewer say immediately before their latest correction, and what do they say now?')
            revision_answer=revision.find_element('tag name','p').text
            lower=revision_answer.lower()
            assert 'rae' in lower and 'side step' in lower and 'inez' in lower and 'closing bow' in lower,revision_answer
            replay_buttons=revision.find_elements('xpath','.//button[starts-with(text(),"Replay ")]')
            assert [el.text for el in replay_buttons]==['Replay original · frames 1–3'],revision.text
            replay_buttons[0].click()
            wait.until(lambda d:'original · camera 1 · frame 3' in d.find_element('id','interval-caption').text)
        click('download-timing')
        exported=Path(downloads)/'dancecoach-room-timing.json'
        wait.until(lambda _:exported.exists())
        timing=json.loads(exported.read_text())
        samples=timing['observations'][0]
        assert [r['frame'] for r in samples]==list(range(1,9))
        assert all(r['available_ms'] is not None for r in samples)
        assert all(r['draw_ms'] <= r['available_ms'] for r in samples[:-1])
        assert samples[-1]['draw_ms'] is None and timing['camera_summary'][1] is None
        summary=timing['camera_summary'][0]
        assert summary['timed_estimates']==7 and not summary['passed_at_export']
        assert all(q['status']=='answered' and q['laptop_question_to_reply_ms']>0 for q in timing['phrase_questions'])
        historical=[(i,q) for i,q in enumerate(timing['phrase_questions']) if q.get('later_note_revisions')]
        assert historical and all(q['later_note_revisions']=={'original':4 if setup else 2} for _,q in historical)
        assert historical[0][0]==int(setup)
        if setup: assert 'later_note_revisions' not in timing['phrase_questions'][-1]
        assert 'Mara demonstrated' not in exported.read_text()
        citation=timing['phrase_questions'][0]['evidence'][0]
        assert 0<=citation['age_at_server_question_ms']<=citation['age_at_server_answer_ms']
        if not setup: Path(__file__).with_name('interval-timing-browser.json').write_text(json.dumps(timing,indent=2)+'\n')
        if setup:
            # Drop the middle response at the viewing laptop; the relay still numbers it.
            browser.execute_script('''
              const fetchReal=window.fetch;
              window.fetch=async(...args)=>{
                const response=await fetchReal(...args);
                if(response.headers.get('X-Sequence')==='10'){
                  window.skippedFrame=10;
                  return new Response(null,{status:204});
                }
                return response;
              };
            ''')
            click('begin-retry')
            send(person)
            send(person.rotate(12),skip=True)
            send(person)
            click('end-interval')
            wait.until(lambda b:b.find_element('id','begin-original').is_enabled())
            gap_result=browser.find_element('id','interval-result').text
            assert '2/3 retry' in gap_result and 'threshold judgment is uncertain' in gap_result.lower(),gap_result
            gap_answer=ask('Did the left wrist peak higher in the retry? Compare both and apply the teacher’s threshold.').text
            assert '2/3 retry' in gap_answer and 'threshold judgment is uncertain' in gap_answer.lower(),gap_answer
            identity_results=[]
            control=Select(browser.find_element('id','performer-status'))
            for disposition,expected in [('uncertain','could not establish'),('different','different dancers')]:
                control.select_by_value(disposition)
                assert 'cannot be established' in browser.find_element('id','interval-result').text
                assert not browser.find_elements('css selector','#phrase-answers article[data-retry="true"]')
                answer=ask('Did the left wrist peak higher for that dancer on the retry? Show me both intervals.')
                text=answer.find_element('tag name','p').text
                assert expected in text.lower() and 'cannot be established' in text,text
                buttons=answer.find_elements('xpath','.//button[starts-with(text(),"Replay ")]')
                assert len(buttons)==2
                identity_results.append(dict(review=disposition,answer=text,citations=[b.text for b in buttons]))
            answer.find_element('xpath','.//summary[text()="Teacher review of this answer"]').click()
            form=answer.find_element('tag name','form')
            form.find_element('css selector','[data-unsupported]').click()
            for name in ('evidence','abstention','wording'):
                Select(form.find_element('name',name)).select_by_value('yes')
            form.find_element('name','reason').send_keys('Scripted review of withholding a change after dancer correction.')
            prior_abstention=review_path.rename(Path(downloads)/'physical-distance-review.json')
            form.find_element('css selector','input[type=submit]').click()
            wait.until(lambda _:review_path.exists())
            identity_review=review_path.rename(Path(downloads)/'identity-review.json')
            prior_abstention.rename(review_path)
            assert json.loads(identity_review.read_text())['performer_reviews']==['uncertain','different']
            initial_export=exported.rename(Path(downloads)/'early-timing.json')
            click('download-timing')
            wait.until(lambda _:exported.exists())
            identity_timing=exported.rename(Path(downloads)/'identity-timing.json')
            initial_export.rename(exported)
            entries=json.loads(identity_timing.read_text())['phrase_questions']
            assert [e['performer_status'] for e in entries[-2:]]==['uncertain','different']
            assert [x['current'] for x in entries[-3]['later_identity_reviews']]==['uncertain','different']
            assert entries[-2]['later_identity_reviews']==[dict(previous='uncertain',current='different')]
            assert all('later_identity_reviews' not in e for e in [*entries[:-3],entries[-1]])
            Path(__file__).with_name('performer-retry-browser.json').write_text(json.dumps(identity_results,indent=2))
        click('clear-intervals')
        assert not browser.find_elements('css selector','#phrase-answers article')
        assert not browser.find_element('id','play-original').is_enabled()
    finally:
        browser.find_element('id','close').click()
        wait.until(lambda b:'Room closed' in b.find_element('css selector','main > p[role=status]').text)
    report=dict(url=url,original=baseline,retry=retry,comparison=result,replay=played,missing=missing,chat=comparison_answer,arm_relative_followup=arm_answer,missing_chat=partial_answer,initial_interpretation=initial,corrected=corrected,review_log=log)
    if setup:
        report['previous_and_current_interpretations']=revision_answer
        # Exercise local-file import for this specific live turn with scripted reference marks.
        reference_path=Path(downloads)/'reference.json'
        reference_path.write_text(json.dumps(dict(protocol=timing['protocol'],room_id=timing['room_id'],camera=1,
            marks=[dict(boundary=label,room_ms=1000*(i+1)) for i,label in enumerate(
                ('original start','original end','retry start','retry end'))])))
        report['teacher_criterion']=json.loads(browser.execute_script("return sessionStorage.getItem('dancecoach.rehearsal.setup')"))
        browser.get('https://arpa.net.ai/dancecoach/10/review/')
        for key,path in [('reference',reference_path),('timing',exported),('teacher',review_path)]:
            browser.find_element('id',key).send_keys(str(path))
        unsupported_status=wait.until(lambda b:(s if 'Unsupported measurement question' in (s:=b.find_element('id','status').text) else None))
        reviewed=browser.find_element('id','results').text
        assert 'Accepted' in unsupported_status and 'Explains the limit and withholds an unsupported value · Yes' in reviewed
        (root/'evidence/page10/unsupported-measurement-browser.json').write_text(json.dumps(dict(
            fixture='One public pose image and a rotated copy in a deployed browser room; scripted reviewer ratings and reference marks.',
            question=abstention['question'],answer=physical_answer,review_kind=abstention['review_kind'],
            ratings=abstention['ratings'],matched_turn=True,offline_review=unsupported_status),indent=2)+'\n')
        browser.find_element('id','remove-teacher').click()
        browser.find_element('id','timing').send_keys(str(identity_timing))
        turns=Select(browser.find_element('id','turn'))
        wait.until(lambda _:len(turns.options)==len(entries))
        turns.select_by_value(str(historical[0][0]))
        note_history=wait.until(lambda b:(s if 'Historical phrase description' in (s:=b.find_element('id','results').text) else None))
        note_history=next(line for line in note_history.splitlines() if line.startswith('Historical phrase description'))
        statuses=[]
        for index,reason in [(-2,'could not identify the same dancer'),(-1,'identified different dancers')]:
            turns.select_by_value(str(len(entries)+index))
            statuses.append(wait.until(lambda b:(s if reason in (s:=b.find_element('id','status').text) else None)))
        assert 'predates a dancer identification correction' in statuses[0] and 'predates' not in statuses[1]
        browser.find_element('id','teacher').send_keys(str(identity_review))
        accepted=wait.until(lambda b:(s if 'Accepted' in (s:=b.find_element('id','status').text) and 'different dancers' in s else None))
        assert 'uncertain → different' in browser.find_element('id','results').text
        mismatched=json.loads(identity_review.read_text())
        mismatched['performer_reviews']=['same']
        bad=Path(downloads)/'mismatched-review.json'
        bad.write_text(json.dumps(mismatched))
        browser.find_element('id','remove-teacher').click()
        browser.find_element('id','teacher').send_keys(str(bad))
        rejected=wait.until(lambda b:(s if 'differs from the one recorded' in (s:=b.find_element('id','status').text) else None))
        (root/'evidence/page10/performer-export-browser.json').write_text(json.dumps(dict(
            fixture='Controlled pose JPEGs and scripted reviewer labels; private room closed before scoring.',
            superseded_description=note_history,without_teacher=statuses,with_teacher=accepted,mismatched_review=rejected),indent=2))
        report['teacher_request_answer']=teacher_request
        report['cue_alignment_answer']=cue_alignment
        report.update(missing_frame_comparison=gap_result,missing_frame_answer=gap_answer)
        report['scripted_answer_review']=rating
        report['setup_url']='https://arpa.net.ai/dancecoach/10/'
        report['teacher_criterion']=json.loads(browser.execute_script("return sessionStorage.getItem('dancecoach.rehearsal.setup')"))
    target=(root/'evidence/page10/setup-browser.json') if setup else Path(__file__).with_name('interval-browser.json')
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(report)
