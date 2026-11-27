"""Run independent boundary marking and comparison chat on two deployed browser clients."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait

from score_intervals import score

with ExitStack() as stack:
    def device():
        options = webdriver.ChromeOptions()
        for flag in ('--headless=new','--no-sandbox','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'):
            options.add_argument(flag)
        browser = stack.enter_context(webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options))
        directory = Path(stack.enter_context(TemporaryDirectory(dir=Path.home())))
        browser.execute_cdp_cmd('Browser.setDownloadBehavior',dict(behavior='allow',downloadPath=str(directory)))
        return browser,directory

    laptop,exports = device()
    phone,local = device()
    laptop.get('https://arpa.net.ai/dancecoach/10/')
    laptop.find_element('name','phrase').send_keys('Raise the left wrist on the visual cue.')
    laptop.find_element('name','timing_cue').send_keys('Lowered hand')
    Select(laptop.find_element('name','unit')).select_by_value('image_points')
    laptop.find_element('name','minimum').send_keys('3')
    laptop.find_element('css selector','#setup button').click()
    WebDriverWait(laptop,15).until(lambda d:'rehearsal=1' in d.current_url)
    def click(browser, selector):
        browser.find_element('css selector',selector).click()
    assert laptop.find_element('id','pose').is_selected()
    click(laptop,'#create')
    wait = WebDriverWait(laptop,25)
    try:
        address=wait.until(lambda d:d.find_element('css selector','#views a')).get_attribute('href')
        phone.get(address)
        click(phone,'#camera details summary')
        # A delayed snapshot arrives during the mark but was drawn before it.
        keys=parse_qs(urlsplit(address).fragment)
        path='https://arpa.net.ai/dancecoach/private/rooms/'+keys['room'][0]+'/1'
        headers={'Authorization':'Bearer '+keys['key'][0]}
        def clock_ms():
            with urlopen(Request(path+'/clock', headers=headers)) as reply:
                return json.load(reply)['room_ms']
        stale=clock_ms()
        time.sleep(.3)
        assert laptop.find_element('id','begin-original').is_displayed()
        click(laptop,'#begin-original')
        jpeg=(Path(__file__).resolve().parents[2]/'observer/live-pose/pose.jpg').read_bytes()
        for frame in range(1,5):
            stamp=stale if frame==1 else clock_ms()
            if frame==3:
                time.sleep(.15)
                click(laptop,'#end-interval')
            with urlopen(Request(path,data=jpeg,method='PUT',headers={**headers,
                    'Content-Type':'image/jpeg','X-Draw-Room-Ms':str(stamp),'X-Clock-Error-Ms':'1'})):
                pass
            wait.until(lambda d:d.find_element('css selector','#views p').text.startswith(f'Frame {frame} ·'))
        wait.until(lambda d:d.find_element('id','begin-original').is_enabled())
        assert '2 of 2 snapshots' in laptop.find_element('id','interval-note').text
        click(laptop,'#play-original')
        wait.until(lambda d:'frame 3 ' in d.find_element('id','interval-caption').text)
        assert 'phone sampling' in laptop.find_element('id','interval-caption').text
        click(phone,'#start')
        WebDriverWait(phone,20).until(lambda d:d.find_element('id','mark-reference').is_enabled())
        for kind in ('original','retry'):
            phone.find_element('id','reference-dancer').send_keys('Dancer A' if kind=='original' else 'Dancer B')
            phone.find_element('id','reference-cue').send_keys('Lowered hand')
            if kind=='original':
                click(phone,'#camera details details summary')
                phone.find_element('id','tap-error').send_keys('150')
                click(phone,'#mark-cue')
                assert phone.find_element('id','mark-cue').is_enabled()
                phone.find_element('id','tap-basis').send_keys('Scripted preview timing bound')
                click(phone,'#mark-cue')
                assert not phone.find_element('id','mark-cue').is_enabled()
            click(phone,'#mark-reference')
            click(laptop,'#begin-'+kind)
            time.sleep(6)
            click(phone,'#mark-reference')
            click(laptop,'#end-interval')
            wait.until(lambda d:d.find_element('id','begin-original').is_enabled())
        click(phone,'#save-reference')
        click(phone,'#stop')
        annotation=laptop.find_element('css selector','#phrase-review textarea')
        annotation.send_keys('Casey performs the original phrase.')
        click(laptop,'#phrase-review button')
        laptop.find_element('css selector','#phrase-chat textarea').send_keys('Compare the left wrist height in both phrases. Show both intervals.')
        click(laptop,'#phrase-chat button')
        wait.until(lambda d:len(d.find_elements('xpath','//*[@id="phrase-answers"]//article/button[starts-with(text(),"Replay ")]'))==2)
        rubric=laptop.find_element('css selector','#phrase-answers article form')
        rubric.find_element('xpath','ancestor::details[1]/summary').click()
        for field,value in [('evidence','uncertain'),('change','yes'),('wording','no')]:
            Select(rubric.find_element('name',field)).select_by_value(value)
        for interval in ('original','retry'):
            rubric.find_element('css selector',f'[data-cited-dancer="{interval}"]').send_keys('Dancer A')
        rubric.find_element('name','reason').send_keys('Scripted wording assessment.')
        rubric.find_element('css selector','input[type=submit]').click()
        wait.until(lambda _:(exports/'dancecoach-answer-review.json').exists())
        first_review=exports/'comparison.json'
        (exports/'dancecoach-answer-review.json').rename(first_review)
        annotation.send_keys('Correction: Morgan performs the original phrase.')
        click(laptop,'#phrase-review button')
        laptop.find_element('css selector','#phrase-chat textarea').send_keys('Who did the reviewer identify in the original phrase after the correction? Show that interval.')
        click(laptop,'#phrase-chat button')
        articles=wait.until(lambda d:(items if len(items:=d.find_elements('css selector','#phrase-answers article'))==2 else None))
        corrected=articles[-1].find_element('tag name','p').text
        assert 'morgan' in corrected.lower(),corrected
        second_rubric=articles[-1].find_element('tag name','form')
        second_rubric.find_element('xpath','ancestor::details[1]/summary').click()
        for field in ('evidence','change','wording'):
            Select(second_rubric.find_element('name',field)).select_by_value('uncertain')
        second_rubric.find_element('name','reason').send_keys('Scripted correction review.')
        second_rubric.find_element('css selector','input[type=submit]').click()
        wait.until(lambda _:(exports/'dancecoach-answer-review.json').exists())
        click(laptop,'#download-timing')
        def read(directory,filename):
            path=directory/filename
            wait.until(lambda _:path.exists())
            return json.loads(path.read_text())
        reference=read(local,'dancecoach-reference-times.json')
        assert reference['phrases']['original']['cue_mark']['tap_error_ms']==150
        assert reference['phrases']['original']['cue_mark']['tap_error_basis']=='Scripted preview timing bound'
        timing=read(exports,'dancecoach-room-timing.json')
        assert timing['protocol']==reference['protocol']==json.loads(first_review.read_text())['protocol']=='rehearsal-v2'
        root=Path(__file__).resolve().parents[2]
        def digest(path): return hashlib.sha256((root/path).read_bytes()).hexdigest()
        producer=timing['pose_producers'][0]
        assert producer['model_sha256']==digest('observer/live-pose/pose_landmarker_lite.task')
        assert producer['code_sha256']==digest('observer/live-pose/serve.py')
        questions=timing['phrase_questions']
        assert all(q['producer']['live_room_sha256']==digest('live_room.py') and
                   q['producer']['reference_api_sha256']==digest('reference_api.py') for q in questions)
        assert questions[0]['producer']['model'] and questions[0]['producer']==json.loads(first_review.read_text())['timing']['producer']
        assert any(row.get('pose_producer')==0 for row in timing['observations'][0])
        result=score(timing,reference,1)
        assert result['both_reach_070'],result
        a,b=result['intervals']['original'],result['intervals']['retry']
        assert a['reviewer_dancer']=='Dancer A' and b['reviewer_dancer']=='Dancer B'
        assert a['reviewer_cue']=='Lowered hand' and a['reference_start_minus_cue_ms']>0
        assert a['cited_start_minus_cue_ms'] is not None and b['cited_start_minus_cue_ms'] is None
        assert b['reference_start_minus_cue_ms'] is None
        # Exercise the public local-file review with the actual two-device exports.
        room_tab=laptop.current_window_handle
        laptop.switch_to.new_window('tab')
        try:
            laptop.get('https://arpa.net.ai/dancecoach/10/')
            laptop.find_element('css selector','a[href="review/"]').click()
            laptop.find_element('id','timing').send_keys(str(exports/'dancecoach-room-timing.json'))
            laptop.find_element('id','reference').send_keys(str(local/'dancecoach-reference-times.json'))
            verdict=wait.until(lambda d:d.find_element('id','status').text)
            assert verdict=='Both intervals meet the 70% overlap criterion. Same-dancer comparison unresolved. The recorded dancer identifiers differ.',verdict
            laptop.find_element('xpath',"//*[@id='results']//summary[text()='Models and software for this question']").click()
            details=laptop.find_element('id','results').text
            assert producer['model_sha256'] in details and questions[0]['producer']['model'] in details
            for interval in (a,b):
                assert f"{100*interval['iou']:.2f}%" in details
                assert interval['reviewer_dancer'] in details
            assert 'different dancer identifiers' in details
            assert 'Cue time unknown' in details and 'incoming frames available' in details
            assert 'Age of last cited sample at question' in details and 'Laptop question-to-reply time' in details
            teacher_path=exports/'dancecoach-answer-review.json'
            file_input=laptop.find_element('id','teacher')
            file_input.send_keys(str(teacher_path)+'\n'+str(first_review))
            wait.until(lambda d:'Teacher’s answer review' in d.find_element('id','results').text)
            rated=laptop.find_element('id','results').text
            assert 'phone reviewer marked Dancer A. Identifiers match.' in rated
            assert 'phone reviewer marked Dancer B. Identifiers differ.' in rated
            assert 'Teacher’s timing cue · Lowered hand' in rated
            assert 'Wording suits this dancer · No' in rated and 'Visible evidence supports the claim · Cannot judge' in rated
            assert 'Requested change · raise the left wrist by at least 3' in rated and 'Scripted wording assessment.' in rated
            assert 'Current · Casey performs' in rated and 'Morgan performs' not in rated
            turns=Select(laptop.find_element('id','turn'))
            turns.select_by_value('1')
            corrected_review=laptop.find_element('id','results').text
            assert 'Superseded · Casey performs' in corrected_review and 'Current · Correction: Morgan performs' in corrected_review
            assert 'Only the original interval was cited.' in laptop.find_element('id','status').text
            assert 'Identifier comparison unavailable.' in corrected_review
            assert corrected in corrected_review and 'Scripted correction review.' in corrected_review
            altered=json.loads(teacher_path.read_text())
            altered['timing']['turn_id']='wrong-turn'
            wrong=local/'other-answer.json'
            wrong.write_text(json.dumps(altered))
            file_input.send_keys(str(wrong))
            wait.until(lambda d:'one matching reviewed answer' in d.find_element('id','status').text)
            assert not laptop.find_element('id','results').text
            click(laptop,'#remove-teacher')
            wait.until(lambda d:d.find_element('id','status').text==verdict)
            mismatch=local/'different-room.json'
            mismatch.write_text(json.dumps({**reference,'room_id':'different'}))
            laptop.find_element('id','reference').send_keys(str(mismatch))
            wait.until(lambda d:'same rehearsal' in d.find_element('id','status').text)
            assert not laptop.find_element('id','results').text
        finally:
            laptop.close()
            laptop.switch_to.window(room_tab)
        for event in timing['phrase_questions'][0]['evidence']:
            event['last_frame'] = event['first_frame']
        invalid=score(timing,reference,1)
        assert not invalid['both_reach_070']
        Path(__file__).with_name('independent-boundaries-browser.json').write_text(json.dumps(dict(
            fixture='Two browsers, synthetic camera, scripted six-second marks; temporal overlap only.',
            protocol=timing['protocol'],original_cue_mark=reference['phrases']['original']['cue_mark'],pose_producer=producer,answer_producers=[q['producer'] for q in questions],teacher_timing_cue='Lowered hand',result=result,local_review_verdict=verdict,local_review_matched_cli=True,teacher_review_matched=True,original_identifiers_match=True,retry_identifiers_differ=True,missing_teacher_identifier_unscored=True,correction_answer=corrected,multiple_reviews_matched=True,wrong_answer_rejected=True,mixed_room_cleared=True,zero_duration_rejected=True,pre_mark_sample_excluded=True,late_pre_end_frame_replayed=3,post_end_frame_excluded=4),indent=2)+'\n')
    finally:
        click(laptop,'#close')
