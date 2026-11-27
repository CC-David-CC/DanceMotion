"""Check answer selection and ambiguous legacy exports through the public local-file UI."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait

folder=Path(__file__).resolve().parent
teacher=json.loads((folder/'setup-browser.json').read_text())['scripted_answer_review']
stamp=teacher['timing']
stamp.pop('turn_id',None)
camera=stamp['camera']
q=dict(camera=camera,status='answered',evidence=stamp['evidence'])
timing=dict(protocol=teacher['protocol'],room_id=stamp['room_id'],phrase_questions=[{**q,'evidence':[]},q],observations=[[],[]])
reference=dict(protocol=teacher['protocol'],room_id=stamp['room_id'],camera=camera,marks=[
    dict(boundary=name,room_ms=i*1000) for i,name in enumerate(('original start','original end','retry start','retry end'))])
opts=webdriver.ChromeOptions()
for flag in ('--headless=new','--no-sandbox','--window-size=420,860'):
    opts.add_argument(flag)
with TemporaryDirectory(dir=Path.home()) as temp, webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    b.get('https://arpa.net.ai/dancecoach/10/review/')
    def load(field,obj,filename):
        f=Path(temp)/filename
        f.write_text(json.dumps(obj))
        b.find_element('id',field).send_keys(str(f))
    log_only={**timing,'phrase_questions':[dict(camera=1,status='answered',laptop_question_to_reply_ms=250,
        evidence=[dict(interval='original',last_frame=7,age_at_server_question_ms=6000,
                       age_at_server_answer_ms=6200,clock_error_ms=12)])]}
    load('timing',log_only,'fast-answer-older-citation.json')
    wait=WebDriverWait(b,15)
    text=wait.until(lambda d:(t if 'age at server answer' in (t:=d.find_element('id','results').text) else None))
    for value in ('reply took 0.250 s','frame 7','age at server question 6.000 s',
                  'age at server answer 6.200 s','±12 ms','freshness could not be scored'):
        assert value in text,text
    (folder/'standalone-citation-timing-browser.json').write_text(json.dumps(dict(
        fixture='Constructed timing export, live public reviewer, no phone file',
        displayed_reply_ms=250,cited_sample_age_at_question_ms=6000,cited_sample_age_at_answer_ms=6200,
        displayed_clock_bound_ms=12,room_freshness_unscored=True),indent=2)+'\n')
    load('timing',timing,'timing.json')
    load('reference',reference,'reference.json')
    load('teacher',teacher,'teacher.json')
    wait=WebDriverWait(b,15)
    wait.until(lambda d:'Teacher’s answer review' in d.find_element('id','results').text)
    select=Select(b.find_element('id','turn'))
    assert select.first_selected_option.get_attribute('value')=='1'
    select.select_by_value('0')
    assert 'Teacher’s answer review' not in b.find_element('id','results').text
    load('teacher',teacher,'duplicate-review.json')
    wait.until(lambda d:'one teacher review per answer' in d.find_element('id','status').text)
    assert not b.find_element('id','results').text
    b.find_element('id','remove-teacher').click()
    load('teacher',teacher,'unique-review.json')
    wait.until(lambda d:'Teacher’s answer review' in d.find_element('id','results').text)
    timing['phrase_questions']=[q,q]
    load('timing',timing,'ambiguous.json')
    wait.until(lambda d:'one matching reviewed answer' in d.find_element('id','status').text)
    assert not b.find_element('id','results').text
    b.find_element('id','remove-teacher').click()
    def timed_rows(total,fresh):
        return [dict(frame=i+1,draw_ms=i*250,available_ms=i*250+(800 if i<fresh else 1800),clock_error_ms=3)
                for i in range(total)]
    timing['observations']=[timed_rows(39,38),timed_rows(40,37)]
    timing['camera_summary']=[
        dict(server_sequence_through=40,frames_retrieved=39,timed_estimates=39,within_1500_ms=38),
        dict(server_sequence_through=40,frames_retrieved=40,timed_estimates=40,within_1500_ms=37)]
    timing['phrase_questions']=[
        {**q,'laptop_question_to_reply_ms':8000},
        {**q,'camera':2,'laptop_question_to_reply_ms':8001},
        {**q,'status':'cancelled','laptop_question_to_reply_ms':200},
        {**q,'status':'failed'},
        {**q,'status':'pending'}]
    load('timing',timing,'full-room.json')
    result=wait.until(lambda d:(t if '1 of 5 marked-phrase' in (t:=d.find_element('id','results').text) else None))
    for expected in ['Freshness target met','Freshness target missed','8.001 s','cancelled','failed','pending']:
        assert expected in result,result
    timing['observations'][0]=timed_rows(29,29)
    timing['camera_summary'][0]=dict(server_sequence_through=29,frames_retrieved=29,timed_estimates=29,within_1500_ms=29)
    load('timing',timing,'short.json')
    wait.until(lambda d:'Insufficient timed observations' in d.find_element('id','results').text)
    (folder/'room-timing-browser.json').write_text(json.dumps(dict(
        fixture='Constructed two-camera timing exports opened on the public review page',
        freshness_at_95_percent=True,freshness_below_95_percent=False,too_few_samples_detected=True,
        phrase_replies_within_eight_seconds=1,attempts=5,slow_reply_ms=8001,
        cancelled_failed_pending_counted=True),indent=2)+'\n')

    # Ratings belong to one answered question and one camera. A single "no"
    # requires revision even if another criterion is still uncertain.
    timing['phrase_questions']=[{**q,'turn_id':f'turn-{i}'} for i in range(4)]
    timing['phrase_questions'].extend([{**q,'turn_id':'elsewhere','camera':3-camera},{**q,'status':'failed'}])
    load('timing',timing,'coverage.json')
    reviews=[('yes','yes','yes'),('uncertain','yes','no'),('yes','uncertain','yes')]
    for i,ratings in enumerate(reviews):
        review={**teacher,'timing':{**stamp,'turn_id':f'turn-{i}'},
                'ratings':dict(zip(('evidence','change','wording'),ratings),reason='Constructed teacher judgment.'),
                'all_three_accepted':i!=0}
        load('teacher',review,f'coverage-review-{i}.json')
    summary='Accepted 1 · Needs revision 1 · Cannot judge 1 · Awaiting review 1'
    result=wait.until(lambda d:(t if summary in (t:=d.find_element('id','results').text) else None))
    assert '3 of 4 answers have a loaded review. Questions without a completed answer · 1.' in result
    for i,label in enumerate(['Accepted','Needs revision','Cannot judge','Awaiting review']):
        select.select_by_value(str(i))
        assert select.first_selected_option.text.endswith(label)
        result=b.find_element('id','results').text
        if i<3:
            assert 'Teacher’s answer review · '+label in result
    b.find_element('id','remove-teacher').click()
    wait.until(lambda d:'Awaiting review 4' in d.find_element('id','results').text)
    (folder/'review-coverage-browser.json').write_text(json.dumps(dict(
        fixture='Constructed two-camera export and three teacher review files',
        camera=camera,answered=4,reviewed=3,question_without_answer=1,outcomes=summary,
        per_question_selection=True,other_camera_excluded=True,removal_resets_coverage=True),indent=2)+'\n')
    # A reviewer can reject an unsupported numeric answer even if the other ratings pass.
    unsupported={**teacher,'review_kind':'unsupported_measurement','timing':{**stamp,'turn_id':'turn-0'},
                 'ratings':dict(evidence='yes',abstention='no',wording='yes',reason='Constructed incorrect distance.')}
    load('teacher',unsupported,'unsupported.json')
    wait.until(lambda d:'Unsupported measurement question · Needs revision' in d.find_element('id','status').text)
    assert '0 of 1 reviewed' in b.find_element('id','results').text
print('Review matching, room timing and teacher coverage passed.')
