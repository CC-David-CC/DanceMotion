"""Exercise absent, interrupted and finished camera streams through private room exports."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from urllib.parse import parse_qs,urlsplit
from PIL import Image
import requests
from audit_rehearsal_timing import score
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select,WebDriverWait

here=Path(__file__).resolve().parent
opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
with TemporaryDirectory(dir=Path.home()) as tmp, webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as browser:
    wait=WebDriverWait(browser,20)
    browser.execute_cdp_cmd('Browser.setDownloadBehavior',dict(behavior='allow',downloadPath=tmp))
    browser.get('https://arpa.net.ai/dancecoach/10/')
    Select(browser.find_element('name','camera_count')).select_by_value('2')
    browser.find_element('name','phrase').send_keys('Raise the wrist.')
    browser.find_element('name','minimum').send_keys('0.2')
    browser.find_element('css selector','#setup button').click()
    def click(name):browser.find_element('id',name).click()
    wait.until(lambda _:browser.find_element('id','create').is_displayed())
    assert browser.find_element('id','pose').is_selected()
    click('pose')  # Exercise explicit opt-out before any phone samples.
    click('create')
    params=[parse_qs(urlsplit(a.get_attribute('href')).fragment) for a in wait.until(lambda _:browser.find_elements('css selector','#views a') or None)]
    assert len(params)==2 and all(p['protocol']==['rehearsal-v2'] for p in params)
    jpeg=BytesIO()
    with Image.open(here.parents[1]/'observer/live-pose/pose.jpg') as im:
        im.thumbnail((480,480));im.save(jpeg,'JPEG')
    seq=[0,0]
    def label(slot):
        return browser.find_element('css selector',f'#views > section:nth-of-type({slot}) > p').text
    def send(slot,age=0,payload=None,timed=True,draw_ms=None):
        i=slot-1
        endpoint='https://arpa.net.ai/dancecoach/private/rooms/'+params[i]['room'][0]+'/'+str(slot)
        headers={'Authorization':'Bearer '+params[i]['key'][0]}
        stamp=draw_ms if draw_ms is not None else requests.get(endpoint+'/clock',headers=headers,timeout=8).json()['room_ms']
        stamps={'X-Draw-Room-Ms':str(stamp-age),'X-Clock-Error-Ms':'1'} if timed else {}
        requests.put(endpoint,headers={**headers,'Content-Type':'image/jpeg',**stamps},data=payload or jpeg.getvalue(),timeout=8).raise_for_status()
        seq[i]+=1
        return wait.until(lambda _: (s if (s:=label(slot)).startswith(f'Frame {seq[i]} ·') else None))
    def download(name):
        click('download-timing')
        path=Path(tmp)/'dancecoach-room-timing.json'
        wait.until(lambda _:path.exists())
        return path.rename(Path(tmp)/name)
    try:
        assert 'planned for this rehearsal' in label(2)
        no_pose=send(1)
        assert 'Enable pose estimation to measure the left wrist' in no_pose
        absent=download('absent.json')
        send(2);time.sleep(1.6);send(2);send(1)
        send(2);time.sleep(1.6);send(2)
        finished=download('finished.json')
        click('pose')
        time.sleep(.4)
        fast=send(1)
        assert 'left wrist measurable' in fast and '(within 1.5 s)' in fast,fast
        delayed=send(2,age=1800)
        assert 'left wrist measurable' in delayed and '(over 1.5 s)' in delayed,delayed
        blank=BytesIO()
        Image.new('RGB',(480,320)).save(blank,'JPEG')
        fresh_blank=send(1,payload=blank.getvalue())
        assert 'measurement unavailable' in fresh_blank and '(within 1.5 s)' in fresh_blank,fresh_blank
        unknown=send(1,payload=blank.getvalue(),timed=False)
        assert 'left wrist measurement unavailable' in unknown and 'Sampling-to-estimate delay unknown' in unknown,unknown
        progress=[browser.find_element('css selector',f'#views > section:nth-of-type({slot}) > p:nth-of-type(2)').text for slot in (1,2)]
        assert progress==[f'Through frame {seq[i]} · {2-i} timed (minimum 30) · {2-2*i} of {seq[i]} within 1.5 s (target 95%). left wrist measurable in 1 of {3-2*i} analyzed snapshots.' for i in range(2)],progress
        pose_times=download('pose-times.json')
        final_timing=json.loads(pose_times.read_text())
        bounded=[r['available_ms']-r['draw_ms']+r['clock_error_ms']
                 for camera in final_timing['observations'] for r in camera
                 if all(r[k] is not None for k in ('available_ms','draw_ms','clock_error_ms'))]
        assert len(bounded)==3 and sum(v<=1500 for v in bounded)==2,bounded
        assert [s['within_1500_ms'] for s in final_timing['camera_summary']]==[2,0]
        (here/'live-wrist-readiness-browser.json').write_text(json.dumps(dict(
            progress=progress,timely_blank=fresh_blank,disabled=no_pose,fresh=fast,delayed=delayed,blank_without_clock=unknown,
            exported_upper_bounds_ms=bounded),indent=2)+'\n')
        # Both streams carry the same scripted room-clock sample time per pair.
        expected_flags = [(False, True), (True, False), (True, True), (False, False)]
        pair_frames = []
        live_pairs = []
        clock_url = 'https://arpa.net.ai/dancecoach/private/rooms/'+params[0]['room'][0]+'/1/clock'
        for flags in expected_flags:
            stamp = requests.get(clock_url, headers={'Authorization':'Bearer '+params[0]['key'][0]}, timeout=8).json()['room_ms']
            for slot, visible in enumerate(flags, 1):
                label_text = send(slot, payload=jpeg.getvalue() if visible else blank.getvalue(), draw_ms=stamp)
                assert ('left wrist measurable' in label_text) if visible else ('measurement unavailable' in label_text), label_text
            pair_frames.append(seq.copy())
            latest=browser.find_element('id','latest-wrist-pair').text
            source={(False,True):'camera 2 only',(True,False):'camera 1 only',(True,True):'both cameras',(False,False):'neither camera'}[flags]
            assert latest.endswith(f'left wrist measurable in {source}.') and f'camera 1 frame {seq[0]} and camera 2 frame {seq[1]}' in latest, latest
            live_pairs.append(latest)
        paired = download('paired.json')
        age=lambda:browser.find_element('id','pair-receipt-age').text
        stalled=wait.until(lambda _: (text if 'either camera' in (text:=age()) else None))
        assert browser.find_element('id','latest-wrist-pair').text==live_pairs[-1]
        send(1)
        one_stalled=age()
        assert 'from camera 2.' in one_stalled,one_stalled
        send(2)
        assert age()=='',age()
        observed = json.loads(paired.read_text())['observations']
        for frames, flags in zip(pair_frames, expected_flags):
            rows = [next(r for r in camera if r['frame']==frame) for camera,frame in zip(observed,frames)]
            assert rows[0]['draw_ms']==rows[1]['draw_ms']
            assert tuple(row['wrist_measurable'] for row in rows)==flags
    finally:
        click('close')
        wait.until(lambda _:'Room closed' in browser.find_element('css selector','[role=status]').text)
    browser.get('https://arpa.net.ai/dancecoach/10/review/')
    saved={}
    for p,expected in [(pose_times,['Camera 1 · left wrist measurable in 1 of 3 analyzed snapshots.','Camera 2 · left wrist measurable in 1 of 1 analyzed snapshots.']),(absent,['Camera 2 was planned. The room received zero frames.']),
                       (finished,['Camera 1 · longest gap','Camera 2 had 2 timed snapshots strictly inside','After camera 1’s final received frame 2, camera 2 supplied 2 later timed snapshots'])]:
        record=json.loads(p.read_text())
        assert record['planned_camera_count']==2 and record['protocol']=='rehearsal-v2'
        browser.find_element('id','timing').send_keys(str(p))
        text=wait.until(lambda _: (s if all(e in (s:=browser.find_element('id','results').text) for e in expected) else None))
        audit=score(p)
        assert not audit['timing_gates_passed']
        if p==absent:
            assert not audit['cameras'][1]['passed'] and 'zero frames' in audit['cameras'][1]['reason']
        saved[p.stem]=dict(audited_cameras=audit['cameras'],incoming=record['incoming_at_export'],coverage=[line for line in text.splitlines() if any(e in line for e in expected)])
    (here/'camera-coverage-browser.json').write_text(json.dumps(saved,indent=2)+'\n')
    print(saved)
    browser.find_element('id','timing').send_keys(str(paired))
    def closest(row, others):
        distances=[]
        if row['draw_ms'] is not None:
            for other in others:
                if other['draw_ms'] is None:continue
                bound=abs(row['draw_ms']-other['draw_ms'])+row['clock_error_ms']+other['clock_error_ms']
                if bound<=250:distances.append((bound,other['frame']))
        distances.sort()
        if distances and (len(distances)==1 or distances[0][0]!=distances[1][0]):return distances[0][1]
    left,right=observed
    pairs=[(a,b) for a in left for b in right if closest(a,right)==b['frame'] and closest(b,left)==a['frame']]
    assert all(any([a['frame'],b['frame']]==frames for a,b in pairs) for frames in pair_frames)
    flags=[(a.get('wrist_measurable'),b.get('wrist_measurable')) for a,b in pairs]
    totals=[flags.count(pair) for pair in [(True,True),(True,False),(False,True),(False,False)]]
    expected='{} both cameras, {} camera 1 only, {} camera 2 only, {} neither.'.format(*totals)
    result=wait.until(lambda _: next((p.text for p in browser.find_elements('css selector','#results p') if p.text.startswith('Paired left') and expected in p.text),None))
    example=next(p.text for p in browser.find_elements('css selector','#results p') if 'Only camera' in p.text)
    assert any(f"Camera 1 frame {a['frame']} and camera 2 frame {b['frame']}" in example and
               f"Only camera {1 if a['wrist_measurable'] else 2}" in example for a,b in pairs
               if (a['wrist_measurable'],b['wrist_measurable']) in [(True,False),(False,True)])
    (here/'private-room-wrist-pairs.json').write_text(json.dumps(dict(
        method='Pose JPEG or blank JPEG submitted to each private camera endpoint with scripted shared room-clock sample times. Browser ran pose inference and exported the observations.',
        protocol=record['protocol'],receipt_timeout=dict(both=stalled,one=one_stalled,recovered=True),live_pairs=live_pairs,frames=pair_frames,observed_flags=expected_flags,review=result,example=example),indent=2)+'\n')
