"""Test the deployed capture-to-chat path with a controlled, filmed camera feed."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import argparse
import hashlib
import json
import re
from pathlib import Path
import subprocess
import tempfile
import time

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select,WebDriverWait

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--simulated',action='store_true',help='Use front and oblique views of a single realized right raise.')
parser.add_argument('--save-public-example',action='store_true',help='Save the scripted simulation exports for the public replay.')
parser.add_argument('--interrupt-retry',action='store_true',help='Take the primary sender offline during the retry, then reconnect it.')
parser.add_argument('--save-gap-example',action='store_true',help='Save only the verified synthetic gap frames for the public replay.')
parser.add_argument('--correct-phone-end',action='store_true',help='Mark the original end early on the phone, retap it and verify the exported correction offline.')
parser.add_argument('--identity-revision',action='store_true',help='Test changing the reviewer identity judgment after a comparison.')
parser.add_argument('--one-phone',action='store_true',help='Run only the front simulated phone, then verify the saved comparison.')
parser.add_argument('--two-phone-wrist-review',action='store_true',help='Check disputed original and retry wrists with both simulated senders.')
parser.add_argument('--verify-pair-review',action='store_true',help='Archive and score a new two-camera synthetic v2 review.')
args=parser.parse_args()
if args.verify_pair_review and (not args.simulated or any(value for key,value in vars(args).items()
        if key not in ('simulated','verify_pair_review'))):
    parser.error('Use --verify-pair-review with --simulated alone.')
wrist_review=args.one_phone or args.two_phone_wrist_review
if args.one_phone and args.two_phone_wrist_review:parser.error('Choose one sender configuration.')
if wrist_review and (not args.simulated or any([args.identity_revision,args.correct_phone_end,args.interrupt_retry,args.save_public_example,args.save_gap_example])):
    parser.error('Use --one-phone with --simulated alone.')
sender_count=1 if args.one_phone else 2
if args.identity_revision and (not args.simulated or args.save_public_example or args.correct_phone_end or args.interrupt_retry):
    parser.error('The identity correction test uses --simulated alone.')
if args.correct_phone_end and (not args.simulated or args.save_public_example or args.interrupt_retry):
    parser.error('Use --correct-phone-end with --simulated alone.')
phone_reference=args.save_public_example or args.correct_phone_end or args.verify_pair_review
if args.save_gap_example and not args.interrupt_retry:
    parser.error('The gap example requires --simulated --interrupt-retry.')
if args.interrupt_retry and (not args.simulated or args.save_public_example):
    parser.error('Use --interrupt-retry with --simulated and a separate evidence output.')
simulated=args.simulated
if args.save_public_example and not simulated:
    parser.error('The public example uses the synthetic two-view recording.')
side='right' if simulated else 'left'
source=here.parents[1]/'site/10/raise-right-two-views.mp4' if simulated else here.parents[1]/'site/9/jacks.mp4'
prefix='simulated-' if simulated else ''
if args.verify_pair_review: prefix+='v2-pair-'
if args.interrupt_retry: prefix+='interrupted-'
if args.correct_phone_end: prefix+='corrected-'
with ExitStack() as stack:
    work=Path(stack.enter_context(tempfile.TemporaryDirectory(dir=Path.home())))
    # A lowered-wrist still for 14 seconds, then the filmed movement repeated.
    feeds=[]
    for i in range(sender_count if simulated else 1):
        feed=work/f'performance-{i}.y4m'
        crop=f'crop=320:320:0:{320*i},' if simulated else ''
        subprocess.run(['ffmpeg','-v','error','-stream_loop','-1','-i',str(source),'-vf',
            crop+'fps=10,tpad=start_duration=14:start_mode=clone,format=yuv420p','-t','34',str(feed)],check=True)
        feeds.append(feed)
    def device(feed=None):
        options=webdriver.ChromeOptions()
        for flag in ('--headless=new','--no-sandbox','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream'):
            options.add_argument(flag)
        if feed: options.add_argument('--use-file-for-fake-video-capture='+str(feed))
        return stack.enter_context(webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options))
    viewer=device()
    phones=[device(feeds[0])]
    if sender_count==2:phones.append(device(feeds[-1]))
    viewer.execute_cdp_cmd('Browser.setDownloadBehavior',dict(behavior='allow',downloadPath=str(work)))
    viewer.get('https://arpa.net.ai/dancecoach/10/')
    Select(viewer.find_element('name','camera_count')).select_by_value(str(sender_count))
    Select(viewer.find_element('name','side')).select_by_value(side)
    for field,value in [('phrase',f'Lift the {side} wrist during the retry.'),('minimum','0.15'),
                        ('uncertainty','0.03'),('basis','Scripted comparison tolerance for camera-pipeline testing.')]:
        viewer.find_element('name',field).send_keys(value)
    def click(selector): viewer.find_element('css selector',selector).click()
    click('#setup button')
    wait=WebDriverWait(viewer,40,poll_frequency=.1)
    wait.until(lambda d:'rehearsal=1' in d.current_url)
    assert viewer.find_element('id','pose').is_selected()
    click('#create')
    try:
        links=wait.until(lambda d:d.find_elements('css selector','#views a'))
        for phone,link in zip(phones,links,strict=True): phone.get(link.get_attribute('href'))
        assert viewer.find_element('id','begin-original').is_displayed()
        start=time.monotonic()
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda phone:phone.find_element('id','start').click(),phones))
        def statuses():
            return [e.text for e in viewer.find_elements('css selector','#views > section > p:first-of-type')]
        wait.until(lambda _:len(statuses())==sender_count and all('visible arm landmarks' in msg for msg in statuses()))
        if phone_reference:
            sender=phones[0]
            sender.execute_cdp_cmd('Browser.setDownloadBehavior',dict(behavior='allow',downloadPath=str(work)))
            sender.find_element('css selector','#camera details summary').click()
        def mark(which,duration):
            if phone_reference:
                sender.find_element('id','reference-dancer').send_keys('Simulated dancer')
                sender.find_element('id','reference-cue').send_keys('Scripted phrase start')
                sender.find_element('id','mark-reference').click()
            click('#begin-'+which)
            if which=='retry' and args.interrupt_retry:
                time.sleep(1.5)
                primary=phones[0]
                primary.execute_cdp_cmd('Network.enable',{})
                def connected(online):
                    primary.execute_cdp_cmd('Network.emulateNetworkConditions',dict(
                        offline=not online,latency=0,downloadThroughput=-1,uploadThroughput=-1))
                connected(False)
                try:
                    time.sleep(2.5)
                finally:
                    connected(True)
                time.sleep(duration-4)
            elif args.correct_phone_end and which=='original':
                time.sleep(2)
                sender.find_element('id','mark-reference').click()
                time.sleep(duration-2)
            else:
                time.sleep(duration)
            if phone_reference:
                button='retap-reference' if args.correct_phone_end and which=='original' else 'mark-reference'
                sender.find_element('id',button).click()
            click('#end-interval')
            return wait.until(lambda d:(s if which+' · camera' in (s:=d.find_element('id','interval-note').text) else None))
        original=mark('original',5)
        assert ('Camera 2 paired on' in original)==(sender_count==2) and f'visible {side} wrist' in original,original
        def ask(q):
            form=viewer.find_element('id','phrase-chat')
            n=len(viewer.find_elements('css selector','#phrase-answers article'))
            form.find_element('tag name','textarea').send_keys(q)
            form.find_element('tag name','button').click()
            def answered(driver):
                items=driver.find_elements('css selector','#phrase-answers article')
                if len(items)>n:return items[-1]
                status=driver.find_element('id','phrase-status').text
                if status and 'Reading' not in status: raise RuntimeError(status)
                return None
            article=wait.until(answered)
            return article,article.find_element('tag name','p').text
        article,original_answer=ask(f'Which camera and frame showed the highest sampled {side} wrist in the original? Show the evidence.')
        article.find_element('xpath','.//button[starts-with(text(),"Replay original")]').click()
        wait.until(lambda d:'original' in d.find_element('id','interval-caption').text)
        if wrist_review:
            timing_details=article.find_element('xpath','.//summary[text()="Answer and evidence timing"]')
            timing_details.click()
            assert 'Laptop reply delay' in article.text and 'before the server answered' in article.text
            click('#original-wrist-disputed')
            article,baseline_limit=ask('Which frame showed the highest original right wrist after my correction?')
            assert not article.find_elements('xpath','.//button[starts-with(text(),"Inspect original peak")]')
            assert any(word in baseline_limit.lower() for word in ('wrong','disputed','incorrect','unavailable','cannot')),baseline_limit
        # Start the retry within the moving portion, even if the first model call was slow.
        phase=(time.monotonic()-start)%34
        if phase<16 or phase>26: time.sleep((16-phase)%34)
        retry=mark('retry',6)
        Select(viewer.find_element('id','view-status')).select_by_value('setup')
        if wrist_review:
            assert viewer.find_element('id','original-wrist-disputed').is_selected()
            article,baseline_comparison=ask('Did the retry achieve the requested wrist change?')
            assert 'original overlay' in baseline_comparison and 'wrong wrist' in baseline_comparison,baseline_comparison
            assert not article.find_elements('xpath','.//button[starts-with(text(),"Inspect original peak")]')
            article.find_element('xpath','.//button[starts-with(text(),"Replay original")]').click()
            click('#original-wrist-disputed')
        else:
            assert original_answer in viewer.find_element('id','phrase-answers').text
        assert ('Camera 2 paired on' in retry)==(sender_count==2),retry
        article,answer=ask(f'Did the {side} wrist reach the requested increase on the retry? Compare both sampled peaks and cite both intervals.')
        for name in ('original','retry'):
            article.find_element('xpath',f'.//button[starts-with(text(),"Replay {name}")]').click()
            wait.until(lambda d:name in d.find_element('id','interval-caption').text)
        assert 'projected arm lengths' in answer and 'original' in answer and 'retry' in answer,answer
        if wrist_review:
            assert len(links)==sender_count and viewer.find_element('id','stereo-tools').is_displayed()==(sender_count==2)
            article,limit=ask('How many centimeters higher did my right wrist rise in the retry?')
            assert 'calibrated' in limit.lower() and 'centimeters' in limit,limit
            click('#retry-wrist-disputed')
            click('#identity-history summary')
            assert 'wrong wrist' in viewer.find_element('id','identity-history').text
            article,disputed=ask('Did I make the change you asked for on the retry?')
            assert 'wrong wrist' in disputed and 'cannot be established' in disputed,disputed
            assert not article.find_elements('xpath','.//button[starts-with(text(),"Inspect retry peak")]')
            article.find_element('xpath','.//button[starts-with(text(),"Replay retry")]').click()
            wait.until(lambda d:'retry' in d.find_element('id','interval-caption').text)
            click('#retry-wrist-disputed')
            article,restored=ask('Compare my right wrist height again after withdrawing the objection.')
            assert 'projected arm lengths' in restored and 'wrong wrist' not in restored,restored
            click('#include-transcript')
            click('#download-timing')
            timing_file=work/'dancecoach-room-timing.json'
            wait.until(lambda _:timing_file.is_file())
            log=json.loads(timing_file.read_text())
            assert log['planned_camera_count']==sender_count
            assert (log['incoming_at_export'][1]>0)==(sender_count==2)
            assert bool(log['observations'][1])==(sender_count==2)
            for turn in log['phrase_questions']:
                assert turn['camera']==1 and turn['status']=='answered'
            first=log['phrase_questions'][0]['evidence'][0]
            peak=first['sampled_peak']
            samples={r['frame']:r for r in log['observations'][0]}
            elapsed=samples[first['last_frame']]['draw_ms']-samples[peak['frame']]['draw_ms']
            assert elapsed>0
            for moment in ('age_at_server_question_ms','age_at_server_answer_ms'):
                assert abs(peak[moment]-first[moment]-elapsed)<.01
            for i,interval in [(2,'original'),(5,'retry')]:
                disputed_event=next(e for e in log['phrase_questions'][i]['evidence'] if e['interval']==interval)
                assert disputed_event['sampled_peak'] is None
            expected=[original_answer,baseline_limit,baseline_comparison,answer,limit,disputed,restored]
            assert [r['current'] for r in log['phrase_questions'][0]['later_original_wrist_reviews']]==[True,False]
            assert log['phrase_questions'][2]['original_wrist_disputed']
            assert [r['current'] for r in log['phrase_questions'][3]['later_wrist_reviews']]==[True,False]
            assert log['phrase_questions'][-2]['retry_wrist_disputed']
            assert not log['phrase_questions'][-1]['retry_wrist_disputed']
            assert [q['dialogue']['answer'] for q in log['phrase_questions']]==expected
            click('#close')
            viewer.get('https://arpa.net.ai/dancecoach/10/review/')
            viewer.execute_cdp_cmd('Network.enable',{})
            viewer.execute_cdp_cmd('Network.emulateNetworkConditions',dict(offline=True,latency=0,downloadThroughput=0,uploadThroughput=0))
            viewer.find_element('id','timing').send_keys(str(timing_file))
            wait.until(lambda _:len(Select(viewer.find_element('id','turn')).options)==len(expected))
            for i,response in enumerate(expected):
                Select(viewer.find_element('id','turn')).select_by_value(str(i))
                assert response in viewer.find_element('id','results').text
            assert 'sampled peak frame '+str(peak['frame'])+' · age at server question' in viewer.find_element('id','results').text
            case='one-phone-rehearsal' if args.one_phone else 'two-phone-wrist-review'
            output=here/case/log['phrase_questions'][0]['turn_id']
            output.mkdir(parents=True,exist_ok=True)
            (output/timing_file.name).write_bytes(timing_file.read_bytes())
            evidence=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),original=original,retry=retry,
                          answers=expected,offline_turns=len(expected),two_intervals_replayed=True,second_camera_frames=log['incoming_at_export'][1],
                          timing_file=str((output/timing_file.name).relative_to(here)))
            (here/(case+'-browser.json')).write_text(json.dumps(evidence,indent=2)+'\n')
            print(original,retry,answer,limit,sep='\n')
            raise SystemExit(0)
        if args.identity_revision:
            rubric=article.find_element('tag name','form')
            if not rubric.is_displayed():
                rubric.find_element('xpath','ancestor::details[1]/summary').click()
            for field in ('evidence','change','wording'):
                Select(rubric.find_element('name',field)).select_by_value('uncertain')
            rubric.find_element('name','reason').send_keys('Scripted replay check.')
            rubric.find_element('css selector','[data-include-images]').click()
            rubric.find_element('css selector','input[type=submit]').click()
            review_path=work/'dancecoach-answer-review.json'
            wait.until(lambda _:review_path.is_file())
            who=Select(viewer.find_element('id','performer-status'))
            who.select_by_value('uncertain')
            archive=viewer.find_element('id','identity-history')
            archive.find_element('tag name','summary').click()
            assert answer in archive.text and 'I cannot tell' in archive.text
            assert not archive.find_elements('tag name','form')
            archive.find_element('xpath','.//button[starts-with(text(),"Replay retry")]').click()
            wait.until(lambda d:'retry' in d.find_element('id','interval-caption').text)
            uncertain,withheld=ask('Can you tell whether this dancer made the requested change?')
            assert 'The reviewer could not establish that both phrases show the same dancer.' in withheld,withheld
            who.select_by_value('same')
            confirmed,restored=ask('Now compare the same dancer with the original requested wrist change.')
            assert 'projected arm lengths' in restored and 'retry' in restored,restored
            for name in ('original','retry'):
                confirmed.find_element('xpath',f'.//button[starts-with(text(),"Replay {name}")]').click()
                wait.until(lambda d:name in d.find_element('id','interval-caption').text)
            click('#download-timing')
            file=work/'dancecoach-room-timing.json'
            wait.until(lambda _:file.exists())
            log=json.loads(file.read_text())
            assert all('dialogue' not in turn for turn in log['phrase_questions'])
            file.rename(work/'timing-only.json')
            click('#include-transcript')
            click('#download-timing')
            wait.until(lambda _:file.exists())
            log=json.loads(file.read_text())
            assert [turn['dialogue']['answer'] for turn in log['phrase_questions']]==[original_answer,answer,withheld,restored]
            revisions=log['phrase_questions'][1]['later_identity_reviews']
            assert [r['current'] for r in revisions]==['uncertain','same']
            assert log['phrase_questions'][-1]['performer_status']=='same'
            evidence=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),camera_summary=log['camera_summary'],
                          answers=[answer,withheld,restored],camera=1,side=side,identity_revisions=revisions,
                          turns=log['phrase_questions'],historical_retry_replayed=True,current_intervals_replayed=True)
            click('#close')
            viewer.get('https://arpa.net.ai/dancecoach/10/review/')
            viewer.execute_cdp_cmd('Network.enable',{})
            viewer.execute_cdp_cmd('Network.emulateNetworkConditions',dict(offline=True,latency=0,downloadThroughput=0,uploadThroughput=0))
            for key,path in [('timing',file),('teacher',review_path)]:
                viewer.find_element('id',key).send_keys(str(path))
            panels=wait.until(lambda d:d.find_elements('css selector','.saved-phrase'))
            assert len(panels)==2
            summary=viewer.find_element('id','results').text
            assert answer in summary and 'unreviewed → uncertain → same' in summary,summary
            assert 'Interval overlap' not in summary
            for panel in panels:
                name=panel.get_attribute('data-interval')
                panel.find_element('xpath',f'.//button[text()="Inspect {name} peak"]').click()
                event=next(e for e in json.loads(review_path.read_text())['intervals'] if e['id']==name)
                wait.until(lambda _:panel.find_element('tag name','canvas').get_attribute('aria-label')==f'Camera 1 frame {event["peak_frame"]}')
            select=Select(viewer.find_element('id','turn'))
            assert len(select.options)==4
            for i,expected in ((2,withheld),(3,restored)):
                select.select_by_value(str(i))
                assert expected in viewer.find_element('id','results').text
                jump=viewer.find_element('xpath','//button[starts-with(text(),"Open saved retry images")]')
                jump.click()
                assert viewer.switch_to.active_element.get_attribute('data-interval')=='retry'
            evidence['opt_in_transcript']=dict(default_omits_dialogue=True,turns_reopened=4,offline_retry_jumps=2)
            archive=here/'identity-revision-rehearsal'
            archive.mkdir(exist_ok=True)
            for data in (file,review_path):
                (archive/data.name).write_bytes(data.read_bytes())
            evidence['offline_without_phone_reference']=dict(historical_identity_shown=True,both_cited_peaks_replayed=True,
                independent_interval_overlap_scored=False)
            (here/'identity-revision-browser.json').write_text(json.dumps(evidence,indent=2)+'\n')
            run_archive=archive/'runs'/log['phrase_questions'][1]['turn_id']
            run_archive.mkdir(parents=True,exist_ok=True)
            for data in (file,review_path,here/'identity-revision-browser.json'):
                (run_archive/data.name).write_bytes(data.read_bytes())
            print(withheld,restored,sep='\n')
            raise SystemExit(0)
        if args.interrupt_retry:
            wait.until(lambda d:'until the next recorded camera sample' in d.find_element('id','interval-caption').text)
        peak_citations=[]
        for name in ('original','retry'):
            button=article.find_element('xpath',f'.//button[starts-with(text(),"Inspect {name} peak")]')
            frame=int(button.text.split()[-1])
            assert f'frame {frame})' in answer,answer
            button.click()
            wait.until(lambda d:f'camera 1 · frame {frame} ·' in d.find_element('id','interval-caption').text)
            peak_citations.append(dict(interval=name,frame=frame))
        if args.interrupt_retry:
            live_gap=article.find_element('css selector','.gap-replay')
            live_gap.find_element('tag name','button').click()
            wait.until(lambda _: 'Camera 2 frame' in live_gap.text)
            live_slider=live_gap.find_element('tag name','input')
            wait.until(lambda _:live_slider.get_attribute('value')==live_slider.get_attribute('max'))
        rubric=article.find_element('tag name','form')
        if not rubric.is_displayed():
            rubric.find_element('xpath','ancestor::details[1]/summary').click()
        for field in ('evidence','change','wording'):
            Select(rubric.find_element('name',field)).select_by_value('uncertain')
        rubric.find_element('name','reason').send_keys('Scripted media export check.')
        include=rubric.find_element('css selector','[data-include-images]')
        assert not include.is_selected()
        review_path=work/'dancecoach-answer-review.json'
        def download_review():
            rubric.find_element('css selector','input[type=submit]').click()
            wait.until(lambda _:review_path.exists())
            return json.loads(review_path.read_text())
        assert 'replay_media' not in download_review()
        review_path.rename(work/'metadata-only.json')
        include.click()
        saved=download_review()
        media=saved['replay_media']
        keys={f['image'] for interval in media['intervals'].values() for f in interval['frames']}
        keys.update(f['companion']['image'] for interval in media['intervals'].values() for f in interval['frames'] if 'companion' in f)
        keys.update(f['image'] for interval in media['intervals'].values()
                    for gap in interval.get('gaps',[]) for f in gap['frames'])
        assert keys==set(media['images'])
        if phone_reference:
            sender.find_element('id','save-reference').click()
            wait.until(lambda _:(work/'dancecoach-reference-times.json').is_file())
        click('#download-timing')
        file=work/'dancecoach-room-timing.json'
        wait.until(lambda _:file.is_file())
        log=json.loads(file.read_text())
        assert len(log['phrase_questions'])==2 and all(v['timed_estimates']>=10 for v in log['camera_summary'])
        assert log['pose_producers'] and all(q['status']=='answered' for q in log['phrase_questions'])
        result=viewer.find_element('id','interval-result').text
        matched=re.search(r'Difference ([+-]?[\d.]+) projected arm lengths.*?snapshots: (\d+)/(\d+) original, (\d+)/(\d+) retry',result)
        assert matched,result
        change=float(matched[1])
        counts=list(map(int,matched.groups()[1:]))
        if args.interrupt_retry:
            interrupted=next(e for e in saved['intervals'] if e['id']=='retry')
            assert interrupted['max_sample_gap_s']>1.5,interrupted
            assert 'gap between samples' in result and 'uncertain' in answer,(result,answer)
        else:
            assert change>.18,result
        assert min(counts)>0,result
        complete=counts[0]==counts[1] and counts[2]==counts[3]
        expected='meets' if complete and 'gap between samples' not in result else 'uncertain'
        assert expected in result and expected in answer,(result,answer)
        evidence=dict(fixture=('Two independent Chromium senders playing front and oblique views of one actuated MuJoCo right raise. Skinned mesh rasterized with Blender calibration, independent webcam start times.' if simulated else 'Two independent Chromium capture pages using the same file-backed webcam, with separate start times. One filmed viewpoint. No injected landmarks or snapshot uploads.'),
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),camera_input_sha256=[hashlib.sha256(path.read_bytes()).hexdigest() for path in (feeds[0],feeds[-1])],
            original=original,retry=retry,comparison=result,answers=[original_answer,answer],both_citations_replayed=True,peak_citations=peak_citations,
            camera_summary=log['camera_summary'],pose_producers=log['pose_producers'],
            questions=[{key:q[key] for key in ('camera','producer','evidence','laptop_question_to_reply_ms')} for q in log['phrase_questions']])
        if args.interrupt_retry:
            first,last=interrupted['first_frame'],interrupted['last_frame']
            primary=[r for r in log['observations'][0] if first<=r['frame']<=last]
            left,right=max(zip(primary,primary[1:]),key=lambda pair:pair[1]['draw_ms']-pair[0]['draw_ms'])
            between=[r['frame'] for r in log['observations'][1]
                     if left['draw_ms']+left['clock_error_ms']<r['draw_ms']-r['clock_error_ms']
                     and r['draw_ms']+r['clock_error_ms']<right['draw_ms']-right['clock_error_ms']]
            gap=next(g for g in media['intervals']['retry']['gaps'] if g['first']==left['frame'] and g['last']==right['frame'])
            assert between and between==[f['frame'] for f in gap['frames']]
            cited,coverage_answer=ask('During the retry dropout, how many snapshots did the other camera record between the missing view’s samples? Give its camera number and first and last frame numbers.')
            for expected_number in (2,len(between),between[0],between[-1]):
                assert re.search(rf'\b{expected_number}\b',coverage_answer),coverage_answer
            assert cited.find_element('css selector','.gap-replay button').is_displayed()
            evidence['gap_follow_up']=coverage_answer
            evidence['interruption']=dict(primary=1,offline_s=2.5,bracketing_frames=[left['frame'],right['frame']],
                sample_gap_s=interrupted['max_sample_gap_s'],other_camera_frames_inside_gap=between)
        if simulated:
            import base64
            import io
            import numpy as np
            from PIL import Image
            # Match the raw cited image to the archived front panel after inference.
            # Nearly identical source states can be ambiguous under webcam recompression.
            rgb=subprocess.check_output(['ffmpeg','-v','error','-i',str(source),'-vf','crop=320:320:0:0',
                '-f','rawvideo','-pix_fmt','rgb24','-'])
            reference=np.frombuffer(rgb,np.uint8).reshape(-1,320,320,3).astype(np.float32)
            calibration,= (here.parents[1]/'motiongpt/standing-set/raise-right').glob('*body0.9*-scaled-gains/blender-views/calibration-and-joints.json')
            views=json.loads(calibration.read_text())['views']
            joints=np.asarray(views['front']['pixels'])[::10,[17,19,21]]
            assert len(reference)==len(joints)
            heights=(joints[:,0,1]-joints[:,2,1])/np.linalg.norm(np.diff(joints,axis=1),axis=2).sum(axis=1)
            evidence['peak_projection_check']={}
            for event in saved['intervals']:
                seq=event['peak_frame']
                matched_frames={}
                for row in media['intervals'][event['id']]['frames']:
                    data=base64.b64decode(media['images'][row['image']].split(',')[1])
                    im=np.array(Image.open(io.BytesIO(data)).convert('RGB').resize((320,320)),dtype=np.float32)
                    matched_frames[row['frame']]=np.mean(abs(reference-im),axis=(1,2,3))
                errors=matched_frames[seq]
                best=int(errors.argmin())
                near=heights[errors<=errors.min()+.25]
                evidence['peak_projection_check'][event['id']]=dict(camera_frame=seq,
                    max_truth_among_nearest_source_frames=float(max(heights[e.argmin()] for e in matched_frames.values())),
                    max_nearest_image_difference=float(max(e.min() for e in matched_frames.values())),
                    nearest_video_frame_zero_based=best,image_mean_absolute_difference=float(errors[best]),
                    estimated_arm_lengths=event['projected_arm_lengths_at_peak'],nearest_projected_truth=float(heights[best]),
                    truth_range_within_quarter_rgb_level_of_best=[float(near.min()),float(near.max())])
            evidence['calibration_file']=str(calibration.relative_to(here.parents[1]))
            evidence['motion_sha256']=hashlib.sha256((calibration.parents[1]/'motion.npz').read_bytes()).hexdigest()
        (here/(prefix+'two-camera-performance-browser.json')).write_text(json.dumps(evidence,indent=2)+'\n')
        print(result)
    finally:
        if viewer.find_elements('id','close'):click('#close')

    # The room is closed. Import the exported review and verify replay with networking disabled.
    reference=work/'reference.json'
    reference.write_text(json.dumps(dict(protocol=log['protocol'],room_id=log['room_id'],camera=1,
        marks=[dict(boundary=label,room_ms=1000*(i+1)) for i,label in enumerate(
            ('original start','original end','retry start','retry end'))])))
    if phone_reference:
        reference=work/'dancecoach-reference-times.json'
    viewer.get('https://arpa.net.ai/dancecoach/10/review/')
    viewer.execute_cdp_cmd('Network.enable',{})
    viewer.execute_cdp_cmd('Network.emulateNetworkConditions',dict(offline=True,latency=0,downloadThroughput=0,uploadThroughput=0))
    for field,path in [('reference',reference),('timing',file),('teacher',review_path)]:
        viewer.find_element('id',field).send_keys(str(path))
    panels=wait.until(lambda d:(items if len(items:=d.find_elements('css selector','#results section'))>=2 else None))
    corrected_overlap=None
    if args.correct_phone_end:
        correction,=json.loads(reference.read_text())['boundary_revisions']
        assert correction['replacement']['boundary']=='original end'
        corrected_overlap=viewer.find_element('xpath','//p[starts-with(text(),"Same cited frames scored against first taps")]').text
        assert 'below the 70% criterion' in corrected_overlap and 'met the 70% criterion' in corrected_overlap,corrected_overlap
    cue_results={}
    for peak in peak_citations:
        name=peak['interval']
        panel=next(e for e in panels if e.find_element('tag name','h3').text=='Saved '+name+' camera images')
        panel.find_element('xpath',f'.//button[text()="Inspect {name} peak"]').click()
        imgs=panel.find_elements('tag name','canvas')
        wait.until(lambda _:imgs[0].get_attribute('aria-label')=='Camera 1 frame '+str(peak['frame']))
        f=next(f for f in media['intervals'][name]['frames'] if f['frame']==peak['frame'])
        def pixels_match(canvas,data):
            return viewer.execute_async_script('''
                const [actual,data,done]=arguments;
                const bytes=Uint8Array.from(atob(data.split(',')[1]),c=>c.charCodeAt(0));
                createImageBitmap(new Blob([bytes],{type:'image/jpeg'})).then(bitmap=>{
                  const ref=document.createElement('canvas');ref.width=bitmap.width;ref.height=bitmap.height;
                  ref.getContext('2d').drawImage(bitmap,0,0);bitmap.close();
                  done(ref.toDataURL()===actual.toDataURL());
                }).catch(()=>done(false));
            ''',canvas,data)
        assert pixels_match(imgs[0],media['images'][f['image']])
        row=next((i for i,f in enumerate(media['intervals'][name]['frames']) if f.get('companion')),None)
        assert row is not None
        slider=panel.find_element('css selector','input[type=range]')
        viewer.execute_script("arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event('input'))",slider,row)
        companion=media['intervals'][name]['frames'][row]['companion']
        wait.until(lambda _:imgs[1].get_attribute('aria-label')=='Camera 2 frame '+str(companion['frame']))
        assert pixels_match(imgs[1],media['images'][companion['image']])
        if args.interrupt_retry and name=='retry':
            saved_gap=panel.find_element('css selector','.gap-replay')
            saved_gap.find_element('tag name','button').click()
            final=gap['frames'][-1]
            wait.until(lambda _:saved_gap.find_element('tag name','canvas').get_attribute('aria-label')=='Camera 2 frame '+str(final['frame']))
            assert pixels_match(saved_gap.find_element('tag name','canvas'),media['images'][final['image']])
            captured=media['intervals'][name]['frames']
            i=next(i for i in range(len(captured)-1) if captured[i+1]['time_s']-captured[i]['time_s']>1.5)
            viewer.execute_script("arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event('input'))",slider,i)
            wait.until(lambda _: 'until the next recorded camera sample' in panel.text)
        if args.verify_pair_review and name=='retry':
            form=panel.find_element('xpath','.//summary[text()="Review dancer identity in these two images"]/parent::details')
            assert form.is_displayed()
            form.find_element('tag name','summary').click()
            fields=form.find_elements('tag name','select')
            for field,choice in zip(fields,['Same dancer','Cannot tell','Cannot tell'],strict=True):
                Select(field).select_by_value(choice)
            form.find_element('tag name','button').click()
            pair_path=work/'dancecoach-pair-review.json'
            wait.until(lambda _:pair_path.is_file())
            from score_intervals import score
            judgment=json.loads(pair_path.read_text())
            assert saved['protocol']==log['protocol']==judgment['protocol']=='rehearsal-v2'
            scored=score(log,json.loads(reference.read_text()),2,judgment)
            assert scored['companion_evidence']['passed'],scored
            archive=here/'v2-pair-rehearsals'/log['room_id']
            archive.mkdir(parents=True,exist_ok=False)
            for artifact in (file,reference,review_path,pair_path):
                (archive/artifact.name).write_bytes(artifact.read_bytes())
            (archive/'scored.json').write_text(json.dumps(dict(source='Synthetic webcams and scripted reviewer selections',**scored),indent=2)+'\n')
            print('Saved',archive,flush=True)
        panel.find_element('xpath','.//summary[text()="Locate a visible cue"]').click()
        visible=panel.find_element('xpath','.//button[text()="Mark cue visible"]')
        assert not visible.is_enabled()
        first_two=media['intervals'][name]['frames'][:2]
        for i,button in enumerate(['Mark cue absent','Mark cue visible']):
            viewer.execute_script("arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event('input'))",slider,i)
            wait.until(lambda _:imgs[0].get_attribute('aria-label')=='Camera 1 frame '+str(first_two[i]['frame']))
            marker=panel.find_element('xpath',f'.//button[text()="{button}"]')
            wait.until(lambda _:marker.is_enabled())
            marker.click()
            if i==0: assert not visible.is_enabled()
        text=visible.find_element('xpath','../p[last()]').text
        a,b,p=[next(r for r in log['observations'][0] if r['frame']==seq)
               for seq in [first_two[0]['frame'],first_two[1]['frame'],peak['frame']]]
        low=0 if p==b else p['draw_ms']-b['draw_ms']-p['clock_error_ms']-b['clock_error_ms']
        high=0 if p==a else p['draw_ms']-a['draw_ms']+p['clock_error_ms']+a['clock_error_ms']
        assert f'{low/1000:.3f} to {high/1000:.3f} s' in text,text
        cue_results[name]=text
    (here/(prefix+'saved-replay-browser.json')).write_text(json.dumps(dict(fixture=evidence['fixture'],
        review_metadata_only_by_default=True,room_closed_before_replay=True,offline_after_review_page_load=True,
        scripted_reference_marks=True,corrected_overlap=corrected_overlap,scripted_visible_cue_selections=cue_results,counts={k:len(v['frames']) for k,v in media['intervals'].items()},
        unique_jpegs=len(keys),peak_citations=peak_citations,paired_images_verified=True),indent=2)+'\n')

    if args.correct_phone_end:
        archive=here/'corrected-phone-rehearsal'
        archive.mkdir(exist_ok=True)
        for path in (file,reference,review_path):
            (archive/path.name).write_bytes(path.read_bytes())

    if args.save_public_example:
        example=here.parents[1]/'site/10/review/simulated-raise.json'
        example.write_text(json.dumps([log,json.loads(reference.read_text()),saved],separators=(',',':'))+'\n')

    if args.save_gap_example:
        example=here.parents[1]/'site/10/camera-gap'
        example.mkdir(exist_ok=True)
        data=dict(gap=gap,images={f['image']:media['images'][f['image']] for f in gap['frames']},
                  camera=2,question='What did the other camera record during the retry dropout?',
                  answer=evidence['gap_follow_up'],comparison=answer,source_sha256=evidence['source_sha256'])
        (example/'retry.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
