"""Exercise pose clarification, selected-frame evidence and withholding across dancers."""
import hashlib
import json
import subprocess
import sys
from PIL import Image
from tempfile import TemporaryDirectory
from pathlib import Path

import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait

root=Path(__file__).resolve().parents[2]
base='https://arpa.net.ai/dancecoach'
crossing='--crossing' in sys.argv
source=root/'evidence/page9'/('crossing' if crossing else 'moving-pair')
def performer(points,frame):
    shoulders=[points[key] for key in ('left_shoulder','right_shoulder')]
    if not crossing:
        return 'left' if max(x for x,_ in shoulders)<.5 else 'right' if min(x for x,_ in shoulders)>.5 else None
    with Image.open(source/f'{frame:03d}.png') as mask:
        ids=[mask.getpixel((min(mask.width-1,int(x*mask.width)),min(mask.height-1,int(y*mask.height)))) for x,y in shoulders]
    return ids[0] if ids[0] and ids[0]==ids[1] else None

with TemporaryDirectory() as tmp:
    clip=Path(tmp)/'pair.mp4'
    subprocess.run(['ffmpeg','-v','error','-framerate','10','-i',str(source/'%03d.jpg'),
                    '-c:v','libx264','-pix_fmt','yuv420p',str(clip)],check=True)
    media=clip.read_bytes()
session=requests.Session()
receipt=session.post(base+'/private/takes',data=media,headers={'Content-Type':'video/mp4','Origin':'https://arpa.net.ai',
                                                            'X-Content-Sha256':hashlib.sha256(media).hexdigest()})
receipt.raise_for_status()
take=base+'/private/takes/'+receipt.json()['id']
try:
    opts=webdriver.ChromeOptions()
    opts.add_argument('--headless=new')
    opts.add_argument('--no-sandbox')
    with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as browser:
        browser.get(base+'/4/')
        browser.add_cookie(dict(name='dancecoach_owner',value=session.cookies['dancecoach_owner'],path='/dancecoach/private'))
        browser.refresh()
        wait=WebDriverWait(browser,120)
        wait.until(lambda d:d.find_element('id','analyze').is_enabled())
        browser.find_element('id','analyze').click()
        wait.until(lambda d:'frames analyzed' in d.find_element('css selector','[role=status]').text)
        rows=[json.loads(line) for line in session.get(take+'/observations').text.splitlines()]
        summary=rows[0]['raise_analysis']
        assert summary['ambiguous_samples']>0 and not summary['events']
        row=next(r for r in rows if len(r.get('pose_sample',{}).get('candidates',[]))==2 and
                 all('left_wrist' in p for p in r['pose_sample']['candidates']))
        def frame(n):
            browser.execute_script("const f=document.querySelector('#frame');f.value=arguments[0];f.dispatchEvent(new Event('input'))",n)
        def ask(question):
            articles=browser.find_elements('css selector','#dialog article')
            browser.find_element('css selector','textarea').send_keys(question)
            browser.find_element('css selector','#chat button').click()
            wait.until(lambda d:len(d.find_elements('css selector','#dialog article'))>len(articles))
            return browser.find_elements('css selector','#dialog article')[-1]
        if not crossing:
            frame(row['frame'])
            assert 'Two candidate poses' in browser.find_element('id','measurement').text
            turn=ask('Where is her left wrist in this frame?')
            clarification=turn.find_element('tag name','p').text
            assert ('two' in clarification.lower() or '2' in clarification) and 'unavailable for the selected frame' not in clarification,clarification
            clarification=turn.text
            assert 'Which pose did you mean in this frame?' in clarification
            turn.find_element('xpath','.//button[text()="Inspect pose 1"]').click()
            assert browser.find_element('id','pose-choice').get_attribute('value')=='1'
            assert browser.find_element('css selector','textarea').get_property('value')=='Where is her left wrist in this frame?'
            browser.find_element('css selector','textarea').clear()
            observed=[]
            for number,candidate in enumerate(row['pose_sample']['candidates'],1):
                Select(browser.find_element('id','pose-choice')).select_by_value(str(number))
                turn=ask('Where is the selected pose’s left wrist in image pixels?')
                answer=turn.find_element('tag name','p').text
                xy=[round(x*s,1) for x,s in zip(candidate['left_wrist'],row['size'])]
                assert all(str(v).removesuffix('.0') in answer for v in xy),answer
                frame(row['frame']+1)
                assert browser.find_element('id','pose-choice').get_attribute('value')==''
                turn.find_element('tag name','button').click()
                assert browser.find_element('id','pose-choice').get_attribute('value')==str(number)
                observed.append(dict(pose=number,xy=xy,answer=answer))
            turn=ask('How many completed wrist raises did that particular dancer perform across the recording?')
            count_answer=turn.find_element('tag name','p').text
            assert any(s in count_answer.lower() for s in ('unavailable','unknown','cannot','not possible','not available')),count_answer
        matches=[]
        stopped=[]
        for first,second in zip(rows,rows[1:]):
            candidates=first.get('pose_sample',{}).get('candidates',[])
            if len(candidates)!=2:continue
            for number,points in enumerate(candidates,1):
                frame(first['frame'])
                Select(browser.find_element('id','pose-choice')).select_by_value(str(number))
                follow=browser.find_element('id','follow-pose')
                follow.click()
                target=int(browser.find_element('id','frame').get_property('value'))
                if target==first['frame']:
                    assert 'Tracking stopped' in browser.find_element('id','tracking').text
                    assert not follow.is_enabled()
                    stopped.append(first['frame'])
                    continue
                assert target==second['frame']
                choice=int(browser.find_element('id','pose-choice').get_property('value'))
                selected=second['pose_sample']['candidates'][choice-1]
                owner=performer(points,first['frame'])
                next_owner=performer(selected,second['frame'])
                if not crossing:assert owner and owner==next_owner
                matches.append(dict(start=first['frame'],end=target,initial_pose=number,matched_pose=choice,
                                    initial_owner=owner,matched_owner=next_owner))
        if crossing:
            Path(__file__).with_name('private-crossing-follow.json').write_text(json.dumps(dict(
                fixture='Two independently masked performers crossing, composited at 10 Hz. Source layer evaluated at both estimated shoulder pixels.',
                samples=len(rows),two_pose_samples=summary['ambiguous_samples'],stopped_attempts=len(stopped),matches=matches),indent=2)+'\n')
            # Reidentify the jumping-jacks performer after the crossing; intentionally revise a wrong choice.
            start=1
            end=23
            def select_pose(i,n):
                frame(i)
                Select(browser.find_element('id','pose-choice')).select_by_value(str(n))
            def verified_pose(i):
                owners=[performer(p,i) for p in rows[i]['pose_sample']['candidates']]
                assert sorted(owners)==[1,2],owners
                return owners.index(1)+1
            original,correct=verified_pose(start),verified_pose(end)
            select_pose(start,original)
            browser.find_element('id','follow-pose').click()
            assert 'Tracking stopped' in browser.find_element('id','tracking').text
            for selection in [3-correct,correct]:
                select_pose(end,selection)
                browser.find_element('id','compare-poses').click()
                wait.until(lambda d:len(d.find_elements('css selector','#pose-stills canvas'))==2)
                captions=[e.text for e in browser.find_elements('css selector','#pose-stills figcaption')]
                assert captions==[f"{rows[start]['time_s']:.3f} s · pose {original}",f"{rows[end]['time_s']:.3f} s · pose {selection}"]
                browser.find_element('id','resume-pose').click()
                assert 'Reviewer linked' in browser.find_element('id','tracking').text
            # Navigate away and revisit the corrected endpoint before the follow-up.
            select_pose(start,original)
            select_pose(end,correct)
            decision=browser.find_element('id','tracking').text
            assert 'Supersedes the earlier choice' in decision,decision
            turn=ask('Who identified the dancer after the gap, which poses are now linked, and do you know what she did during the gap?')
            answer=turn.find_element('tag name','p').text
            assert 'reviewer' in answer.lower() and any(v in answer.lower() for v in ('unknown','unverified','cannot','no verified','not known')),answer
            links=turn.find_elements('tag name','button')
            assert len(links)==2,turn.text
            for button,i,n in zip(links,[start,end],[original,correct]):
                button.click()
                assert int(browser.find_element('id','frame').get_property('value'))==i
                assert int(browser.find_element('id','pose-choice').get_property('value'))==n
            browser.find_element('id','follow-pose').click()
            assert 'reviewer' in browser.find_element('id','tracking').text
            propagated=ask('How was the current dancer linked after the reviewer corrected the match? Which original gap remains unverified?')
            continuity=propagated.text
            assert 'Reviewer decision 2' in continuity and '2.300 s' in continuity and '0.100 s' in continuity,continuity
            assert '24' in continuity or '2.4' in continuity,continuity
            Path(__file__).with_name('private-crossing-correction.json').write_text(json.dumps(dict(
                fixture='Two-performer crossing, scripted reviewer uses both shoulder pixel owners to identify the jacks performer',
                start_frame=start,original_pose=original,end_frame=end,first_choice=3-correct,corrected_choice=correct,
                decision=decision,inspected_images=captions,answer=answer,next_sample_answer=continuity,cited_times_s=[rows[start]['time_s'],rows[end]['time_s']]),indent=2)+'\n')
            sys.exit(0)
        assert matches and stopped
        example=next(m for m in matches if all('left_wrist' in rows[m[f]]['pose_sample']['candidates'][m[p]-1]
                      for f,p in [('start','initial_pose'),('end','matched_pose')]))
        frame(example['start'])
        Select(browser.find_element('id','pose-choice')).select_by_value(str(example['initial_pose']))
        browser.find_element('id','follow-pose').click()
        turn=ask('Compare the selected left wrist coordinates in both matched samples. Show me both frames.')
        linked=turn.find_elements('tag name','button')
        assert len(linked)==2,turn.text
        for button,(f,p) in zip(linked,[('start','initial_pose'),('end','matched_pose')]):
            button.click()
            assert int(browser.find_element('id','frame').get_property('value'))==example[f]
            assert int(browser.find_element('id','pose-choice').get_property('value'))==example[p]
            r=rows[example[f]]
            xy=r['pose_sample']['candidates'][example[p]-1]['left_wrist']
            assert all(str(round(v*s,1)).removesuffix('.0') in turn.text for v,s in zip(xy,r['size'])),turn.text
        Path(__file__).with_name('private-follow-browser.json').write_text(json.dumps(dict(
            fixture='Side-by-side fixed performer panels, 10 Hz, private upload',matches=matches,
            stopped_attempts=len(stopped),stopped_start_frames=sorted(set(stopped)),
            comparison=turn.text,example=example),indent=2)+'\n')
        result=dict(fixture='Composite of public exercise and ballet clips, moving-pair/%03d.jpg at 10 Hz without overlays',samples=summary['pose_samples'],two_candidate_samples=summary['ambiguous_samples'],
                    frame=row['frame'],time_s=row['time_s'],clarification=clarification,observations=observed,count_answer=count_answer)
        Path(__file__).with_name('two-pose-take-browser.json').write_text(json.dumps(result,indent=2)+'\n')
finally:
    session.delete(take).raise_for_status()
