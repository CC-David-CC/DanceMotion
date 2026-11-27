"""Test saved cue comparisons on the public example and a constructed complete-coverage record."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

here=Path(__file__).resolve().parent
fixture=here.parents[1]/'site/10/review/simulated-raise.json'
opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
evidence={}
with TemporaryDirectory(dir=Path.home()) as tmp, webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    wait=WebDriverWait(b,15)
    for case in ('recorded coverage','constructed complete coverage','constructed earlier retry','separated possible peaks','changed dancer','later identity correction'):
        timing,reference,review=json.loads(fixture.read_text())
        if case!='recorded coverage':
            # Synthetic control to exercise the numeric comparison; the public fixture has missing estimates.
            review['intervals'][1]['measurable']=review['intervals'][1]['sequence_count']
            rows=timing['observations'][0]
            i=next(i for i,r in enumerate(rows) if r['frame']==94)
            assert rows[i+1]['frame']==96
            rows.insert(i+1,dict(rows[i],frame=95,draw_ms=(rows[i]['draw_ms']+rows[i+1]['draw_ms'])/2))
        if case=='separated possible peaks':
            review['criterion']['sample_error']=0.03
            first,second=review['intervals']
            first['peak_frames']=[6]
            first['possible_peak_frames']=[6,30]
            second['possible_peak_frames']=[83]
        if case=='changed dancer':
            reference['phrases']['retry']['dancer']='Another performer'
        if case=='later identity correction':
            turn=next(q for q in timing['phrase_questions'] if q.get('turn_id')==review['timing']['turn_id'])
            turn.update(performer_status='same',later_identity_reviews=[dict(previous='same',current='different')])
        b.get('https://arpa.net.ai/dancecoach/10/review/')
        for key,data in [('timing',timing),('reference',reference),('teacher',review)]:
            path=Path(tmp)/(key+'.json')
            path.write_text(json.dumps(data))
            b.find_element('id',key).send_keys(str(path))
        try:
            panels=wait.until(lambda d:d.find_elements('css selector','.saved-phrase'))
        except Exception:
            print(case,b.find_element('id','status').text,b.get_log('browser'),flush=True)
            raise
        assert len(panels)==2
        for panel in panels:
            panel.find_element('tag name','summary').click()
            slider=panel.find_element('css selector','input[type=range]')
            name=panel.get_attribute('data-interval')
            frames=review['replay_media']['intervals'][name]['frames']
            indices=(len(frames)-2,len(frames)-1) if case=='constructed earlier retry' and name=='retry' else (0,1)
            for i,label in zip(indices,('Mark cue absent','Mark cue visible')):
                b.execute_script("arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event('input'))",slider,i)
                wait.until(lambda _:panel.find_element('tag name','canvas').get_attribute('aria-label')=='Camera 1 frame '+str(frames[i]['frame']))
                panel.find_element('xpath',f'.//button[text()="{label}"]').click()
        if case=='later identity correction':
            result=b.find_element('id','results').text
            assert 'Historical answer' in result and 'same → different' in result
            assert not b.find_elements('xpath','//h3[text()="Timing from the two visible cues"]')
            assert review['answer'] in result
            evidence[case]=b.find_element('id','status').text
            continue
        result=b.find_element('xpath','//h3[text()="Timing from the two visible cues"]/..').text
        if case=='recorded coverage': assert 'comparison unavailable' in result,result
        elif case=='constructed earlier retry': assert 'retry peaked earlier' in result,result
        elif case=='separated possible peaks':
            split=result.split('Separate windows for the retry timing difference: ')[1]
            windows=[tuple(map(float,r.removesuffix(' s').split(' to '))) for r in split.rstrip('.').split(', ')]
            assert len(windows)==2 and windows[0][1]<0<windows[1][0],windows
            assert 'order is unresolved' in result,result
            assert 'Separate candidate windows' in panels[0].text
        elif case=='changed dancer': assert 'identifiers disagree' in result,result
        else:
            assert 'Retry minus original' in result and 'order is unresolved' in result,result
        panels[0].find_element('xpath','.//button[text()="Mark cue absent"]').click()
        assert not b.find_elements('xpath','//h3[text()="Timing from the two visible cues"]')
        evidence[case]=result
(here/'visible-cues-browser.json').write_text(json.dumps(evidence,indent=2)+'\n')
print(evidence)
