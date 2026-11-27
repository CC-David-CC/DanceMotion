"""Exercise the public example using a phone-sized and laptop-sized browser."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select,WebDriverWait

here = Path(__file__).resolve().parent
fixture = here.parents[1]/'site/10/review/simulated-raise.json'
_, _, teacher = json.loads(fixture.read_text())
report = {}
for label, width, height in [('phone',390,844), ('laptop',1280,800)]:
    options = webdriver.ChromeOptions()
    options.add_argument('--headless=new')
    options.add_argument('--no-sandbox')
    with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
        browser.execute_cdp_cmd('Emulation.setDeviceMetricsOverride',dict(width=width,height=height,
                                deviceScaleFactor=1,mobile=label=='phone'))
        browser.get('https://arpa.net.ai/dancecoach/10/review/')
        browser.find_element('id','example').click()
        wait = WebDriverWait(browser,20)
        wait.until(lambda d:len(d.find_elements('css selector','.saved-phrase'))==2)
        assert browser.find_element('id','example-note').is_displayed()
        assert teacher['answer'] in browser.find_element('id','results').text
        peaks = {}
        for section,event in zip(browser.find_elements('css selector','.saved-phrase'),teacher['intervals'],strict=True):
            name=event['id']
            section.find_element('xpath',f'.//button[text()="Inspect {name} peak"]').click()
            frame=event['peak_frame']
            canvas=section.find_element('tag name','canvas')
            wait.until(lambda _:canvas.get_attribute('aria-label')==f'Camera 1 frame {frame}')
            peaks[name]=frame
        original=browser.find_element('css selector','[data-interval="original"]')
        picker=Select(original.find_element('tag name','select'))
        tied=teacher['intervals'][0]['peak_frames']
        picker.select_by_value(str(tied[-1]))
        wait.until(lambda _:original.find_element('tag name','canvas').get_attribute('aria-label')==f'Camera 1 frame {tied[-1]}')
        original.find_element('tag name','summary').click()
        def select_frame(frame):
            picker.select_by_value(str(frame))
            wait.until(lambda _:original.find_element('tag name','canvas').get_attribute('aria-label')==f'Camera 1 frame {frame}')
        select_frame(tied[0])
        original.find_element('xpath','.//button[text()="Mark cue absent"]').click()
        select_frame(tied[1])
        original.find_element('xpath','.//button[text()="Mark cue visible"]').click()
        finding=original.find_element('css selector','details p:last-child').text
        assert f'Across {len(tied)} saved peak candidates' in finding,finding
        def ask(question):
            articles='#example-answers article'
            count=len(browser.find_elements('css selector',articles))
            browser.find_element('css selector','#example-chat textarea').send_keys(question)
            browser.find_element('css selector','#example-chat form button').click()
            return wait.until(lambda d:(items[-1] if len(items:=d.find_elements('css selector',articles))>count else None))
        comparison=ask('Did the right wrist reach the requested increase on the retry? Cite both peaks.')
        assert comparison.find_element('tag name','p').text==teacher['answer'],comparison.text
        assert len(comparison.find_elements('tag name','button'))==2
        followup=ask('Where did the two cameras disagree during that attempt?')
        pair=teacher['intervals'][1]['paired_image_heights']['first']
        link=followup.find_element('xpath',f'.//button[contains(text(),"camera 2 frame {pair["other_frame"]}")]')
        link.click()
        wait.until(lambda d:d.find_element('css selector','[data-interval="retry"] canvas').get_attribute('aria-label')==f'Camera 1 frame {pair["primary_frame"]}')
        wait.until(lambda d:d.find_elements('css selector','[data-interval="retry"] canvas')[1].get_attribute('aria-label')==f'Camera 2 frame {pair["other_frame"]}')
        report[label]=dict(viewport=[width,height],peak_frames=peaks,last_tied_peak=tied[-1],cue_candidate_range=finding,chat_comparison=teacher['answer'],disagreement_reply=followup.text,
                           status=browser.find_element('id','status').text)
(here/'public-rehearsal-browser.json').write_text(json.dumps(report,indent=2)+'\n')
