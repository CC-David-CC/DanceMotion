"""Check seeking, a second visitor identification, and links to disjoint observations."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new');opts.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as browser:
    browser.set_window_size(400,800)
    browser.get('https://arpa.net.ai/dancecoach/10/wrist-track/correction/')
    el=lambda key:browser.find_element('id',key)
    wait=WebDriverWait(browser,50)
    wait.until(lambda _:el('a').is_enabled())
    el('a').click()
    el('next-review').click()
    assert el('status').text.startswith('4.22 s')
    el('a').click()
    assert not el('next-review').is_enabled()
    el('question').send_keys('Show every later sample linked to my second selection, including after gaps.')
    el('ask').click()
    article=wait.until(lambda _:browser.find_elements('css selector','#answers article'))[-1]
    answer=article.find_element('tag name','p').text
    buttons=article.find_elements('tag name','button')
    assert [b.text.split(' s')[0] for b in buttons]==['4.22','4.42','4.82'],article.text
    assert '2 later samples' in answer,answer
    for b in buttons[1:]:
        b.click()
        assert b.text[:4] in el('status').text and 'Following' in el('status').text
    el('time').send_keys(webdriver.Keys.ARROW_LEFT)
    assert '4.62' in el('status').text and 'could not be matched' in el('status').text
    report=dict(answer=answer,citations=[b.text for b in buttons],gap=el('status').text)
    Path(__file__).with_name('second-selection-browser.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
