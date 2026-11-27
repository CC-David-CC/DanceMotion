"""Ask two linked questions, inspect the cited video frames and restore the transcript."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
options.add_argument('--window-size=430,900')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/10/wrist-track/#bilateral-separation')
    wait=WebDriverWait(browser,90)
    results=[]
    for number,(question,expected) in enumerate([
            ('When did the tracker first confuse a wrist, and which view was ambiguous?',0.),
            ('Show me the next time after that. Which wrist was involved?',8.6)],1):
        browser.find_element(By.ID,'identity-question').send_keys(question)
        browser.find_element(By.CSS_SELECTOR,'#identity-form button').click()
        article=wait.until(lambda b: (els[-1] if len(els:=b.find_elements(By.CSS_SELECTOR,'#identity-turns article'))==number else None))
        citation=next((c for c in article.find_elements(By.TAG_NAME,'button') if f'{expected:.1f} s' in c.text),None)
        assert citation is not None,article.text
        answer=article.find_element(By.TAG_NAME,'p').text.lower()
        assert ('orbit' in answer or 'second' in answer or 'moving' in answer) if number==1 else 'left' in answer,article.text
        citation.click()
        wait.until(lambda b: b.execute_script("const v=document.querySelector('#open-arm-player');return v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-arguments[0])<.01",expected))
        results.append(dict(question=question,answer=article.find_element(By.TAG_NAME,'p').text,seek_s=expected))
    browser.refresh()
    wait.until(lambda b: len(b.find_elements(By.CSS_SELECTOR,'#identity-turns article'))==2)
    turns=browser.execute_script("return JSON.parse(sessionStorage.getItem('dancecoach.open-arms.identity.v1'))")
    assert all(t['producer']['model'] for t in turns)
    print(results)
    Path(__file__).with_name('wrist-identity-chat-browser.json').write_text(json.dumps(dict(turns=turns,seeks=results,reloaded=True),indent=2)+'\n')
