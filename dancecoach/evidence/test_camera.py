"""Exercise reference-to-observer navigation, evidence seek, and retrieval separation."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
options.add_argument('--headless')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/1/')
    marker='reference-only-history-marker'
    browser.execute_script("sessionStorage.setItem('dancecoach.reference.phrase-v2.v1',JSON.stringify([{question:arguments[0],answer:'reference only',events:[]}]))",marker)
    browser.find_element(By.CSS_SELECTOR,'a[href="../2/"]').click()
    assert not browser.find_elements(By.TAG_NAME,'article')
    results=[]
    for i,question in enumerate(['Compare the two rises in pixels.', 'Show me the second one.', 'What is its exact heel height in centimeters?']):
        browser.find_element(By.ID,'question').send_keys(question)
        browser.find_element(By.CSS_SELECTOR,'form button').click()
        WebDriverWait(browser,60).until(lambda d:len(d.find_elements(By.TAG_NAME,'article'))==i+1)
        article=browser.find_elements(By.TAG_NAME,'article')[-1]
        results.append(article.text)
        if i==0: assert '12' in article.text and '18' in article.text
        if i==1:
            article.find_element(By.TAG_NAME,'button').click()
            assert 5.24<=browser.execute_script('return document.querySelector("video").currentTime')<6
    assert marker not in browser.execute_script("return sessionStorage.getItem('dancecoach.camera.phrase-v2.v1')")
    browser.find_element(By.XPATH,'//summary[contains(.,"Reveal comparison")]').click()
    assert 'authored durations were equal' in browser.find_element(By.TAG_NAME,'main').text
    Path(__file__).with_name('camera-browser.json').write_text(json.dumps(results,indent=2))
