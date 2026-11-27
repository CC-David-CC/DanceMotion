import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
options.add_argument('--headless')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/0/')
    browser.find_element(By.CSS_SELECTOR,'a[href="../1/"]').click()
    wait=WebDriverWait(browser,65)
    results=[]
    for i,question in enumerate(['What repetitions did the dancer perform?', 'Show me the second one.', 'What happened immediately before that?', 'Compare the second rise with the first.', 'What music was playing?']):
        browser.find_element(By.ID,'question').send_keys(question)
        browser.find_element(By.CSS_SELECTOR,'form button').click()
        wait.until(lambda d: len(d.find_elements(By.TAG_NAME,'article'))==i+1)
        article=browser.find_elements(By.TAG_NAME,'article')[-1]
        results.append(article.text)
        if i==1:
            button=article.find_element(By.TAG_NAME,'button')
            assert 'second' in button.text
            button.click()
            wait.until(lambda d: d.execute_script('return document.querySelector("video").currentTime')>=5)
        if i==3: assert len(article.find_elements(By.TAG_NAME,'button'))==2
    browser.refresh()
    assert len(browser.find_elements(By.TAG_NAME,'article'))==5
    Path(__file__).with_name('reference-browser.json').write_text(json.dumps(results,indent=2))
