"""Verify changing the discussed dancer keeps earlier answers and frame evidence intact."""
import json
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait

options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
answers = []
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'), options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/7/held-box/')
    wait = WebDriverWait(browser, 60)
    def element(name):
        return browser.find_element('id', name)

    def ask(question, dancer, frame):
        element('question').send_keys(question)
        browser.find_element('css selector', 'form button').click()
        wait.until(lambda _: len(browser.find_elements('css selector', '#history article')) == len(answers)+1)
        article = browser.find_elements('css selector', '#history article')[-1]
        assert article.find_element('tag name','strong').text.startswith(f'Dancer {dancer} ·')
        answer = article.find_element('tag name','p').text
        print(answer, flush=True)
        citation = next(b for b in article.find_elements('tag name','button') if b.text.startswith(f'Inspect frame {frame}'))
        citation.click()
        assert element('number').text == str(frame)
        answers.append(dict(question=question, dancer=dancer, answer=answer, cited=frame))
        return answer.lower()

    wait.until(lambda _: element('next').is_enabled())
    Select(element('dancer')).select_by_value('1')
    q = 'Which dancer have I selected, and when did the estimate first match that dancer?'
    assert 'dancer 1' in ask(q, 1, 56)
    Select(element('dancer')).select_by_value('2')
    browser.refresh()
    wait.until(lambda _: element('next').is_enabled())
    assert element('dancer').get_attribute('value') == '2'
    assert 'dancer 2' in ask(q, 2, 60)
    answer = ask('Does choosing this dancer tell us whose torso was estimated on frame 59?', 2, 59)
    assert any(word in answer for word in ('unresolved','uncertain','unknown','ambiguous','cannot determine'))
Path(__file__).with_name('held-box-subject.json').write_text(json.dumps(answers, indent=2)+'\n')
