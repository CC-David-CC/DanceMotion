from pathlib import Path
import json
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.common.by import By

here=Path(__file__).resolve().parent
o=webdriver.ChromeOptions();o.add_argument('--headless=new');o.add_argument('--no-sandbox');o.add_argument('--autoplay-policy=no-user-gesture-required')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b:
    b.set_window_size(420,850)
    b.get('https://arpa.net.ai/dancecoach/10/camera-gap/#room-observers')
    wait=WebDriverWait(b,60)
    videos=b.find_elements(By.CSS_SELECTOR,'#room-observers video')
    assert len(videos)==2
    for v,duration in zip(videos,(3.6,5)):
        b.execute_script('arguments[0].play()',v)
        wait.until(lambda _:b.execute_script('return arguments[0].currentTime>.2',v))
        assert b.execute_script('return arguments[0].duration',v)==duration
    b.find_element(By.CSS_SELECTOR,'#room-observers a').click()
    answers=[]
    for i,(question,numbers) in enumerate([
            ('During the tiled-floor raise, how often did the texture-trained models recover the right wrist, and how many estimates were within 10 cm?',('12','18','8')),
            ('And how many times did the pretrained phone observer report that same wrist within tolerance?',())]):
        b.find_element(By.ID,'question').send_keys(question)
        b.find_element(By.CSS_SELECTOR,'form button').click()
        wait.until(lambda _:len(b.find_elements(By.CSS_SELECTOR,'#history article'))>i)
        a=b.find_elements(By.CSS_SELECTOR,'#history article')[-1]
        answer=a.find_element(By.TAG_NAME,'p').text
        assert all(n in answer for n in numbers),answer
        if i:assert any(t in answer.lower() for t in ('zero','0 of','0 times','none','0 out','never','no estimates','0 ')),answer
        link=next(e for e in a.find_elements(By.TAG_NAME,'a') if 'room-transfer-right912small.mp4' in e.get_attribute('href'))
        link.click()
        replay=a.find_element(By.TAG_NAME,'video')
        wait.until(lambda _:b.execute_script('return arguments[0].readyState>=1',replay))
        answers.append(dict(question=question,answer=answer,citation=link.get_attribute('href')))
    (here/'browser-chat.json').write_text(json.dumps(answers,indent=2)+'\n')
