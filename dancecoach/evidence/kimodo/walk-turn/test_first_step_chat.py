"""Exercise deployed lab chat, follow-up memory and seeks into a two-controller replay."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options = webdriver.ChromeOptions()
options.add_argument("--headless=new")
options.add_argument("--no-sandbox")
turns = []
with webdriver.Chrome(service=Service("/snap/bin/chromium.chromedriver"), options=options) as browser:
    browser.get("https://arpa.net.ai/dancecoach/6/")
    wait = WebDriverWait(browser, 65)
    for question, times, terms in (
        ("For the first right step, when did the standard rig's right sole first take load with each controller?",
         [.16, .10], ("0.12", "0.18")),
        ("Where was that ankle relative to its hip at 0.20 s with each controller, compared with the requested step? Give centimeters.",
         [.18], ("behind", "ahead", "12.5", "11.7", "30.4"))):
        browser.find_element("id", "question").send_keys(question)
        browser.find_element("css selector", "form button").click()
        wait.until(lambda d:len(d.find_elements("css selector", "#history article")) == len(turns)+1)
        article = browser.find_elements("css selector", "#history article")[-1]
        answer = article.find_element("tag name", "p").text
        links = article.find_elements("css selector", "a[href^='walk-turn/first-step.mp4#t=']")
        assert all(term in answer.lower() for term in terms), answer
        assert len(links) >= 2, answer
        seeks = []
        for link in links:
            t = float(link.get_attribute("href").split("#t=")[1].split(",")[0])
            link.click()
            wait.until(lambda d:d.execute_script("const v=arguments[0].querySelector('video');return v?.readyState>=2 && v.paused && !v.seeking && Math.abs(v.currentTime-arguments[1])<.005", article,t))
            seeks.append(t)
        assert set(times).issubset(seeks)
        turns.append(dict(question=question,answer=answer,verified_player_times_s=seeks))
        browser.refresh()
Path(__file__).with_name("first-step-chat-browser.json").write_text(json.dumps(turns, indent=2)+"\n")
