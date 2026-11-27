import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

opts=webdriver.ChromeOptions()
opts.add_argument("--headless=new")
opts.add_argument("--no-sandbox")
with webdriver.Chrome(service=Service("/snap/bin/chromium.chromedriver"),options=opts) as driver:
    driver.set_window_size(400,800)
    driver.get("https://arpa.net.ai/dancecoach/10/wrist-track/correction/")
    wait=WebDriverWait(driver,20)
    btn=lambda k:driver.find_element("id",k)
    wait.until(lambda _:btn("a").is_enabled())
    assert driver.execute_script("return document.documentElement.scrollWidth<=innerWidth")
    btn("a").click()
    assert "Your identification" in btn("status").text
    btn("play").click()
    wait.until(lambda _:"Following" in btn("status").text)
    observed=btn("status").text
    wait.until(lambda _:not btn("a").is_enabled())
    assert "Following" not in btn("status").text
    gap=btn("status").text
    wait.until(lambda _:btn("play").text=="Play")
    driver.execute_script("let r=document.getElementById('time');r.value=0;r.dispatchEvent(new Event('input'))")
    btn("b").click()
    assert "Your identification" in btn("status").text
    driver.refresh()
    wait.until(lambda _:"Your identification" in btn("status").text)
    assert driver.execute_script("return JSON.parse(sessionStorage.getItem('dancecoach.wrist-correction.speckled-wave.v1'))[0][1]")==1
    Path(__file__).with_name("correction-browser.json").write_text(json.dumps(dict(linked=observed,gap=gap,changed_selection=True,playback_ended=True,reloaded_selection=True),indent=2)+"\n")
