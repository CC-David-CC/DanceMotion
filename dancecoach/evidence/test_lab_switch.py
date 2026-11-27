from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
o=webdriver.ChromeOptions();o.add_argument('--headless=new');o.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b:
 b.get('https://arpa.net.ai/dancecoach/6/')
 w=WebDriverWait(b,10)
 w.until(lambda b:b.execute_script("return clip.readyState>=2"))
 b.execute_script("slider.value=28;slider.dispatchEvent(new Event('input'))")
 w.until(lambda b:b.execute_script("return !clip.seeking && loads.textContent.startsWith('1.45')"))
 before=b.execute_script("return [clip.currentTime,loads.textContent]")
 b.execute_script("mode.selectedIndex=1;mode.dispatchEvent(new Event('change'))")
 assert b.execute_script("return [clip.currentTime,loads.textContent]")==before
 assert b.execute_script("return clip.classList.contains('gaussian')") is True
 print(before)
