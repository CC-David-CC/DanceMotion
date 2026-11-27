"""Exercise the local linked replay in Chromium and verify every advertised movie plays."""
import argparse
import json
from pathlib import Path
import shutil

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait


def test(folder,url=None):
    report=json.loads((folder/'review.json').read_text())
    options=webdriver.ChromeOptions()
    options.add_argument('--headless')
    options.add_argument('--no-sandbox')
    options.add_argument('--autoplay-policy=no-user-gesture-required')
    driver=shutil.which('chromedriver') or shutil.which('chromium.chromedriver')
    with webdriver.Chrome(service=Service(driver),options=options) as browser:
        wait=WebDriverWait(browser,20)
        run=browser.execute_script
        elem=lambda name:browser.find_element('id',name)
        def choose(name,value):
            Select(elem(name)).select_by_value(value)
        browser.get(url or (folder/'index.html').as_uri())
        wait.until(lambda _:run("return video.readyState>=3 && video.currentTime>.1"))
        elem('play').click()
        wait.until(lambda _:run("return video.paused"))
        elem('hold').click()
        wait.until(lambda _:run("return !video.seeking && video.currentTime>2"))
        start=run("return video.currentTime")
        for name in report['cameras']:
            choose('camera',name)
            assert run("return video.currentTime") == start
            assert run("return document.getElementById('frame').classList.contains('single')")
        choose('camera','All views')
        count=0
        for take in report['takes']:
            choose('clip',take['clip'])
            choose('rig',take['rig'])
            for room,media in take['rooms'].items():
                choose('room',room)
                wait.until(lambda _:run("return video.currentSrc.endsWith(arguments[0]) && video.readyState>=3 && !video.seeking",media['movie']))
                assert run("return video.videoWidth===1536 && video.videoHeight===576 && video.paused")
                assert abs(run("return video.currentTime")-start)<.02
                count+=1
        run('video.currentTime=video.duration-.15')
        wait.until(lambda _:run("return !video.seeking"))
        elem('play').click()
        wait.until(lambda _:run("return video.currentTime>0 && video.currentTime<1 && !video.paused"))
        return dict(playable_movies=count,camera_choices=len(report['cameras']),paused_time_preserved_s=start,
                    loop_wrapped=True,chromium=browser.capabilities['browserVersion'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--url',help='Exercise the deployed copy with the same expected movies')
    args=parser.parse_args()
    folder=args.folder.resolve()
    evidence=test(folder,args.url)
    if args.url:
        evidence['url']=args.url
    (folder/('public-browser-check.json' if args.url else 'browser-check.json')).write_text(json.dumps(evidence,indent=2)+'\n')
    print(evidence)
