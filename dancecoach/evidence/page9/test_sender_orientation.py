"""Exercise a reported 180-degree orientation change without a lens or image dimension change."""
import argparse
import base64
import json
import math
import re
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select,WebDriverWait

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--raise-feed',action='store_true')
parser.add_argument('--held-peaks',action='store_true',help='Present two saved simulation frames as held poses.')
parser.add_argument('--stable-control',action='store_true',help='Keep the same reported angle for both measured phrases.')
parser.add_argument('--retrieval-retry',action='store_true',help='Strip draw timestamps on the viewing laptop for the retry.')
args=parser.parse_args()
if args.retrieval_retry and not (args.held_peaks and args.stable_control):
    parser.error('--retrieval-retry requires --held-peaks --stable-control')
if (args.held_peaks or args.stable_control) and not args.raise_feed:parser.error('--stable-control requires --raise-feed')
with ExitStack() as stack:
    feed=None
    if args.raise_feed:
        work=Path(stack.enter_context(tempfile.TemporaryDirectory(dir=Path.home())))
        source=Path(__file__).resolve().parents[2]/'site/10/raise-right-two-views.mp4'
        feed=work/'camera.y4m'
        if args.held_peaks:
            record=json.loads((source.parent/'review/simulated-raise.json').read_text())[-1]
            images=record['replay_media']['images']
            frames=[]
            for interval in record['intervals']:
                key=f"{interval['camera']}/{interval['peak_frame']}"
                image=work/(interval['id']+'.jpg')
                image.write_bytes(base64.b64decode(images[key].split(',',1)[1]))
                frames.append(str(image))
            subprocess.run(['ffmpeg','-v','error','-loop','1','-t','14','-i',frames[0],
                            '-loop','1','-t','42','-i',frames[1],'-filter_complex',
                            '[0:v][1:v]concat=n=2:v=1:a=0,fps=10,format=yuv420p',str(feed)],check=True)
        else:
            subprocess.run(['ffmpeg','-v','error','-stream_loop','-1','-i',str(source),
                            '-vf','crop=320:320:0:320,fps=10,tpad=start_duration=14:start_mode=clone,format=yuv420p',
                            '-t','60',str(feed)],check=True)
    def client(video=None):
        options=webdriver.ChromeOptions()
        for flag in ('--headless=new','--no-sandbox','--use-fake-ui-for-media-stream',
                     '--use-fake-device-for-media-stream=device-count=2'):
            options.add_argument(flag)
        if video:options.add_argument('--use-file-for-fake-video-capture='+str(video))
        return stack.enter_context(webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options))
    laptop,phone=client(),client(feed)
    laptop.get('https://arpa.net.ai/dancecoach/10/')
    laptop.find_element('name','phrase').send_keys('Raise the right wrist')
    laptop.find_element('name','minimum').send_keys('0.1')
    Select(laptop.find_element('name','camera_count')).select_by_value('1')
    laptop.find_element('name','uncertainty').send_keys('0.03')
    laptop.find_element('name','basis').send_keys('Scripted pipeline test tolerance')
    Select(laptop.find_element('name','side')).select_by_value('right')
    laptop.find_element('css selector','#setup button').click()
    WebDriverWait(laptop,15).until(lambda b:'rehearsal=1' in b.current_url)
    if not laptop.find_element('id','pose').is_selected():
        laptop.find_element('id','pose').click()
    laptop.find_element('id','create').click()
    wait=WebDriverWait(phone,20)
    try:
        link=WebDriverWait(laptop,15).until(lambda b:b.find_element('css selector','#views a')).get_attribute('href')
        phone.get(link)
        if not laptop.find_element('id','phrases').get_property('open'):
            laptop.find_element('css selector','#phrases summary').click()
        def mark_laptop(kind):
            label=laptop.find_element('css selector','#views p')
            wait_laptop=WebDriverWait(laptop,15)
            def seq():
                return int(label.text.split()[1]) if label.text.startswith('Frame ') else 0
            initial=seq()
            laptop.find_element('id','begin-'+kind).click()
            wait_laptop.until(lambda _:seq()>=initial+(25 if args.raise_feed and kind=='retry' else 6))
            laptop.find_element('id','end-interval').click()
            wait_laptop.until(lambda b:kind+' · camera' in b.find_element('id','interval-note').text)
        phone.execute_script("""
          window.angle=0;
          Object.defineProperty(screen.orientation,'angle',{get:()=>window.angle});
          window.samples=[];
          const send=window.fetch.bind(window);
          window.fetch=(path,opts)=>{
            if(opts?.method==='PUT'){
              const video=document.querySelector('video');
              samples.push([angle,opts.headers.get('X-Camera-Source'),video.videoWidth,video.videoHeight]);
            }
            return send(path,opts);
          };
        """)
        start=time.monotonic()
        phone.find_element('id','start').click()
        wait.until(lambda b:b.execute_script('return samples.length>=3'))
        phone.find_element('css selector','#camera details summary').click()
        def tap(key):
            wait.until(lambda b:b.find_element('id',key).is_enabled())
            phone.find_element('id',key).click()
        tap('mark-cue')
        tap('mark-reference')
        mark_laptop('original')
        tap('mark-reference')
        if args.retrieval_retry:
            laptop.execute_script("""
              const button = document.getElementById('begin-retry');
              window.retryStart = [];
              window.receipts = {};
              button.addEventListener('click',()=>retryStart.push(performance.now()),true);
              document.addEventListener('click',e=>{
                if(e.target===button)retryStart.push(performance.now());
              });
              const fetchWithClock = window.fetch.bind(window);
              window.fetch = async (...args) => {
                const response = await fetchWithClock(...args);
                if (!response.headers.has('X-Sequence')) return response;
                const headers = new Headers(response.headers);
                headers.delete('X-Draw-Room-Ms');
                headers.delete('X-Clock-Error-Ms');
                const stripped = new Response(response.body, {status:response.status, headers});
                const read = stripped.blob.bind(stripped);
                stripped.blob = async () => {
                  const blob = await read();
                  await new Promise(done=>setTimeout(done,60));
                  receipts[headers.get('X-Sequence')] = performance.now();
                  return blob;
                };
                return stripped;
              };
            """)
        if not args.stable_control:
            phone.execute_script('window.angle=180')
            wait.until(lambda b:b.execute_script('return samples.filter(s=>s[0]===180).length>=3'))
        if args.raise_feed:time.sleep(max(0,start+14-time.monotonic()))
        tap('mark-cue')
        tap('mark-reference')
        mark_laptop('retry')
        tap('mark-reference')
        phone.execute_script("""
          const create=URL.createObjectURL.bind(URL);
          URL.createObjectURL=blob=>{window.referenceText=blob.text();return create(blob)};
        """)
        tap('save-reference')
        record_text=phone.execute_async_script('const done=arguments[0];window.referenceText.then(done)')
        reference=json.loads(record_text)
        views=[mark['camera_view'] for mark in reference['marks']]
        cues=[reference['phrases'][phase]['cue_mark']['camera_view'] for phase in ('original','retry')]
        assert views==[cues[0],cues[0],cues[1],cues[1]] and all(cues)
        assert (cues[0]==cues[1])==args.stable_control
        assert phone.execute_script('return arguments[0].every(tag=>samples.some(s=>s[1]===tag))',cues)
        phone.execute_script('window.angle=0')
        if not args.stable_control:
            wait.until(lambda b:b.execute_script('return new Set(samples.map(s=>s[1])).size===3'))
        checks=phone.execute_script("""
          return {size_count:new Set(samples.map(s=>s.slice(2).join(','))).size,
            initial_tags:new Set(samples.slice(0,samples.findIndex(s=>s[0]===180)).map(s=>s[1])).size,
            flipped_tags:new Set(samples.filter(s=>s[0]===180).map(s=>s[1])).size,
            total_tags:new Set(samples.map(s=>s[1])).size};
        """)
        assert checks==dict(size_count=1,initial_tags=1,flipped_tags=int(not args.stable_control),total_tags=1 if args.stable_control else 3),checks
        phone.find_element('id','stop').click()
        Select(laptop.find_element('id','view-status')).select_by_value('setup')
        message=laptop.find_element('id','interval-result').text
        expected='meets the teacher’s threshold' if args.stable_control else 'primary camera source changed'
        if args.stable_control:
            coverage=re.search(r'Measurable snapshots: (\d+)/(\d+) original, (\d+)/(\d+) retry',message)
            assert coverage,message
            orig,total_orig,retry,total_retry=map(int,coverage.groups())
            if orig<total_orig or retry<total_retry:
                assert not args.held_peaks,message
                expected='incomplete'
        assert expected in message,message
        laptop.find_element('css selector','#phrase-chat textarea').send_keys('Did the right wrist reach the requested increase on the retry? Compare both.')
        laptop.find_element('css selector','#phrase-chat button').click()
        answer=WebDriverWait(laptop,40).until(lambda b:b.find_element('css selector','#phrase-answers article p')).text
        assert expected in answer,answer
        result=dict(fixture='Virtual camera, injected screen angle 0 → 180 → 0',checks=checks,display=message,answer=answer)
        result['phone_cue_and_boundary_views_match_uploads']=True
        if args.raise_feed:
            result['fixture']='MuJoCo right raise, looping oblique camera, injected screen angle 0 → 180 → 0'
            if args.stable_control:result['fixture']='Same oblique MuJoCo raise with screen angle held at zero'
            if args.held_peaks:
                result['fixture']='Two held front-view peaks from the saved simulated raise. Reported angle '+('fixed at zero' if args.stable_control else '0 → 180 → 0')
                result['reference_frames']=[t['peak_frame'] for t in record['intervals']]
            for text in (message,answer):
                assert 'projected arm lengths' in text and 'frame' in text,text
                if not args.stable_control:assert 'threshold including' not in text and 'uncertain' in text,text
            buttons=laptop.find_elements('css selector','#phrase-answers article button')
            for kind in ('original','retry'):
                next(b for b in buttons if b.text.startswith('Replay '+kind)).click()
                WebDriverWait(laptop,10).until(lambda d:kind in d.find_element('id','interval-caption').text)
            result['both_intervals_replayed']=True
        if args.held_peaks:
            laptop.execute_script("""
              const send=window.fetch.bind(window);
              window.fetch=(url,opts)=>{
                if(String(url).endsWith('/phrase-chat'))window.submitted=JSON.parse(opts.body);
                return send(url,opts);
              };
            """)
            questions=['When did the right wrist first reach its sampled maximum on the retry relative to the laptop start mark?',
                       'And on the original? Show me that frame.',
                       'Compare the timing of the two measured peaks from their respective laptop start marks.']
            exchanges=[]
            for i,question in enumerate(questions):
                laptop.find_element('css selector','#phrase-chat textarea').send_keys(question)
                laptop.find_element('css selector','#phrase-chat button').click()
                articles=WebDriverWait(laptop,45).until(lambda d: items if len(items:=d.find_elements('css selector','#phrase-answers article'))==i+2 else None)
                article=articles[-1]
                text=article.find_element('tag name','p').text
                samples=laptop.execute_script('return [submitted.original,submitted.retry]')
                peaks={kind:max((row for row in rows if row['arm_rise'] is not None and not row['multiple_poses']),
                                key=lambda row:row['arm_rise']) for kind,rows in zip(('original','retry'),samples)}
                inspected=[]
                for kind in (['retry'],['original'],['original','retry'])[i]:
                    row=peaks[kind]
                    assert f"{row['time_s']:.3f} s" in text and f"frame {row['frame']}" in text,text
                    if args.retrieval_retry and kind=='retry':
                        assert row['time_basis']=='laptop retrieval' and row['clock_bound_ms'] is None,row
                        assert 'phone capture time is unknown' in text,text
                        start_lo,start_hi,receipt=laptop.execute_script(
                            'return [...retryStart,receipts[arguments[0]]]',row['frame'])
                        # The button handler sets the mark between these click listeners.
                        offset=row['time_s']*1000
                        assert receipt-start_hi-1 <= offset <= receipt-start_lo+5,(offset,receipt,start_lo,start_hi)
                        result['retry_peak_receipt_check_ms']=dict(mark_before=start_lo,mark_after=start_hi,
                            received=receipt,reported_offset=offset)
                    else:
                        assert row['time_basis']=='phone sampling' and row['clock_bound_ms']>=0,row
                        assert f"±{math.ceil(row['clock_bound_ms'])} ms" in text,text
                    article.find_element('xpath',f'.//button[starts-with(text(),"Inspect {kind} peak")]').click()
                    prefix=f"{kind} · camera 1 · frame {row['frame']} · "
                    cap=WebDriverWait(laptop,10).until(lambda d:s if (s:=d.find_element('id','interval-caption').text).startswith(prefix) else None)
                    assert f"{row['time_s']:.2f} s" in cap,cap
                    assert f"{abs(row['arm_rise']):.3f} projected arm lengths" in cap,cap
                    inspected.append(cap)
                if i==2:
                    if args.retrieval_retry:
                        assert 'cannot establish the difference' in text and 'Retry minus original' not in text,text
                    elif args.stable_control:
                        delta=peaks['retry']['time_s']-peaks['original']['time_s']
                        bound=math.ceil(sum(row['clock_bound_ms'] for row in peaks.values()))
                        assert f'Retry minus original was {delta:+.3f} s' in text,text
                        assert f'combined clock bound for this difference is ±{bound} ms' in text,text
                    else:assert 'Comparable camera views are unconfirmed' in text and 'Retry minus' not in text,text
                exchanges.append(dict(question=question,answer=text,inspected=inspected,peak_inputs={kind:{k:row[k] for k in ('frame','time_s','time_basis','clock_bound_ms')} for kind,row in peaks.items()}))
            result['live_timing_exchanges']=exchanges
            question='On the retry did both shoes leave the floor?'
            laptop.find_element('css selector','#phrase-chat textarea').send_keys(question)
            laptop.find_element('css selector','#phrase-chat button').click()
            wait_laptop=WebDriverWait(laptop,45)
            article=wait_laptop.until(lambda b: a if question==(a:=b.find_elements('css selector','#phrase-answers article')[-1]).find_element('tag name','strong').text else None)
            answer=article.find_element('tag name','p').text
            assert 'cannot establish' in answer,answer
            frames=laptop.execute_script('return submitted.retry.map(s=>s.frame)')
            button=article.find_element('xpath','.//button[starts-with(text(),"Replay retry")]')
            assert button.text.endswith(f'{frames[0]}–{frames[-1]}'),button.text
            assert not article.find_elements('xpath','.//button[starts-with(text(),"Inspect retry peak")]')
            button.click()
            caption=wait_laptop.until(lambda b:c if f'retry · camera 1 · frame {frames[-1]} ·' in (c:=b.find_element('id','interval-caption').text) else None)
            result['foot_contact_replay']=dict(question=question,answer=answer,link=button.text,final_caption=caption)
            Select(laptop.find_element('id','review-phrase')).select_by_value('retry')
            review_form=laptop.find_element('id','phrase-review')
            for note in ('Mara appeared to jump on the retry.', 'Mara rose onto her toes on the retry.'):
                review_form.find_element('tag name','textarea').send_keys(note)
                review_form.find_element('tag name','button').click()
            checks=[]
            for question in ('What did the reviewer say about the feet on the retry?',
                             'What was their earlier interpretation before the correction?',
                             'Can the wrist measurements independently verify that correction?'):
                laptop.find_element('css selector','#phrase-chat textarea').send_keys(question)
                laptop.find_element('css selector','#phrase-chat button').click()
                article=wait_laptop.until(lambda b:a if (a:=b.find_elements('css selector','#phrase-answers article')[-1]).find_element('tag name','strong').text==question else None)
                answer=article.find_element('tag name','p').text
                links=article.find_elements('xpath','.//button[starts-with(text(),"Replay ")]')
                assert [link.text for link in links]==[f'Replay retry · frames {frames[0]}–{frames[-1]}'],answer
                checks.append(dict(question=question,answer=answer,citation=links[0].text))
            assert 'rose onto her toes' in checks[0]['answer'] and 'jump' not in checks[0]['answer']
            assert 'jump' in checks[1]['answer'] and 'rose onto her toes' in checks[1]['answer']
            assert 'cannot establish' in checks[2]['answer']
            links[0].click()
            wait_laptop.until(lambda b:f'retry · camera 1 · frame {frames[0]} ·' in b.find_element('id','interval-caption').text)
            wait_laptop.until(lambda b:f'retry · camera 1 · frame {frames[-1]} ·' in b.find_element('id','interval-caption').text)
            result['reviewer_foot_correction']=checks
        filename='sender-orientation-raise-control.json' if args.stable_control else ('sender-orientation-raise.json' if args.raise_feed else 'sender-orientation.json')
        if args.held_peaks:filename=filename.replace('.json','-held.json')
        if args.retrieval_retry:filename=filename.replace('.json','-retrieval.json')
        Path(__file__).with_name(filename).write_text(json.dumps(result,indent=2)+'\n')
    finally:
        laptop.find_element('id','close').click()
