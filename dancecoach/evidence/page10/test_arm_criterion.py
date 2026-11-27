"""Exercise teacher-selected arm units through live phrase collection and deployed chat."""
from pathlib import Path
import json
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select,WebDriverWait

options=webdriver.ChromeOptions()
for flag in ('--headless=new','--no-sandbox','--window-size=420,860'):
    options.add_argument(flag)
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    wait=WebDriverWait(b,25)
    b.get('https://arpa.net.ai/dancecoach/10/')
    assert Select(b.find_element('name','unit')).first_selected_option.get_attribute('value')=='arm_lengths'
    # Known front-facing poses with a horizontal upper arm and vertical forearm.
    sizes=b.execute_async_script("""
      const done=arguments[0];
      import('../9/live/projected-arm.js').then(({projectedArmRise})=>{
        const rows=[];
        for(const [upper,forearm] of [[24,36],[48,72],[48,48],[72,48]]){
          const points={left_shoulder:[.25,.6],left_elbow:[.25+upper/640,.6],
            left_wrist:[.25+upper/640,.6-forearm/360]};
          rows.push({upper_px:upper,forearm_px:forearm,
            measured:projectedArmRise(points,'left',640,360)});
        }
        done(rows);
      }).catch(error=>done(String(error)));
    """)
    for row in sizes:
        expected=row['forearm_px']/(row['upper_px']+row['forearm_px'])
        assert abs(row['measured']-expected)<1e-10,row
    for key,val in [('phrase','Lift the left wrist on count two.'),('minimum','0.10'),('uncertainty','0.01'),('sample_error','0.4'),('basis','Scripted landmark fixture.')]:
        b.find_element('name',key).send_keys(val)
    b.find_element('css selector','#setup button').click()
    wait.until(lambda d:'rehearsal=1' in d.current_url)
    def click(key): b.find_element('id',key).click()
    b.execute_script('''
      const fetchRoom=window.fetch.bind(window);
      window.fetch=(url,options)=>{
        if(String(url).includes('/1?after=')){
          window.pollAttempts=(window.pollAttempts??0)+1;
          if(window.pollAttempts===1)return Promise.reject(new TypeError('Synthetic connection interruption'));
        }
        return fetchRoom(url,options);
      };
    ''')
    assert b.find_element('id','pose').is_selected()
    click('create')
    wait.until(lambda d:d.find_element('id','discussion').is_displayed())
    try:
        wait.until(lambda d:d.execute_script('return window.pollAttempts>=2'))
        assert b.find_element('id','begin-original').is_displayed()
        assert 'projected arm lengths' in b.find_element('id','criterion').text
        def phrase(name,seq,values,gap_ms=0,lead_ms=0,tail_ms=0,sources=None,dimensions=None):
            click('begin-'+name)
            b.execute_async_script("""
              const [start,values,gap,lead,tail,sources,dimensions,done]=arguments;
              import('./intervals.js').then(({collectInterval})=>{
                const c=document.createElement('canvas');c.width=c.height=320;
                c.toBlob(async blob=>{
                  if(lead)await new Promise(r=>setTimeout(r,lead));
                  for(const [i,[dy,ex]] of values.entries()){
                    if(i && gap)await new Promise(r=>setTimeout(r,gap));
                    const p={left_shoulder:[.5,.5],left_wrist:[.5,.5-dy]};
                    if(ex!==null)p.left_elbow=[ex,.5-dy/2];
                    const [w,h]=dimensions?.[i]??[320,320];
                    collectInterval(1,start+i,blob,{points:p},performance.now(),w,h,null,0,null,{camera_source:sources?.[i]});
                  }
                  if(tail)await new Promise(r=>setTimeout(r,tail));
                  done();
                },'image/jpeg');
              });
            """,seq,values,gap_ms,lead_ms,tail_ms,sources,dimensions)
            click('end-interval')
            wait.until(lambda d:d.find_element('id','begin-original').is_enabled())
        phrase('original',1,[[.2,.9],[.10,.5]])
        phrase('retry',3,[[.25,.9],[.10,.59]])
        def ask():
            b.find_element('css selector','#phrase-chat textarea').send_keys('Did the left wrist reach the requested increase on the retry? Compare the peaks.')
            b.find_element('css selector','#phrase-chat button').click()
            return wait.until(lambda d:d.find_element('css selector','#phrase-answers article p')).text
        view=Select(b.find_element('id','view-status'))
        assert view.first_selected_option.get_attribute('value')=='uncertain'
        initial_answer=ask()
        assert 'could not confirm' in initial_answer and 'falls below' not in initial_answer,initial_answer
        view.select_by_value('setup')
        result=b.find_element('id','interval-result').text
        assert '1.000 (frame 2)' in result and '(frame 4)' in result and 'falls below' in result,result
        answer=ask()
        assert '(frame 2)' in answer and '(frame 4)' in answer and 'falls below' in answer and 'projected arm lengths' in answer,answer
        comparison=b.find_element('xpath','//summary[text()="Compare the two sampled peaks"]')
        comparison.click()
        def peak_captions(driver):
            nodes=driver.find_elements('css selector','#phrase-answers details[open] .phrase-views figcaption')
            texts=[node.text for node in nodes]
            return texts if len(texts)==2 and all('after marking' in t for t in texts) else None
        captions=wait.until(peak_captions)
        assert 'original · camera 1 · frame 2' in captions[0] and 'retry · camera 1 · frame 4' in captions[1],captions
        candidates=Select(comparison.find_element('xpath','..').find_element('css selector','select[aria-label="original peak candidate"]'))
        candidates.select_by_value('1')
        wait.until(lambda d:'original · camera 1 · frame 1' in peak_captions(d)[0])
        assert 'within height error' in candidates.first_selected_option.text
        assert 'retry · camera 1 · frame 4' in peak_captions(b)[1]
        for status, expected in [('changed','cannot be judged'),('uncertain','could not confirm')]:
            Select(b.find_element('id','view-status')).select_by_value(status)
            assert expected in b.find_element('id','interval-result').text
            assert not b.find_elements('css selector','#phrase-answers article')
            view_answer=ask()
            assert expected in view_answer and '(frame 4)' in view_answer,view_answer
        phrase('retry',5,[[.25,None],[.10,.59]])
        assert view.first_selected_option.get_attribute('value')=='uncertain'
        view.select_by_value('setup')
        missing=b.find_element('id','interval-result').text
        assert '1/2 retry' in missing and 'uncertain' in missing,missing
        partial=ask()
        assert '1/2 retry' in partial and 'uncertain' in partial,partial
        phrase('retry',7,[[.25,.9],[.1,.59]],1800)
        view.select_by_value('setup')
        gap_result=b.find_element('id','interval-result').text
        assert '2/2 retry' in gap_result and 'gap between samples' in gap_result,gap_result
        gap_answer=ask()
        assert 'gap between samples' in gap_answer and 'uncertain' in gap_answer,gap_answer
        boundaries={}
        for name,seq,lead,tail in [('leading',9,1800,0),('trailing',11,0,1800)]:
            phrase('retry',seq,[[.25,.9],[.1,.59]],lead_ms=lead,tail_ms=tail)
            view.select_by_value('setup')
            local=b.find_element('id','interval-result').text
            spoken=ask()
            assert 'interval boundary' in local and 'interval boundary' in spoken,(local,spoken)
            assert 'uncertain' in local and 'uncertain' in spoken,(local,spoken)
            boundaries[name]=dict(display=local,answer=spoken)
        phrase('original',13,[[.2,.9],[.10,.5]],sources=['1'*32]*2)
        camera_changes={}
        for name,seq,sources in [('between',15,['2'*32]*2),('during',17,['1'*32,'2'*32])]:
            phrase('retry',seq,[[.25,.9],[.10,.59]],sources=sources)
            view.select_by_value('setup')
            local=b.find_element('id','interval-result').text
            spoken=ask()
            for text in (local,spoken):
                assert '2/2 original, 2/2 retry' in text and 'primary camera source changed' in text and 'falls below' not in text,text
            camera_changes[name]=dict(display=local,answer=spoken)
        orientation_checks={}
        phrase('original',19,[[.2,.9],[.10,.5]],sources=['1'*32]*2,dimensions=[[480,360]]*2)
        for name,seq,dims,changed in [('between',21,[[360,480]]*2,True),
                                      ('during',23,[[480,360],[360,480]],True),
                                      ('same_shape',25,[[480,360],[320,240]],False)]:
            phrase('retry',seq,[[.25,.9],[.10,.59]],sources=['1'*32]*2,dimensions=dims)
            view.select_by_value('setup')
            local=b.find_element('id','interval-result').text
            spoken=ask()
            for text in (local,spoken):
                assert ('primary image orientation changed' in text)==changed,text
                if changed:assert 'uncertain' in text and 'falls below' not in text,text
            orientation_checks[name]=dict(display=local,answer=spoken)
        phrase('original',27,[[.10,.59],[.10,.59]])
        phrase('retry',29,[[.10,.57],[.10,.57]])
        view.select_by_value('setup')
        crossing=b.find_element('id','interval-result').text
        assert '0.086 to 0.106 projected arm lengths' in crossing and 'inconclusive' in crossing,crossing
        near_answer=ask()
        assert 'inconclusive' in near_answer,near_answer
        b.find_element('xpath','//summary[text()="Teacher review of this answer"]').click()
        form=b.find_element('css selector','#phrase-answers details[open] form')
        for field in ('change','evidence','wording'):
            Select(form.find_element('name',field)).select_by_value('yes')
        form.find_element('name','reason').send_keys('Scripted range crossing test.')
        b.execute_script("""
          const create=URL.createObjectURL.bind(URL);
          URL.createObjectURL=blob=>{
            if(blob.type==='application/json')blob.text().then(text=>window.savedRangeReview=JSON.parse(text));
            return create(blob);
          };
        """)
        form.find_element('css selector','[type=submit]').click()
        review=wait.until(lambda d:d.execute_script('return window.savedRangeReview'))
        assessment=review['sampled_threshold_assessment']
        assert assessment in crossing,assessment
        import tempfile
        with tempfile.TemporaryDirectory(dir=Path.home()) as folder:
            stamp=review['timing']
            timing=dict(protocol=review['protocol'],planned_camera_count=2,room_id=stamp['room_id'],
                        observations=[[],[]],phrase_questions=[dict(stamp,status='answered')])
            b.switch_to.new_window('tab')
            b.get('https://arpa.net.ai/dancecoach/10/review/')
            for field,obj in [('timing',timing),('teacher',review)]:
                path=Path(folder)/(field+'.json')
                path.write_text(json.dumps(obj))
                b.find_element('id',field).send_keys(str(path))
            wait.until(lambda d:assessment in d.find_element('id','results').text)
            b.close()
            b.switch_to.window(b.window_handles[0])
        Path(__file__).with_name('threshold-range-browser.json').write_text(json.dumps(dict(
            fixture='Constructed projected wrist observations in public browser room',
            live=crossing,answer=near_answer,reopened_assessment=assessment),indent=2)+'\n')
        Path(__file__).with_name('arm-criterion-browser.json').write_text(json.dumps(dict(
            side_by_side_citations=captions,camera_changes=camera_changes,orientation_checks=orientation_checks,boundary_gaps=boundaries,unconfirmed_retry_answer=initial_answer,body_size_checks=sizes,fixture='Constructed shoulder/elbow/wrist observations in a deployed browser room',result=result,
            answer=answer,uncertain_view_answer=view_answer,missing=missing,missing_answer=partial,gap_result=gap_result,gap_answer=gap_answer,poll_resumed_after_interruption=True),indent=2)+'\n')
    finally:
        click('close')
