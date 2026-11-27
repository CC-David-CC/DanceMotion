"""Verify cue-relative comparisons on the deployed local-file rehearsal review."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

folder = Path(__file__).resolve().parent
teacher = json.loads((folder/'setup-browser.json').read_text())['scripted_answer_review']
teacher['criterion'].pop('sample_error',None)
teacher['view_status'] = 'setup'
teacher['criterion']['timing_cue'] = 'Second bell'
stamp = teacher['timing']
q = dict(turn_id=stamp['turn_id'], camera=1, status='answered', evidence=stamp['evidence'])
rows = [dict(frame=i+1, draw_ms=t, clock_error_ms=5) for i,t in enumerate((1000,1200,1400,3000,3200,3400))]
timing = dict(protocol=teacher['protocol'], room_id=stamp['room_id'], observations=[rows,[]], phrase_questions=[q])
reference = dict(protocol=teacher['protocol'], room_id=stamp['room_id'], camera=1, marks=[
    dict(boundary=name,room_ms=t) for name,t in zip(('original start','original end','retry start','retry end'),(1000,1400,3000,3400))],
    phrases={key:dict(dancer='Inez',cue='second  BELL',cue_mark=dict(room_ms=t,clock_error_ms=5))
             for key,t in [('original',900),('retry',2900)]})
# Exercise the live phrase endpoint with nonconsecutive equal maxima. The
# middle value rounds to the same display height but is a different sample.
api='https://arpa.net.ai/dancecoach/private/rooms'
with urlopen(Request(api,method='POST',headers={'Origin':'https://arpa.net.ai'}),timeout=10) as response:
    room=json.load(response)
endpoint=api+'/'+room['id']
headers={'Authorization':'Bearer '+room['viewer'],'Content-Type':'application/json'}
try:
    def samples(start,heights):
        return [dict(frame=start+i,time_s=i*.2,height=h) for i,h in enumerate(heights)]
    body=dict(question='Compare the left wrist height in both repetitions. Cite both.',side='left',
              original=samples(1,[1,0.999,1]),retry=samples(4,[0,2,0]))
    with urlopen(Request(endpoint+'/1/phrase-chat',headers=headers,data=json.dumps(body).encode()),timeout=55) as response:
        produced=json.load(response)['events']
    assert [(e['id'],e['peak_frames']) for e in produced]==[('original',[1,3]),('retry',[5])]
finally:
    with urlopen(Request(endpoint,method='DELETE',headers=headers),timeout=10): pass
opts = webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
evidence={}
phone_edge_evidence={}
with TemporaryDirectory(dir=Path.home()) as tmp, webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    for case in ('later','unresolved','missing sample','different dancer','conflicting citation','different cue','changed view','changed lens','cue in earlier view','reference in other view','changed capture source','portrait retry','unknown bound','wrong agreed cue','legacy','tied maxima','later tied maxima','wide middle bound','camera interruption','boundary gap','phone start gap','phone end gap','phone edge at limit','near-maximum','missing candidates','live candidates','bounded taps','one tap bound','height and tap bounds'):
        ref, t, timing_case = deepcopy(reference), deepcopy(teacher), deepcopy(timing)
        if case not in ('legacy','live candidates'):
            for e in t['intervals']: e['peak_frames']=[e['peak_frame']]
        if case in ('tied maxima','wide middle bound'):
            t['intervals']=deepcopy(produced)
            if case=='wide middle bound':
                t['intervals'][0]['peak_frames']=[1,2,3]
                timing_case['observations'][0][1]['clock_error_ms']=400
        if case=='later tied maxima': t['intervals'][1]['peak_frames']=[5,6]
        if case in ('near-maximum','missing candidates'):
            t['criterion']['sample_error']=0.1
            t['intervals'][0]['possible_peak_frames']=[1,3]
            t['intervals'][1]['possible_peak_frames']=[5]
            if case=='missing candidates': del t['intervals'][0]['possible_peak_frames']
        if case in ('bounded taps','one tap bound','height and tap bounds'):
            ref['phrases']['original']['cue_mark'].update(tap_error_ms=100,tap_error_basis='Scripted')
            if case!='one tap bound':
                ref['phrases']['retry']['cue_mark'].update(tap_error_ms=150,tap_error_basis='Scripted')
        if case=='unresolved': ref['phrases']['retry']['cue_mark']['room_ms']=3090
        if case=='missing sample': t['intervals'][1]['measurable']-=1
        if case=='wrong agreed cue':
            for phrase in ref['phrases'].values(): phrase['cue']='First bell'
        if case=='boundary gap': t['intervals'][1]['end_gap_s']=1.8
        if case.startswith('phone '):
            # Seven consecutive samples a second apart. Even with a 1.8 s edge
            # missing, the cited six seconds cover over 70% of the marked phrase.
            samples=timing_case['observations'][0]
            samples[3:]=[dict(frame=4+i,draw_ms=6000+i*1000,clock_error_ms=5) for i in range(7)]
            for citation in (t['timing']['evidence'][1],timing_case['phrase_questions'][0]['evidence'][1]):
                citation['last_frame']=10
            t['intervals'][1].update(last_frame=10,sequence_count=7,measurable=7,samples=7,max_sample_gap_s=1)
            ref['marks'][2]['room_ms']=4200 if case=='phone start gap' else 6000
            ref['marks'][3]['room_ms']={'phone start gap':12000,'phone edge at limit':13500,'phone end gap':13800}[case]
            ref['phrases']['retry']['cue_mark']['room_ms']=5900
        if case=='camera interruption':
            timing_case['observations'][0][-1]['draw_ms']+=2000
            ref['marks'][-1]['room_ms']+=2000
        if case in ('live candidates','height and tap bounds'):
            t['criterion']['sample_error']=2.6
            assert t['intervals'][1]['possible_peak_frames']==[4,5,6]
        if case=='legacy':
            del t['criterion']['timing_cue']
            for event in t['intervals']: event.pop('peak_frames',None)
        if case=='conflicting citation': t['teacher_cited_dancers']={'original':'Inez','retry':'Mara'}
        if case=='different dancer': ref['phrases']['retry']['dancer']='Mara'
        if case=='different cue': ref['phrases']['retry']['cue']='Count two'
        if case=='portrait retry':
            t['intervals'][0]['image_orientations']=['landscape']
            t['intervals'][1]['image_orientations']=['portrait']
        if case=='changed capture source':
            for i,e in enumerate(t['intervals']): e['camera_sources']=[str(i)*32]
        if case in ('cue in earlier view','reference in other view'):
            for event in t['intervals']:event['camera_sources']=['a'*32]
            for mark in ref['marks']:mark['camera_view']=('a' if case=='cue in earlier view' else 'b')*32
            if case=='cue in earlier view':ref['phrases']['retry']['cue_mark']['camera_view']='b'*32
        if case=='changed lens':
            for mark,lens in zip(ref['marks'],[1,1,2,2]): mark['camera_source']=lens
        if case=='changed view': t['view_status']='changed'
        if case=='unknown bound': timing_case['observations'][0][4]['clock_error_ms']=None
        b.get('https://arpa.net.ai/dancecoach/10/review/')
        for key,record in [('timing',timing_case),('reference',ref),('teacher',t)]:
            path=Path(tmp)/(key+'.json')
            path.write_text(json.dumps(record))
            b.find_element('id',key).send_keys(str(path))
        result=WebDriverWait(b,10).until(lambda d:(s if 'Teacher’s answer review' in (s:=d.find_element('id','results').text) else None))
        assert 'Original sampled wrist peak · frame 1' in result and 'Retry sampled wrist peak · frame 5' in result
        comparison=next((s for s in result.splitlines() if s.startswith('Retry minus original')),None)
        if case.startswith('phone '):
            assert 'Interval overlap 76.92%' in result or 'Interval overlap 80.00%' in result,result
            phone_edge_evidence[case]=dict(overlap=next(line for line in result.splitlines() if line.startswith('Interval overlap') and 'frames 4–10' in line),
                                          warning=next((line for line in result.splitlines() if 'phone reviewer’s phrase uncovered' in line),None),
                                          comparison=comparison)
            if case=='phone edge at limit':
                assert comparison and 'later' in comparison,comparison
            else:
                assert '1.80 s' in result and 'phone reviewer’s phrase uncovered' in result,result
        if case in ('different dancer','conflicting citation'):
            assert 'Both intervals meet the 70% overlap criterion. Same-dancer comparison unresolved.' in b.find_element('id','status').text
            assert 'peak comparison withheld because the dancer identifiers disagree' in result
        if case=='changed capture source': assert 'source changed in the recorded samples' in result
        if case=='portrait retry': assert 'image orientation changed in the recorded samples' in result
        if case in ('cue in earlier view','reference in other view'):assert 'span different camera views' in result and comparison is None
        if case=='changed lens': assert 'Different device cameras' in result
        if case=='boundary gap': assert 'gap at a marked interval boundary' in result
        if case=='wrong agreed cue': assert 'Both independent cue labels must match' in result
        if case in ('tied maxima','wide middle bound','later tied maxima'):
            comparison=next(s for s in result.splitlines() if 'sampled peak time relative to cue ranges' in s)
            expected={'tied maxima':'-0.220 to 0.220','wide middle bound':'-0.415 to 0.415',
                      'later tied maxima':'0.180 to 0.420'}
            assert expected[case] in comparison and 'samples share this maximum' in result,comparison
        elif case=='live candidates':
            assert '-0.420 to 0.420' in comparison and 'order unresolved' in comparison,comparison
        elif case=='bounded taps':
            assert '-0.070 to 0.470' in comparison and 'order is unresolved' in comparison,comparison
        elif case=='height and tap bounds':
            assert '-0.670 to 0.670' in comparison and 'includes the stated height error' in comparison,comparison
        elif case=='one tap bound':
            assert 'Reviewer tap delay' in comparison and 'unknown' in comparison,comparison
        elif case=='near-maximum':
            assert '-0.220 to 0.220' in comparison and 'order unresolved' in comparison,comparison
        elif case=='phone edge at limit': assert comparison
        elif case in ('later','legacy'): assert '0.200 s (clock bound ±0.020 s)' in comparison and 'later' in comparison
        elif case=='unresolved': assert '0.010 s' in comparison and 'order unresolved' in comparison
        else: assert comparison is None
        evidence[case]=comparison
(folder/'peak-timing-browser.json').write_text(json.dumps(dict(fixture='Synthetic room timing and reference marks with a saved scripted teacher review',live_peak_frames={e['id']:e['peak_frames'] for e in produced},results=evidence,phone_edges=phone_edge_evidence),indent=2)+'\n')
