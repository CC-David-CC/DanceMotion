"""Language-model answers scoped to the public authored phrase."""
import hashlib
import math
import re
import json
from pathlib import Path
from threading import BoundedSemaphore
from urllib.request import Request, urlopen
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

REFERENCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
router = APIRouter()
slots = BoundedSemaphore(2)
fixture = Path(__file__).resolve().parents[1] / 'public/dancecoach/1/reference.json'


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list = Field(default_factory=list, max_length=4)


@router.post('/dancecoach/reference-chat')
def answer(query: Question):
    return respond(query, fixture, 'Immediately before a rise can include a flat pause.')


def foot_contact_reply(reply, events, question):
    interval=reply.pop('foot_contact_interval',None)
    recall=reply.pop('contact_note_request',None)
    # An explicit request to quote a named repetition can be resolved from the note itself.
    named=set(re.findall(r'\b(original|retry)\b',question.lower()))
    if (len(named)==1 and re.search(r'^\s*what did the reviewer say\b',question,re.I)
            and re.search(r'\b(feet|foot|shoes?|soles?)\b',question,re.I)
            and not re.search(r'\b(earlier|previous|before|both|first say|originally)\b',question,re.I)):
        interval=named.pop()
        recall='current'
    if not interval:
        return False
    reply['events']=[e for e in events if e['id'] in ('original','retry') and
                     interval in ('both','unspecified',e['id'])]
    if recall:
        lines=[]
        for event in reply['events']:
            current=event.get('reviewer_interpretation')
            previous=event.get('previous_reviewer_interpretation')
            if recall=='revision':
                lines.append(f"For the {event['id']}, the earlier reviewer note was “{previous}”" if previous else
                             f"There is no earlier reviewer note for the {event['id']}.")
            lines.append(f"The current reviewer note for the {event['id']} reads “{current}”" if current else
                         f"There is no saved reviewer note for the {event['id']}.")
        reply['answer']=' '.join(lines) or 'That repetition has no marked interval or reviewer note.'
        reply['producer']['answer_method']='reviewer contact interpretation'
        return True
    reply['answer']=('The wrist measurements cannot establish whether either foot left the floor, '
                     'its clearance, or time in the air.')
    if reply['events']:
        labels=' and '.join(e['id'] for e in reply['events'])
        reply['answer']+=f' You can inspect the {labels} replay.'
    else:
        reply['answer']+=' That repetition has no marked interval to replay.'
    reply['producer']['answer_method']='unmeasured foot contact'
    return True


@router.post('/dancecoach/rehearsal-example-chat')
def rehearsal_example_answer(query: Question):
    path = fixture.parents[1]/'10/review/simulated-raise.json'
    timing, reference, review = json.loads(path.read_text())
    events = []
    for interval in review['intervals']:
        name = interval['id']
        events.append(dict(id=name, interval=name, frame=interval['peak_frame'], camera=interval['camera'],
                           peak_projected_arm_lengths=interval['projected_arm_lengths_at_peak'],
                           measurable=interval['measurable'], expected=interval['sequence_count'],
                           received=interval['samples'], ambiguous_pose_samples=interval['multiple_pose_samples']))
        peak_rows = [row for row in timing['observations'][interval['camera']-1] if row['frame']==interval['peak_frame']]
        starts = [mark for mark in reference['marks'] if mark['boundary']==name+' start']
        if interval['camera']==reference['camera'] and len(peak_rows)==len(starts)==1:
            sample, start = peak_rows[0], starts[0]
            events[-1].update(seconds_after_phone_start_mark=(sample['draw_ms']-start['room_ms'])/1000,
                              equal_peak_count=len(interval['peak_frames']), last_equal_frame=interval['peak_frames'][-1],
                              clock_bound_ms=math.ceil(sample['clock_error_ms']+start['clock_error_ms']))
        pair = interval.get('companion_view', {})
        extra = pair.get('first_complementary')
        if extra:
            events.append(dict(id=name+'-companion', interval=name, frame=extra['primary_frame'],
                               primary_camera=interval['camera'], primary_camera_frame=extra['primary_frame'],
                               other_camera=pair['camera'], other_frame=extra['frame'],
                               sampling_offset_ms=round(extra['gap_ms'],2),
                               sampling_clock_uncertainty_ms=extra['error_ms'],
                               offset_basis='Camera 2 sampling time minus camera 1 sampling time; camera exposure delay unknown.',
                               wrist_height_in_companion_view=(f'{abs(extra["arm_rise"]):.3f} projected arm lengths '
                                   + ('below' if extra['arm_rise']<0 else 'above')+' the shoulder'),
                               companion_only_samples=pair['complementary_pairs']))
        opposite = interval.get('paired_image_heights',{}).get('first')
        if opposite:
            events.append(dict(id=name+'-disagreement', interval=name, frame=opposite['primary_frame'],
                               other_frame=opposite['other_frame'], camera=interval['camera'],
                               other_camera=pair['camera'], primary_percent_height=opposite['primary_height'],
                               other_percent_height=opposite['other_height']))
    record = dict(events=events, scripted_request=review['criterion'], recorded_answer=review['answer'],
                  subject='one simulated dancer performing a right wrist raise',
                  producer_turn=review['timing']['turn_id'])
    reply = respond(query,record,
                   'Discuss this saved rehearsal. Heights are signed above the shoulder in each camera image. '
                   'For peak timing use the sampled peak offset from that repetition’s phone start mark and its clock bound. There is no measured musical cue. Cite the requested peak. '
                   'For changes cite the original and retry peaks. Keep the recorded threshold judgment and explain missing measurements. '
                   'For camera disagreement cite the disagreement event; for wrist visibility only in camera 2 cite the companion event. For a cited pair read both camera frame numbers from that pair. The peak frame belongs to a separate observation. A missing primary measurement makes agreement untestable at that instant. Mention disagreement only if specifically asked about opposite measurements. Use one or two sentences and ordinary language without event IDs or field names. '
                   'Do not infer 3D height, technique, independent identity or musical timing. For follow-ups use the prior interval.',
                   constrain_citations=True,include_producer=True,classify_wrist_comparison=True,
                   classify_physical_distance=True,foot_contact_scope=True,peak_timing_basis="right wrist, phone start mark")
    selected_peak = reply.pop('phone_peak')
    side = reply.pop('wrist_comparison')
    physical=reply.pop('physical_distance_request')
    if foot_contact_reply(reply,events,query.question):
        return reply
    if physical:
        reply['answer']='These camera measurements establish projected wrist height relative to the shoulder. The recording has no measured wrist height in centimeters.'
    elif selected_peak:
        if re.search(r'\b(?:how much (?:earlier|later)|(?:peak|peaked) (?:earlier|later))\b',query.question,re.I):
            selected_peak='compare'
        chosen=[event for event in events if event['id'] in ('original','retry') and
                selected_peak in (event['id'],'both','compare') and 'seconds_after_phone_start_mark' in event]
        reply['events']=chosen
        reply['answer']=' '.join(
            f"On the {event['id']}, the first sample at the highest measured right-wrist position was {event['seconds_after_phone_start_mark']:.3f} s "
            f"after the phone start mark at frame {event['frame']} (clock bound ±{event['clock_bound_ms']} ms)."
            for event in chosen) or 'The sampled peak time relative to the phone start mark is unavailable.'
        if len(chosen)==2:
            first, retry = chosen
            delta = retry['seconds_after_phone_start_mark']-first['seconds_after_phone_start_mark']
            reply['answer']+=f" Relative to their respective start marks, the retry’s first maximum was {abs(delta):.3f} s "+('later.' if delta>=0 else 'earlier.')
        for event in chosen:
            if event['equal_peak_count']>1:
                reply['answer']+=(f" {event['equal_peak_count']} {event['id']} samples shared that height, "
                                  f"the last at frame {event['last_equal_frame']}.")
            if event['measurable']<event['expected']:
                reply['answer']+=(f" Only {event['measurable']} of {event['expected']} {event['id']} samples had a measurable wrist.")
        if len(chosen)==2:
            reply['answer']+=' The order of the dancer’s physical peaks is unresolved.'
    elif side=='right':
        reply['answer']=review['answer']
        reply['events']=[event for event in events if event['id'] in ('original','retry')]
    elif side=='left':
        reply['answer']='The requested change and both measured peaks were for the right wrist. A left-wrist comparison is unavailable.'
        reply['events']=[]
    return reply


class DuetReview(BaseModel):
    camera: Literal['front','diagonal']
    subject: Literal['red','green']
    tick: int = Field(ge=0,le=26)
    reading: Literal['above shoulder','at or below shoulder','uncertain']
    revision: int = Field(ge=1)


class DuetQuestion(Question):
    reviews: list[DuetReview] = Field(default_factory=list,max_length=108)


@router.post('/dancecoach/duet-chat')
def duet_answer(query: DuetQuestion):
    path=fixture.parents[1]/'7/crossing/duet-observations.json'
    record=json.loads(path.read_text())
    heights=record.pop('frame_heights')
    paired={}
    for review in query.reviews:
        height=heights[f'{review.camera}-{review.subject}'].get(str(review.tick))
        sample=dict(id=f'sample-{review.revision}',camera=review.camera,subject=review.subject,
                    time_s=review.tick/10,height_arm_lengths=height,producer='ViTPose exact frame')
        record['events'].append(sample)
        record['events'].append(dict(id=f'review-{review.revision}',camera=review.camera,subject=review.subject,
                                     time_s=review.tick/10,observation=review.reading,
                                     producer='visitor visual review of right wrist at this frame'))
        paired[f'review-{review.revision}']=(review,sample,record['events'][-1])
    reply=respond(query,record,
        'Use the current visitor reviews when discussing corrected observations. Attribute each review to the visitor '
        'and cite its review ID. A reviewer can judge apparent height but did not measure the 0.1 arm-length threshold. '
        'The original camera estimates are independently recorded. For a discrepancy cite both the review and the relevant '
        'camera record. Later corrections supersede prior discussion for that subject, camera and frame. '
        'An uncertain review cannot confirm height. Discuss this sampled duet. Subjects are associated by costume color. '
        'Use the front view for witnessed order when unspecified. Compare first qualifying samples in the same camera, '
        'giving each time and the difference when supported. The first detection bounds evidence availability; '
        'the actual start of a movement is unknown. A sample cited for no qualifying observation shows the highest '
        'available estimate only. Its time is never an observed clearance. Do not infer that the dancer failed, '
        'or diagnose technique or timing against music. Cite the relevant subject and view for each claim.',
        constrain_citations=True,include_producer=True,review_ids=list(paired))
    selected=reply.pop('review_summary',None)
    if selected:
        review,sample,mark=paired[selected]
        height=sample['height_arm_lengths']
        reading=('The pose model had no usable wrist estimate at that frame.' if height is None else
                 f'The pose model placed the wrist {abs(height):.3f} projected arm lengths '
                 f'{"above" if height>=0 else "below"} its shoulder in that image.')
        reply['answer']=(f'At {mark["time_s"]:.1f} s in the {review.camera} view, your reading for the '
                         f'{review.subject} dancer’s right wrist was “{review.reading}”. {reading}')
        if review.reading=='uncertain':
            reply['answer']+=' Your latest review leaves clearance unconfirmed.'
        reply['events']=[mark,sample]
        reply['producer']['answer_method']='model-selected review and exact-frame comparison'
    return reply


@router.post('/dancecoach/camera-chat')
def camera_answer(query: Question):
    observations = fixture.parents[1] / '2' / 'observations.json'
    return respond(query, observations, 'Use measured RGB threshold intervals. Report pixels and detected durations. Physical joint heights and true phase boundaries are unknown.')


@router.post('/dancecoach/comparison-chat')
def compare_rises(query: Question):
    record = fixture.parents[1] / '5' / 'comparison.json'
    return respond(query, record, 'Use each repetition’s authored cue as its timing origin. '
                   'Distinguish visible threshold crossings from physical onset. Cite both rises for comparisons.')


@router.post('/dancecoach/lab-chat')
def lab_answer(query: Question):
    record = json.loads((fixture.parents[1] / '6' / 'events.json').read_text())
    sessions = {}
    for event in record['events']:
        sessions.setdefault(event['session'], []).append(event['label'])
    catalog = {'events': [dict(id=f'r{i}', recording=name, topics=labels)
                          for i,(name,labels) in enumerate(sessions.items())]}
    instruction = ('Select recordings that support the question, using the prior recording name for follow-ups. '
                   'Return an empty answer string. Nominate up to two closest matching r-number IDs from this group, best match first.')
    candidates = []
    batch = []
    size = 0
    for item in catalog['events']:
        width = len(json.dumps(item))
        if batch and size + width > 4200:
            candidates.extend(respond(query, {'events':batch}, instruction, select_recordings=True)['events'])
            batch = []
            size = 0
        batch.append(item)
        size += width
    if batch:
        candidates.extend(respond(query, {'events':batch}, instruction, select_recordings=True)['events'])
    if len(candidates) > 1:
        names = candidates
        candidates = respond(query, {'events':names}, instruction + ' Prefer the most specific matching recording.',
                             select_recordings=True)['events']
    selected = {item['recording'] for item in candidates}
    record['events'] = [e for e in record['events'] if e['session'] in selected]
    return respond(query, record,
                   'For coverage use the measured and total sample counts in the coverage event and cite it. Multiple samples may share a single availability interval. Never count intervals as samples. '
                   'These are simulated measurements. Identify first sampled impact separately from loss of balance. When asked for impact loads, give the recorded total nonsole load and the individual collision surface loads in newtons. Subsample impact order is unknown.')




class ReviewedWrist(BaseModel):
    vitpose_visible_at_tap: bool = False
    number: int = Field(gt=0)
    tick: int = Field(ge=0,le=240,multiple_of=10)
    method: Literal['reviewer selection','RGB optical flow','reviewer skipped unclear sample']
    depth_cm: float | None = Field(default=None,gt=0,allow_inf_nan=False)


class WristReviewQuestion(Question):
    take: Literal['right912small','wave914small']
    observations: list[ReviewedWrist] = Field(min_length=1,max_length=100)
    current_tick: int = Field(ge=0,le=240,multiple_of=10)


@router.post('/dancecoach/wrist-review-chat')
def wrist_review_answer(query: WristReviewQuestion):
    end = 170 if query.take=='right912small' else 240
    if query.current_tick>end:
        raise HTTPException(422,'Sample outside recording')
    events=[]
    previous={}
    last_number=0
    last_tick=-1
    for row in query.observations:
        if row.number<=last_number or not last_tick<=row.tick<=query.current_tick:
            raise HTTPException(422,'Observations must follow recording order')
        last_number,last_tick=row.number,row.tick
        event=dict(id=f'o{row.number}',time_s=row.tick/50,tick=row.tick,method=row.method,
                   depth_cm=row.depth_cm,status='latest at this sample')
        if row.method=="reviewer selection" and row.vitpose_visible_at_tap:
            event["visual_aid"]="ViTPose stereo suggestions visible during one or both reviewer taps"
        prior=previous.get(row.tick)
        if prior:
            prior['status']='superseded'
            event['supersedes']=prior['id']
            if row.depth_cm is not None and prior['depth_cm'] is not None:
                event['depth_revision_cm']=round(row.depth_cm-prior['depth_cm'],2)
        previous[row.tick]=event
        events.append(event)
    record=dict(events=events,current_time_s=query.current_tick/50,session=query.take,
                subject='reviewer-identified right wrist of one simulated dancer',
                source='visitor review in calibrated front and moving images; browser-computed depths')
    return respond(query,record,'Answer about this visitor review. A visual_aid indicates the reviewer could see model suggestions while tapping. The reviewer selected the final points. Depth is distance along the front camera optical axis. '
                   'A same-sample revision changes the estimate at a single instant. Cite both old and new observations '
                   'when explaining a correction. For the current reading use the latest observation at current_time_s; '
                   'null or absent means unavailable. Reuse the last discussed sample for follow-ups. Mark superseded '
                   'values as earlier estimates. Height above floor, anatomical accuracy and dance technique are unknown.',
                   constrain_citations=True,include_producer=True)


class WristChoice(BaseModel):
    tick: int = Field(ge=0, le=240, multiple_of=10)
    side: Literal[0, 1]


class WristCorrectionQuestion(Question):
    choices: list[WristChoice] = Field(min_length=1, max_length=25)
    current_tick: int = Field(ge=0, le=240, multiple_of=10)


@router.post('/dancecoach/wrist-identity-chat')
def wrist_identity_answer(query: Question):
    record = fixture.parents[1]/'10/wrist-track/identity-record.json'
    return respond(query, record, 'This is a retrospective audit of the open-arms clip. '
                   'Discuss tracking errors separately from the performance. Cite the sample or samples asked about. '
                   'Two wrong wrists at the same instant are one event. For first, last, and subsequent samples use '
                   'sample times in seconds. A margin of two pixels or less is ambiguous in that view. '
                   'Use the cited event times for follow-ups. Technique quality is unknown.',
                   constrain_citations=True, include_producer=True)


@router.post('/dancecoach/wrist-correction-chat')
def wrist_correction_answer(query: WristCorrectionQuestion):
    frames = json.loads((fixture.parents[1]/'10/wrist-track/correction/frames.json').read_text())
    selected = {c.tick:c.side for c in query.choices}
    available = {f['tick'] for f in frames if 'world' in f}
    if len(selected)!=len(query.choices) or not selected.keys() <= available:
        raise HTTPException(422,'Select one available candidate per corrected frame')
    events = []
    assigned = {}
    origins = {}
    for frame in frames:
        tick = frame['tick']
        side = None
        if tick in selected:
            side = selected[tick]
            state = 'visitor identified candidate '+('A','B')[side]+' as right'
        elif frame.get('previous_tick') in assigned:
            side = assigned[frame['previous_tick']] ^ frame['flip']
            state = 'followed visitor identification'
        elif 'world' in frame:
            state = 'candidate pair available, identity unresolved'
        else:
            state = frame['status']
        if side is not None:
            assigned[tick] = side
            origins[tick] = tick if tick in selected else origins[frame['previous_tick']]
        if events and events[-1]['reading']==state and events[-1].get('selection_tick')==origins.get(tick) and tick not in selected:
            events[-1].update(end_s=frame['time_s'],end_tick=tick)
            events[-1]['samples'] += 1
        else:
            events.append(dict(id=f'w{tick}',tick=tick,end_tick=tick,start_s=frame['time_s'],
                               end_s=frame['time_s'],samples=1,reading=state,selection_tick=origins.get(tick)))
    record=dict(events=events,session='speckled wave 914, simulated dancer, two calibrated views',
                current_replay_s=frames[query.current_tick//10]['time_s'],sampling_interval_s=.2)
    reply = respond(query,record,'Discuss the whole saved replay unless the user specifies a time. '
                   'For the first gap after a selection, give the first unavailable sample and cite that interval. '
                   'Separate the visitor selection instant from subsequent linked samples. Letters A and B are '
                   'local candidates. Followed identity comes from the visitor. Anatomical correctness and movement '
                   'during gaps are unknown. Preserve sample times exactly. Cite only relevant intervals.',
                   constrain_citations=True,include_producer=True,correction_anchors=list(selected))
    anchor=reply.pop('selection_tick')
    intent=reply.pop('coverage_request')
    if intent!='other' and anchor in selected:
        subsequent=[e for e in events if e['tick']>anchor]
        following=[]
        for e in subsequent:
            if e['reading']!='followed visitor identification':
                break
            following.append(e)
        mark=next(e for e in events if e['tick']==anchor)
        first_gap=next(iter(subsequent[len(following):]),None)
        if intent=='first gap' and first_gap and not first_gap['reading'].startswith('visitor'):
            reply.update(answer=f"The first sample without a tracked right wrist after your selection was "
                                f"{first_gap['start_s']:.2f} s ({first_gap['reading']}).",
                         events=[mark,first_gap])
        elif intent=='all linked samples':
            spans=[e for e in subsequent if e.get('selection_tick')==anchor and e['reading']=='followed visitor identification']
            times=[(f"{e['start_s']:.2f} s" if e['samples']==1 else
                    f"{e['start_s']:.2f}–{e['end_s']:.2f} s") for e in spans]
            count=sum(e['samples'] for e in spans)
            answer=f"Your selection at {mark['start_s']:.2f} s carried to {count} later samples"
            answer+=(" at "+", ".join(times)+"." if spans else ".")
            reply.update(answer=answer,events=[mark,*spans])
        elif intent=='linked samples':
            count=sum(e['samples'] for e in following)
            answer=(f"Your selection at {mark['start_s']:.2f} s carried to {count} consecutive later samples, "
                    f"from {following[0]['start_s']:.2f} to {following[-1]['end_s']:.2f} s."
                    if following else f"No consecutive later sample followed your selection at {mark['start_s']:.2f} s.")
            reply.update(answer=answer,events=[mark,*following])
        elif intent=='first gap':
            reply.update(answer="There was no recorded gap between this selection and the next selection or the end of the replay.",events=[mark,*following])
    return reply


class WaveQuestion(Question):
    clip: Literal['wave','raise']
    count_two_s: float | None = Field(default=None,ge=0,le=5.4)


@router.post('/dancecoach/wave-chat')
def wave_answer(query: WaveQuestion):
    path=fixture.parents[1]/'10'/'wave-check'/f'supported-{query.clip}-events.json'
    if query.count_two_s is not None and query.count_two_s > {'wave':4.6,'raise':5.4}[query.clip]:
        raise HTTPException(422,'Cue falls outside this recording')
    observations=json.loads(path.read_text())
    events=[]
    ordinal=0
    for interval in observations['intervals']:
        frames=interval['excursion_frames']
        for i in range(0,len(frames),2):
            pair=frames[i:i+2]
            if len(pair)==2:
                ordinal+=1
                label=f'Wave {ordinal}'
            else:
                label='Unpaired sweep'
            events.append(dict(id=f'e{len(events)+1}',label=label,sweep_frames=pair,
                               start_s=pair[0]/50,end_s=pair[-1]/50))
    record=dict(events=events,complete_waves=observations['complete_cycles'],criterion=observations['criterion'],
                subject='one simulated dancer',observed_side='right',fps=50,
                visitor_marked_count_two_s=query.count_two_s,other_cues=[])
    reply=respond(query,record,'Answer from the two-camera tracker. A complete wave requires two alternating sweeps. '
                   'Times mark threshold crossings; exact movement onset and ending are unknown. '
                   'For a selected wave cite only that wave. For a count cite the counted waves or the unpaired sweep. '
                   'For a missing repetition explicitly say the tracker found no such complete wave. '
                   'No teacher rubric, speed measurement, or technique rating was supplied. '
                   'Do not infer technique, intent or dancer identity.',constrain_citations=True,include_producer=True,
                   classify_wave_timing=True)
    compare_spans=reply.pop('compare_wave_timing')
    question=query.question.casefold()
    count_two=re.search(r'\b(?:(?:count|beat)\s*(?:two|2)|second beat)\b',question)
    numbered_cues=re.findall(r'\b(?:count|beat)\s*(one|two|three|four|five|six|seven|eight|\d+)\b',question)
    other_cue=any(n not in ('2','two') for n in numbered_cues)
    cue_request=count_two or other_cue or re.search(r'\b(?:beats?|cues?|downbeat|music)\b',question)
    if cue_request:
        if re.search(r'\b(first|second) wave\b',question) and not re.search(r'\b(?:both|compare|first and second)\b',question):
            ordinal='1' if 'first wave' in question else '2'
            reply['events']=[event for event in events if event['label']=='Wave '+ordinal]
        cue=query.count_two_s if count_two and not other_cue else None
        if cue is None:
            reply['answer']='The recording has no timestamp for that cue. The sweep times alone cannot establish beat alignment.'
        else:
            reply['answer']=f'You marked count two at {cue:.2f} s.'
            for event in reply['events']:
                offsets=[frame/50-cue for frame in event['sweep_frames']]
                times=' and '.join(f'{abs(value):.2f} s '+('before' if value<0 else 'after') if abs(value)>=.005
                                   else 'at the mark' for value in offsets)
                reply['answer']+=f" {event['label']} crossed the sweep threshold {times}."
            if not reply['events']:
                reply['answer']+=' No matching measured wave is selected.'
            reply['answer']+=' The intended crossing time is unknown.'
        reply['producer']['answer_method']='visitor cue comparison'
    elif compare_spans:
        complete=[event for event in events if len(event['sweep_frames'])==2]
        if len(complete)==2:
            first,second=complete
            def span(event):
                a,b=event['sweep_frames']
                return (b-a)/record['fps']
            delta=span(second)-span(first)
            difference=(f'The second span was {abs(delta):.2f} s '+('longer.' if delta>0 else 'shorter.')
                        if delta else 'Their measured spans were equal.')
            reply['answer']=(f'The time between the two recorded sweep crossings was {span(first):.2f} s '
                             f'for the first wave and {span(second):.2f} s for the second. {difference} '
                             'Hand speed and full movement duration are unknown from these crossings.')
            reply['events']=complete
            reply['producer']['answer_method']='measured crossing spans'
    return reply


ImageCoordinate = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
ImagePoint = tuple[ImageCoordinate, ImageCoordinate]
CameraMarks = tuple[ImagePoint, ImagePoint]


class IdentificationQuestion(Question):
    first: CameraMarks
    later: CameraMarks | None
    proposal: CameraMarks | None = None
    revision: bool = False


def shoulder_level_reading(values):
    """Whether both camera images support the same shoulder-level description."""
    if len(values)!=2:
        return 'insufficient views'
    if min(values) < 0 < max(values):
        return 'camera estimates disagree'
    if min(abs(value) for value in values)<0.1:
        return 'too close to shoulder level'
    return 'above in both images' if min(values)>0 else 'below in both images'


@router.post('/dancecoach/identification-chat')
def identification_answer(query: IdentificationQuestion):
    import math
    path=fixture.parents[1]/'7/identify/fixture.json'
    observations=json.loads(path.read_text())
    candidates=observations['candidates']
    proposal=query.model_dump(mode='json')['proposal']
    if proposal is not None and proposal not in candidates:
        raise HTTPException(422,'Unknown later model proposal.')
    offsets=[round(math.hypot((p[0]-m[0])*640,(p[1]-m[1])*480),2)
             for p,m in zip(query.proposal or (),query.later or ())]
    agrees=all(math.hypot((p[0]-m[0])*640,(p[1]-m[1])*480)<=15 for p,m in zip(query.proposal or (),query.later or ()))
    events=[dict(id='reviewer-identification',frame=16,start_s=.32,views=['front','diagonal'],
                 marks=query.first,producer='reviewer pelvis selections'),
            dict(id='later-review',frame=34,start_s=.68,views=['front','diagonal'],marks=query.later,
                 producer='independent later reviewer taps compared with frozen ViTPose stereo proposals',
                 proposal=proposal,offsets_px=offsets,agreement_limit_px_per_camera=15,
                 outcome='reviewer could not identify dancer in later views' if query.later is None else 'withheld' if proposal is None else 'agreement' if agrees else 'disagreement')]
    for event in events:
        arms={}
        if event['frame']==16 or event['outcome']=='agreement':
            for view,mark in zip(('front','orbit'),event['marks']):
                samples=observations['arm_samples'][str(event['frame'])][view]
                xy=(640*mark[0],480*mark[1])
                nearby=[p for p in samples if math.dist(xy,p['pelvis_px'])<=15]
                if len(nearby)==1 and nearby[0]['arms']:
                    arms['diagonal' if view=='orbit' else view]=nearby[0]['arms']
        event['projected_arms']=arms
        event['shoulder_level_by_side']={
            side:shoulder_level_reading([view[side]['wrist_above_shoulder_arm_lengths']
                                         for view in arms.values() if side in view])
            for side in ('left','right')}
    changes={}
    for view,arms in events[0]['projected_arms'].items():
        later=events[1]['projected_arms'].get(view,{})
        changes[view]={side:round(later[side]['wrist_above_shoulder_arm_lengths']
                                  -arm['wrist_above_shoulder_arm_lengths'],3)
                       for side,arm in arms.items() if side in later}
    return respond(query,dict(events=events,revised_selection=query.revision,
                   estimated_rise_change_by_camera=changes,pose_model=observations['pose_model']),
        'The current reviewer identified one dancer at the initial instant. The laptop selected the later '
        'stereo pelvis proposal by proximity to that initial 3D point, before revealing the later reviewer taps. '
        'Use the later-review outcome. A withheld proposal means the model could not select a unique nearby match. '
        'If the reviewer could not identify the dancer at the later instant, the match remains unverified. Agreement means proximity to reviewer taps in both images. Dancer name, movement quality and identity '
        'between these two instants are unknown. For a comparison cite both events. A revised selection '
        'supersedes earlier choices for this discussion. For wrist questions use only available same-side, same-view '
        'projected estimates. Positive means above that shoulder in the image, negative below, in projected arm lengths. '
        'Compare using the supplied changes. Identify estimates as camera measurements. Keep camera values separate. '
        'For questions about clearing shoulder level, use shoulder_level_by_side. If cameras disagree, explicitly '
        'say so even when discussing a specific camera. Withhold an overall conclusion about clearing the shoulder. '
        'Absent pairs cannot support a comparison. Physical height, repetitions and continuous motion are unknown.',constrain_citations=True,include_producer=True)


class OcclusionQuestion(Question):
    travel_tick: int | None = Field(default=None, ge=0, le=100)
    travel_anchor: str | None = Field(default=None, max_length=32)
    crossing_tick: int | None = Field(default=None, ge=0, le=100)
    subject: Literal['', 'dancer_001', 'dancer_002'] = ''
    frame: Literal[745, 749, 753, 757] = 745


class DelayedWristQuestion(Question):
    tick: int = Field(ge=0, le=57)
    rendering: Literal['original','fitted']
    after_delivery: bool


@router.post('/dancecoach/delayed-wrist-chat')
def delayed_wrist_answer(query: DelayedWristQuestion):
    folder=fixture.parents[1]/'6/wrist-hold/equal/delay'
    frame=json.loads((folder/'frames.json').read_text())[query.tick]
    estimates=(json.loads((folder/'fitted-wrists.json').read_text())[query.tick]
               if query.rendering=='fitted' else frame)
    capture=frame['capture_s']
    events=[dict(id='capture',sample=query.tick,captured_s=capture,available_s=capture,
                 camera=1,wrist_height=estimates['single'],status='initial estimate')]
    if query.after_delivery:
        paired=estimates['pair_measurable'] and not frame['dropped']
        status=('matching second image arrived' if paired else 'companion frame dropped' if frame['dropped']
                else 'matching second image arrived with insufficient arm landmarks')
        events.append(dict(id='delivery',sample=query.tick,captured_s=capture,available_s=round(capture+.4,2),
                           status=status,paired_height=estimates['paired'] if paired else None,
                           signed_revision=round(estimates['paired']-estimates['single'],3) if paired else None))
    return respond(query,dict(events=events,rendering=query.rendering),
                   'Discuss the selected left wrist in this simulated replay. Values are projected arm lengths '
                   'relative to its shoulder in camera 1. Negative is below, positive above. Round to three decimals. '
                   'Capture and delivery refer to the same instant of the performance. A revision is an updated '
                   'estimate when a second image arrives 0.40 s later. The dancer did not move between estimates. '
                   'If only capture is available the second view is pending and its result is unknown. '
                   'If the companion frame dropped the single-view estimate stands. If landmarks are insufficient '
                   'there is no paired estimate. Give the model values relevant to the question. Physical distance '
                   'and coaching judgments are unknown. Cite capture and delivery when comparing estimates.',
                   constrain_citations=True,include_producer=True)


class WristBridgeQuestion(Question):
    frame: int = Field(ge=0, le=26)


@router.post('/dancecoach/wrist-bridge-chat')
def wrist_bridge_answer(query: WristBridgeQuestion):
    record=json.loads((fixture.parents[1]/'10/wrist-bridge.json').read_text())
    record['viewed_frame']=query.frame
    return respond(query,record,
                   'Discuss the simulated right-wrist track in plain language. Use camera names and frame numbers in the answer; '
                   'keep JSON keys and event IDs out of the prose. Here means the viewed frame. '
                   'Distinguish a missing image from a present image without a tracked wrist. '
                   'The front view can follow the previously selected wrist during the oblique dropout. '
                   'A transfer uses a unique calibrated two-wrist match across the two camera views. '
                   'Cite the event containing the discussed frame. Distances and dance quality are unknown.',
                   constrain_citations=True,include_producer=True)


class HeldBoxQuestion(Question):
    dancer: Literal[1, 2] | None = None
    frame: int = Field(ge=56, le=61)


@router.post('/dancecoach/held-box-chat')
def held_box_answer(query: HeldBoxQuestion):
    samples=json.loads((fixture.parents[1]/'7/held-box/samples.json').read_text())['samples']
    events=[]
    for s in samples:
        frame=s['tick']
        match=s['matched']
        events.append(dict(id=f'frame-{frame}',frame=frame,start_s=round(s['time_s'],2),
                           reference_torso_match='unresolved' if match is None else f'dancer {match+1}',
                           original_box_frame=56,flow_check=s['flow']))
    record=dict(events=events,selected_frame=query.frame,visitor_selected_dancer=query.dancer,source='Front camera in the simulated travel crossing')
    return respond(query,record,
                   'Use visitor_selected_dancer for references to the visitor’s current choice. This choice supersedes earlier selections. '
                   'If the intended dancer is ambiguous, ask which dancer they mean. Selecting a dancer gives no new evidence about torso ownership. '
                   'Answer about these six frames. The box was detected on frame 56 and reused thereafter. '
                   'A reference torso match compares inferred shoulders and hips with the simulated dancers. '
                   'The optical flow check supports continuity when at least three original landmarks remain within '
                   'three pixels of the estimate. An unresolved match cannot establish which dancer supplied the torso. '
                   'Cite the specific frames supporting each answer. Distinguish the first unresolved assignment '
                   'from the first match to a different dancer. Wrist ownership and dance technique are unknown.',
                   constrain_citations=True,include_producer=True)


@router.post('/dancecoach/occlusion-chat')
def occlusion_answer(query: OcclusionQuestion):
    if query.travel_tick is not None:
        path=fixture.parents[1]/'7/travel/observations.json'
        observations=json.loads(path.read_text())
        anchor=observations['anchors'].get(query.travel_anchor)
        if query.travel_anchor is not None and anchor is None:
            raise HTTPException(422,'Unknown fixed-camera observation')
        if anchor is None:
            return dict(answer='Which dancer do you mean? Pause the replay and select a numbered fixed-camera observation.',events=[])
        tick=query.travel_tick
        track=anchor['track']
        segments=json.loads(path.with_name('support.json').read_text())
        linked=next((s['events'] for s in segments if s['track']==track
                     and s['first']<=anchor['frame']<=s['last']),[])
        current=next((e for e in linked if e['first']<=tick<=e['last']),None)
        record=dict(selected=anchor['id'],cursor_s=tick/50,track=track,
                    current_interval=current['id'] if current else None,events=[anchor,*linked])
        return respond(query,record,'Discuss the latest selected fixed-camera observation. The selection overrides earlier '
                       'subject choices, including any in conversation history. Its number is local to that frame. '
                       'Cite the selected observation when asked which dancer or which selection. '
                       'A null track means the visitor identified an image observation but the observer cannot follow it over time. '
                       'The selected frame is a valid selection even when its track is unconfirmed. Across frames, a missing '
                       'current_interval means identity continuity is unknown. Earlier answers and repeated track numbers '
                       'cannot bridge this gap. Fixed is a 2D torso observation with moving-camera support; '
                       'stereo associates the torso across two views. If evidence runs out, say identity is uncertain and ask '
                       'for a new numbered observation. Never infer an identity from screen side, a joint measurement, '
                       'a dance name or technique quality.',constrain_citations=True,include_producer=True)
    if query.crossing_tick is not None:
        record=json.loads((fixture.parents[1]/'7/crossing/fixed-view/observations.json').read_text())
        t=query.crossing_tick/50
        record['cursor_s']=t
        events=record['events']
        record['at_cursor']=next(e['id'] for e in events if e['start_s']<=t<=e['end_s'])
        record['next_stereo']=next((e['id'] for e in events if e['start_s']>t and e['state']=='stereo'),None)
        return respond(query,record,
            'Track 1 is an anonymous estimated association. The left camera is fixed and the right camera moves. '
            'For here or now use at_cursor. For the next two-view observation after here use next_stereo. '
            'A fixed interval records a 2D fixed-camera torso observation only. Stereo records both cameras associating '
            'a torso. Missing means no reported track. A silent camera may still contain the dancer. '
            'No anatomical 3D wrist measurement, performer name, or technique assessment is in this record. '
            'Cite the matching interval for each supported claim.',constrain_citations=True,include_producer=True)
    return respond(query, fixture.parents[1] / '7' / 'events.json',
                   f'The visitor selected frame {query.frame} and conversational subject {query.subject or "unspecified"}. '
                   'For a relative left/right question, use image_order for the explicitly named camera and time. '
                   'If camera is unspecified ask which view. If left_subject is ambiguous, explain that the pelvis projections overlap and ask which dancer. '
                   'There are two dancers. The labeled point does not identify whom a visitor means by she, her, or they. '
                   'If no subject is selected and neither the question nor prior visitor statements identify one, '
                   'respond to an ambiguous personal reference solely by asking which of dancer_001 or dancer_002 '
                   'they mean, with empty evidence. Never infer the intended dancer from the presence of a marker. '
                   'Explicit written clarification identifies the subject. Otherwise use the latest selection. '
                   'Use selected frame when user says here or now; an explicit time overrides it. '
                   'Selection expresses user intent; keep recorded visibility facts intact. Only one point is labeled. '
                   'Ask for clarification if the intended person is ambiguous. Exact transition times between samples are unknown.')


class ReplayQuestion(Question):
    clip: Literal['left', 'right', 'jacks', 'plie', 'pair', 'crossing', 'edges']
    session_s: float = Field(ge=0, le=6)


@router.post('/dancecoach/replay-chat')
def replay_answer(query: ReplayQuestion):
    rows = json.loads((fixture.parents[1] / '9' / f'{query.clip}.json').read_text())
    available = [r for r in rows if r['available_s'] <= query.session_s]
    if not available:
        return dict(answer='The first observation has yet to arrive.', events=[], latest_capture_s=None)
    if query.clip == 'edges':
        reply=respond(query,dict(events=available,latest=available[-1]['id']),
                      'Two copies of a recording occupy the left and right panels throughout. The right copy is phase shifted. '
                      'detected_poses counts camera estimates with cropped search enabled. shoulder_panels identifies the source '
                      'panel containing both estimated shoulders, or unresolved. For now use and cite latest. '
                      'A missing detection is a missed observation. Joint positions and persistent identity are uncertain.')
        reply['latest_capture_s']=available[-1]['capture_s']
        return reply
    if query.clip == 'crossing':
        reply=respond(query,dict(events=available,latest=available[-1]['id']),
            'This evaluation composites two separately filmed performers exchanging sides; the plié layer is in front. '
            'poses_detected counts candidate skeletons. The evaluator checked which source layer owns both estimated shoulder pixels. '
            'Repeated owners mean both detections placed shoulders on one performer. Unresolved means ownership could not be verified. '
            'A no-link transition means the tracker did not link the pair across that step. Reappearing detections alone do not establish identity. '
            'For questions about now cite latest. Only the available prefix is known.')
        reply['latest_capture_s']=available[-1]['capture_s']
        return reply
    if query.clip == 'pair':
        reply=respond(query,dict(events=available,latest=available[-1]['id']),
            'Two source clips were composited side by side with jumping jacks at left and a ballet plié at right. '
            'Both performers are present throughout by construction. poses_detected is the default full-frame detector count drawn in the replay. '
            'For unqualified count questions give the full-frame count. crop_search_pose_count is the separate experiment enabling '
            'the live lateral crop search. For questions about that search compare both counts at the cited time. '
            'With crop search, crop_search_shoulder_only_link is the older association, and crop_search_arm_scaled_link '
            'is the revised association using visible upper arm lengths when projected shoulder width shrinks. Both link fields '
            'describe the transition into the cited sample. The video overlay shows only full-frame detections. '
            'Pair linked means both shoulder centers were associated to the preceding sample. A false link field means '
            'the system could not establish continuity, including for the first sample. For current questions use latest. '
            'Cite the exact sample for observations and use only the prefix available at the question time.')
        reply['latest_capture_s']=available[-1]['capture_s']
        return reply
    if query.clip == 'plie':
        samples=[e for e in available if 'hip_y_pct' in e]
        deepest=max(samples,key=lambda e:e['hip_y_pct']) if samples else None
        record=dict(session_s=query.session_s,source_description='Plié in first position, per recording author.',
                    lowest_hips_observed=deepest,events=available)
        reply=respond(query,record,'Use only the available front-view measurements. Larger hip_y_pct means the '
                      'midpoint of the two projected hips appears lower. knee_gap_pct is horizontal knee separation '
                      'as percent of image width. Report bend depth in projected thigh lengths using hip_drop_thigh_lengths. '
                      'The unit is the mean projected hip-to-knee distance in the upright first sample. For a replay of the completed bend cite the bend interval. '
                      'Its endpoint requires a measured return near the starting posture. Cite the lowest observed '
                      'sample for a question about its time. Metric depth, joint rotation, load and technique quality '
                      'are unknown. The movement name comes from the source description.')
        cited_times = {e['capture_s'] for e in reply['events']}
        cited_ids = {e['id'] for e in reply['events']}
        for interval in available:
            if 'end_s' in interval and interval['id'] not in cited_ids and any(
                interval['capture_s'] <= t <= interval['end_s'] for t in cited_times
            ):
                reply['events'].append(interval)
        reply['latest_capture_s']=samples[-1]['capture_s'] if samples else None
        return reply
    if query.clip == 'jacks':
        samples = [e for e in available if 'height_percent_image' in e]
        record = dict(session_s=query.session_s, events=available)
        reply = respond(query, record, 'Single recorded front view. Report the completed raise count for the '
                        'requested wrist. The two wrists can rise together. Each repetition event becomes '
                        'available on return to shoulder level. For a request to show a repetition cite its '
                        'raise event ID. For current position use the latest sample. Future observations '
                        'are unknown. Height is estimated in percent of image height above the same-side shoulder.')
        reply['latest_capture_s'] = samples[-1]['capture_s']
        return reply
    # Summarize only the available prefix. An ongoing interval ends at the latest sample.
    indices = {0, len(available)-1}
    for side in ('left_px', 'right_px'):
        indices.add(max(range(len(available)), key=lambda i: available[i][side]))
        for i in range(1, len(available)):
            if (available[i][side] > 0) != (available[i-1][side] > 0):
                indices.update((i-1, i))
    indices.update(range(0, len(available), 25))
    events = [dict(id=f"frame-{available[i]['frame']}", **available[i]) for i in sorted(indices)]
    record = dict(session_s=query.session_s, latest_capture_s=available[-1]['capture_s'], events=events)
    reply = respond(query, record, 'This is a replay of incrementally available moving-camera wrist estimates. '
                    'left_px and right_px are estimated wrist heights above the same-side shoulder in image pixels. '
                    'Positive means above. For now use the latest capture. For earlier cite a relevant earlier sample. '
                    'For future times say observations are unavailable. Describe only movements supported so far.')
    reply['latest_capture_s'] = available[-1]['capture_s']
    return reply


def respond(query, record, instructions, *, foot_contact_scope=False, raised_wrist_side=None, peak_timing_basis=None, classify_framing_selection=False, classify_wrist_comparison=False, select_recordings=False, intent_only=False, constrain_citations=False, include_producer=False, classify_physical_distance=False, classify_wave_timing=False, classify_retry_goal=False, review_ids=None, correction_anchors=None):
    if not slots.acquire(blocking=False):
        raise HTTPException(429, 'Coach is busy')
    try:
        reference = record if isinstance(record, dict) else json.loads(record.read_text())
        events = {e['id']: e for e in reference['events']}
        system = ('Answer about this one recording. Only use the supplied record. '
                  f'Resolve follow-ups using prior turns. {instructions} '
                  'Provide a concise answer and cite supporting event IDs in temporal order. '
                  'For a comparison cite both events. For unsupported facts say what is unknown. '
                  'Return JSON with answer (string) and evidence (array of event IDs). Record: '
                  + (json.dumps(reference,separators=(',',':')) if constrain_citations else json.dumps(reference)))
        if raised_wrist_side:
            system += (f' Set raised_wrist_interval when asked how long the {raised_wrist_side} wrist stayed '
                       'above its shoulder in the image. Resolve original, retry or both from the question and prior exchange. '
                       'Use null for peak heights, time to peak, other sides, other thresholds or unrelated questions.')
        if foot_contact_scope:
            system += (' Set foot_contact_interval for a question about the dancer’s foot or shoe leaving the floor, '
                       'support, landing, airborne duration or clearance, including follow-ups. Resolve the interval '
                       'from the question and history: original, retry, both or unspecified. For a different topic use null. '
                       'Classify what the visitor asked, even when the answer is unknown. For example: ' 
                       '"On the retry did both shoes leave the floor?" maps to retry. The wrist observations ' 
                       'contain no shoe-floor measurements. A referenced interval can be replayed. '
                       'When asked to recall a reviewer’s foot observation, select its interval as well. ')
            if any(e.get('reviewer_interpretation') for e in events.values()):
                system += (' Set contact_note_request to current when asked what the reviewer said about the feet, '
                           'or revision when asked for their earlier interpretation or how their note changed. '
                           'Otherwise set null. Independent verification of a correction is a measurement question: '
                           'select its foot_contact_interval and set contact_note_request to null.')
        if classify_framing_selection:
            system += (' Set framing_selection_request true when the question asks which samples or frames the reviewer '
                       'inspected to compare framing, including follow-ups about those frames. This is separate from '
                       'asking about wrist-height differences or whether a requested change happened.')
        if correction_anchors:
            system += (' Select coverage_request "first gap" for when tracking was lost, "linked samples" '
                       'for the first continuous interval, "all linked samples" for every later sample including after gaps ' 
                       'or a total count of samples after a selection, or "other". Select the relevant '
                       'visitor selection_tick from the record, using prior discussion for follow-ups.')
        if review_ids:
            system += (' Set review_summary to the relevant current review ID for requests to recall, confirm, '
                       'or compare a visitor reading with the camera at that instant, including follow-ups. '
                       'Otherwise use null and answer the broader question.')
        if classify_retry_goal:
            system += (" Set assess_requested_change true for questions about whether the retry met the requested wrist change, " 
                       "including shortfall and follow-ups. For other questions set it false.")
        if peak_timing_basis:
            system += (f' For peak timing, the available wrist and time origin are {peak_timing_basis}. Set phone_peak to original, retry or both for a question about WHEN that wrist '
                       'peaked relative to that start mark, including a follow-up changing just the repetition. '
                       'For comparisons about earlier or later peaks across repetitions, including how much later on the retry, use compare. '
                       'Otherwise use null. Use null for the opposite wrist, cue/beat alignment, a height comparison or a camera-offset question.')
        if classify_wave_timing:
            system += (' Set compare_wave_timing true when the visitor asks to compare speed, tempo or duration '
                       'of the first and second completed waves in this recording, including an implicit follow-up. '
                       'For counts, replay requests, missing repetitions, technique or other topics use false. '
                       'A repetition number supplies no beat timestamp. Never equate a wave number with a beat.')
        if classify_wrist_comparison:
            system += (' Include an additional JSON field wrist_comparison equal to "left" or "right" '
                       'Use a short answer without a list of frames. Set the field to the side ' 
                       'when the question asks to compare that wrist height relative to its shoulder in '
                       'the marked frames, including a follow-up about a reviewer request for that change. '
                       'For all other questions use null.')
        if classify_physical_distance:
            system += (' Set physical_distance_request to true when the current question asks for a real-world '
                       'distance or height, including centimeters, inches, or height above the floor. '
                       'These marked intervals contain only image-plane arm observations. For that request '
                       'explain the absent metric scale and give no physical distance. '
                       'An explicitly requested image percentage or projected arm ratio is an image measurement.')
        history = []
        for turn in query.history:
            if isinstance(turn, dict):
                history.append({'question':str(turn.get('question',''))[:500],
                                'answer':str(turn.get('answer',''))[:600]})
        if foot_contact_scope and history and 'The wrist measurements cannot establish whether either foot' in history[-1]['answer']:
            system += (' The preceding turn discussed unmeasured shoe-floor contact. For an elliptical continuation '
                       'such as "For how long?" or "How high?", set foot_contact_interval to the preceding repetition '
                       'unless the user changes repetition. A new topic such as wrist height ends that context.')
        if foot_contact_scope and history and 'current reviewer note for the ' in history[-1]['answer'].lower():
            system += (' The last reply identified a reviewer interpretation. For a follow-up asking '
                       'whether wrist measurements independently verify that foot observation, select '
                       'the same foot_contact_interval and set contact_note_request to null.')
        if intent_only:
            system = ('Classify the latest visitor question into exactly one of the intent IDs in the supplied catalog. '
                      'Conversation history resolves pronouns. A new question may change the topic. '
                      + instructions + ' Catalog and current request: ' + json.dumps(reference))
        payload = dict(messages=[dict(role='system',content=system),
                                 dict(role='user',content=json.dumps(dict(history=history,question=query.question)))],
                       cache_prompt=False,temperature=0,max_tokens=600 if classify_wrist_comparison else 350,response_format={'type':'json_object'},
                       chat_template_kwargs={'enable_thinking':False})
        if intent_only:
            payload['response_format']['schema'] = dict(type='object',
                properties={'intent':dict(type='string',enum=list(events))},required=['intent'],additionalProperties=False)
        if select_recordings:
            payload['response_format']['schema'] = dict(type='object', properties={
                'answer':dict(type='string',enum=['']),
                'evidence':dict(type='array',minItems=1,maxItems=2,items=dict(type='string',enum=list(events)))},
                required=['answer','evidence'],additionalProperties=False)
        if constrain_citations:
            fields = dict(answer=dict(type='string'), evidence=dict(type='array',maxItems=len(events),
                          items=dict(type='string',enum=list(events))))
            if raised_wrist_side:
                fields['raised_wrist_interval']=dict(enum=['original','retry','both',None])
            if foot_contact_scope:
                fields['foot_contact_interval']=dict(enum=['original','retry','both','unspecified',None])
                if any(e.get('reviewer_interpretation') for e in events.values()):
                    fields['contact_note_request']=dict(enum=['current','revision',None])
            if correction_anchors:
                fields['selection_tick']=dict(type='integer',enum=correction_anchors)
                fields['coverage_request']=dict(enum=['first gap','linked samples','all linked samples','other'])
            if review_ids:
                fields['review_summary']=dict(enum=[*review_ids,None])
            if classify_framing_selection:
                fields['framing_selection_request']=dict(type='boolean')
            if classify_retry_goal:
                fields['assess_requested_change']=dict(type='boolean')
            if peak_timing_basis:
                fields['phone_peak']=dict(enum=['original','retry','both','compare',None])
            if classify_wave_timing:
                fields['compare_wave_timing']=dict(type='boolean')
            if classify_physical_distance:
                fields['physical_distance_request']=dict(type='boolean')
            if classify_wrist_comparison:
                fields['wrist_comparison'] = dict(enum=['left','right',None])
            payload['response_format']['schema'] = dict(type='object',properties=fields,
                required=list(fields),additionalProperties=False)
        for attempt in range(2):
            req = Request('http://127.0.0.1:18492/v1/chat/completions',
                          data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            with urlopen(req,timeout=50) as result:
                completion = json.load(result)
            choice = completion['choices'][0]
            if choice.get('finish_reason')=='length' and attempt==0:
                payload['messages'][0]['content'] += (' Your preceding response exceeded the output budget. '
                    'Keep answer to one short sentence. Do not enumerate samples. Return all required JSON fields.')
                continue
            item = json.loads(choice['message']['content'])
            break
        if intent_only:
            return {'intent':events[item['intent']]['id']}
        if not isinstance(item['answer'],str) or not isinstance(item['evidence'],list):
            raise ValueError('Invalid reply')
        reply = {'answer':item['answer'],'events':[events[i] for i in dict.fromkeys(item['evidence'])]}
        if raised_wrist_side:
            reply['raised_wrist_interval']=item['raised_wrist_interval']
        if foot_contact_scope:
            reply['foot_contact_interval']=item['foot_contact_interval']
            if 'contact_note_request' in item:
                reply['contact_note_request']=item['contact_note_request']
        if correction_anchors:
            for key in ('coverage_request','selection_tick'):
                reply[key]=item[key]
        if review_ids:
            reply['review_summary']=item['review_summary']
        if classify_physical_distance:
            reply['physical_distance_request']=item['physical_distance_request']
        if classify_wave_timing:
            reply['compare_wave_timing']=item['compare_wave_timing']
        if classify_framing_selection:
            reply['framing_selection_request']=item['framing_selection_request']
        if classify_retry_goal:
            reply['assess_requested_change']=item['assess_requested_change']
        if peak_timing_basis:
            reply['phone_peak']=item.get('phone_peak')
        if include_producer:
            name = completion.get('model')
            reply['producer'] = dict(model=Path(name).name if isinstance(name,str) and name else None,
                                     reference_api_sha256=REFERENCE_SHA256)
        if classify_wrist_comparison:
            reply['wrist_comparison'] = item.get('wrist_comparison')
        return reply
    except (KeyError,ValueError,TypeError,OSError) as error:
        raise HTTPException(503,'Reference coach unavailable') from error
    finally:
        slots.release()
