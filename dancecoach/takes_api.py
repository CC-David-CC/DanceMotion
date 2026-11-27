"""Invite-scoped private take storage. Keep all data outside the public tree."""
import hashlib
import json
from pydantic import BaseModel, Field
from typing import Literal

if __package__:
    from .reference_api import Question, respond
else:
    from reference_api import Question, respond
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time
import tempfile
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response, JSONResponse

router = APIRouter(prefix='/dancecoach/private')
ROOT = Path(os.environ.get('DANCECOACH_STATE', '/var/lib/dancecoach-takes'))
LIMIT = 64 * 1024 * 1024


def database():
    db = sqlite3.connect(ROOT/'accounts.sqlite')
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript('''
    CREATE TABLE IF NOT EXISTS accounts (digest TEXT PRIMARY KEY, owner TEXT UNIQUE);
    CREATE TABLE IF NOT EXISTS takes (id TEXT PRIMARY KEY, owner TEXT NOT NULL,
        mime TEXT NOT NULL, bytes INTEGER NOT NULL, sha256 TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS take_reviews (take_id TEXT PRIMARY KEY REFERENCES takes(id) ON DELETE CASCADE,
        ticket TEXT UNIQUE, viewer TEXT, expires INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS analyses (take_id TEXT PRIMARY KEY REFERENCES takes(id) ON DELETE CASCADE,
        status TEXT NOT NULL DEFAULT 'queued', requested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS analysis_results (take_id TEXT PRIMARY KEY REFERENCES analyses(take_id) ON DELETE CASCADE, observations TEXT NOT NULL);
    ''')
    return db


def owner_of(request):
    cookie = request.cookies.get('dancecoach_owner','')
    if not request.headers.get('Authorization') and re.fullmatch('[A-Za-z0-9_-]{43}',cookie):
        return 'browser-'+hashlib.sha256(cookie.encode()).hexdigest()
    token = request.headers.get('Authorization','').removeprefix('Bearer ')
    if not re.fullmatch('[A-Za-z0-9_-]{43}',token):
        raise HTTPException(401)
    with database() as db:
        row = db.execute('SELECT owner FROM accounts WHERE digest=?',(hashlib.sha256(token.encode()).hexdigest(),)).fetchone()
    if row is None:
        raise HTTPException(401)
    return row['owner']


def review_digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def take_owner(take_id, request, allow_review):
    token = request.cookies.get('dancecoach_review','')
    if allow_review and re.fullmatch('[A-Za-z0-9_-]{43}',token):
        with database() as db:
            row = db.execute(
                'SELECT owner FROM take_reviews JOIN takes ON takes.id=take_reviews.take_id '
                'WHERE take_id=? AND viewer=? AND expires>?',
                (take_id,review_digest(token),int(time.time()))).fetchone()
        if row:
            return row['owner']
    return owner_of(request)


@router.api_route('/takes/{take_id}/review-link', methods=['POST','DELETE'])
def review_link(take_id: str,request: Request):
    owner=owner_of(request)
    with database() as db:
        db.execute('BEGIN IMMEDIATE')
        if not db.execute('SELECT 1 FROM takes WHERE id=? AND owner=?',(take_id,owner)).fetchone():
            raise HTTPException(404)
        db.execute('DELETE FROM take_reviews WHERE take_id=?',(take_id,))
        if request.method=='DELETE':
            return Response(status_code=204)
        ticket=secrets.token_urlsafe(32)
        db.execute('INSERT INTO take_reviews VALUES (?,?,NULL,?)',
                   (take_id,review_digest(ticket),int(time.time())+600))
    return JSONResponse(dict(ticket=ticket),headers={'Cache-Control':'private, no-store'})


@router.post('/takes/{take_id}/open-review')
def open_review(take_id: str,request: Request):
    ticket=request.headers.get('Authorization','').removeprefix('Bearer ')
    if not re.fullmatch('[A-Za-z0-9_-]{43}',ticket):
        raise HTTPException(403)
    viewer=secrets.token_urlsafe(32)
    now=int(time.time())
    with database() as db:
        changed=db.execute('UPDATE take_reviews SET viewer=?,ticket=NULL,expires=? WHERE take_id=? AND ticket=? AND expires>?',
                           (review_digest(viewer),now+1800,take_id,review_digest(ticket),now))
        if changed.rowcount!=1:
            raise HTTPException(403,'Review link expired or already opened.')
    response=Response(status_code=204,headers={'Cache-Control':'private, no-store'})
    response.set_cookie('dancecoach_review',viewer,path='/dancecoach/private/takes/'+take_id,
                        max_age=1800,httponly=True,secure=True,samesite='strict')
    return response


def set_owner_cookie(response, token):
    response.set_cookie('dancecoach_owner',token,secure=True,httponly=True,samesite='strict',
                        path='/dancecoach/private',max_age=31536000)


@router.post('/takes/submission-session')
def submission_session(request: Request):
    if request.headers.get('origin') != 'https://arpa.net.ai':
        raise HTTPException(403)
    response = Response(status_code=204, headers={'Cache-Control':'no-store'})
    if request.cookies.get('dancecoach_owner') or request.headers.get('Authorization'):
        owner_of(request)
    else:
        set_owner_cookie(response, secrets.token_urlsafe(32))
    return response


@router.post('/takes')
async def submit(request: Request):
    if os.environ.get('DANCECOACH_SUBMISSIONS','on')=='off':
        raise HTTPException(503,'Submissions disabled')
    repeatable = request.headers.get('x-reuse-identical-take') == '1'
    token = None
    if not request.cookies.get('dancecoach_owner') and not request.headers.get('Authorization'):
        if repeatable:
            raise HTTPException(409,'Browser submission session unavailable')
        if request.headers.get('origin') != 'https://arpa.net.ai':
            raise HTTPException(403)
        token = secrets.token_urlsafe(32)
        owner = 'browser-'+hashlib.sha256(token.encode()).hexdigest()
    else:
        owner = owner_of(request)
    mime = request.headers.get('content-type','').split(';')[0]
    if mime not in ('video/mp4','video/webm'):
        raise HTTPException(415)
    digest = hashlib.sha256()
    size = 0
    take_id = uuid.uuid4().hex
    with tempfile.NamedTemporaryFile(dir=ROOT) as tmp:
        async for chunk in request.stream():
            size += len(chunk)
            if size > LIMIT:
                raise HTTPException(413)
            tmp.write(chunk)
            digest.update(chunk)
        if not size or digest.hexdigest()!=request.headers.get('x-content-sha256'):
            raise HTTPException(422,'Incomplete recording')
        tmp.flush()
        with database() as db:
            db.execute('BEGIN IMMEDIATE')
            if repeatable:
                existing=db.execute('SELECT id,sha256,bytes FROM takes WHERE owner=? AND sha256=? AND bytes=? AND mime=? ORDER BY rowid LIMIT 1',
                                    (owner,digest.hexdigest(),size,mime)).fetchone()
                if existing:
                    return JSONResponse(dict(existing),headers={'Cache-Control':'no-store'})
            used=db.execute('SELECT COALESCE(SUM(bytes),0) FROM takes WHERE owner=?',(owner,)).fetchone()[0]
            if used+size>4*LIMIT:
                raise HTTPException(413,'Account storage limit')
            db.execute('INSERT INTO takes VALUES (?,?,?,?,?)',(take_id,owner,mime,size,digest.hexdigest()))
            os.link(tmp.name,ROOT/take_id)
    result = JSONResponse(dict(id=take_id,sha256=digest.hexdigest(),bytes=size))
    if token:
        set_owner_cookie(result, token)
    return result


@router.get('/takes')
def listing(request: Request):
    if not request.cookies.get("dancecoach_owner") and not request.headers.get("Authorization"):
        return []
    owner=owner_of(request)
    with database() as db:
        return [dict(row) for row in db.execute('SELECT id,mime,bytes,sha256 FROM takes WHERE owner=? ORDER BY rowid DESC',(owner,))]


@router.api_route('/takes/{take_id}/analysis', methods=['GET', 'POST'])
def analysis(take_id: str, request: Request, include_raises: bool = False):
    owner = take_owner(take_id,request,request.method=='GET')
    with database() as db:
        if request.method == 'POST':
            db.execute('BEGIN IMMEDIATE')
        take = db.execute('SELECT id FROM takes WHERE owner=? AND id=?', (owner, take_id)).fetchone()
        if take is None:
            raise HTTPException(404)
        if request.method == 'POST':
            db.execute('INSERT INTO analyses(take_id) VALUES (?) ON CONFLICT(take_id) DO NOTHING', (take_id,))
            if include_raises:
                prior = db.execute('SELECT observations FROM analysis_results WHERE take_id=?',(take_id,)).fetchone()
                if prior and json.loads(prior['observations'].partition('\n')[0]).get('raise_analysis',{}).get('version',0)<5:
                    db.execute("UPDATE analyses SET status='queued' WHERE take_id=? AND status='ready'",(take_id,))
        job = db.execute('SELECT status, requested_at FROM analyses WHERE take_id=?', (take_id,)).fetchone()
    return JSONResponse(dict(job) if job else {'status': 'unrequested'},
                        headers={'Cache-Control': 'private, no-store'})


@router.get('/takes/{take_id}/observations')
def observations(take_id: str, request: Request):
    owner = take_owner(take_id,request,True)
    with database() as db:
        row = db.execute("""SELECT observations FROM analysis_results JOIN takes
                            ON takes.id=take_id WHERE take_id=? AND owner=?""",
                         (take_id, owner)).fetchone()
    if row is None:
        raise HTTPException(404)
    return Response(row['observations'], media_type='application/x-ndjson',
                    headers={'Cache-Control': 'private, no-store'})


@router.get('/takes/{take_id}/raises')
def take_raises(take_id: str, request: Request):
    owner = take_owner(take_id, request, True)
    with database() as db:
        row = db.execute("""SELECT substr(observations,1,instr(observations || char(10),char(10))-1)
                            FROM analysis_results JOIN takes ON takes.id=take_id
                            JOIN analyses USING(take_id) WHERE take_id=? AND owner=? AND status='ready'""",
                         (take_id,owner)).fetchone()
    if row is None:
        raise HTTPException(404)
    report = json.loads(row[0]).get('raise_analysis') or {}
    return JSONResponse({key:report.get(key) for key in
                         ('model','version','sampling_hz','ambiguous_samples','events')},
                        headers={'Cache-Control':'private, no-store'})


class RaiseRequestQuestion(Question):
    side: Literal['left','right']
    direction: Literal['higher','lower']


@router.post('/takes/{take_id}/raise-question')
def raise_question(take_id: str, query: RaiseRequestQuestion, request: Request):
    # Retrieve the visitor's intent only. The browser reads each recording under its own grant.
    take_raises(take_id,request)
    topics = {'assess':'Check whether the stated minimum or requested change was achieved, including an elliptical question about success.',
              'trend':'Compare the two peaks or their order. Any increase or decrease irrespective of its magnitude.',
              'other_side':'Question about the other wrist or correction of the requested side.',
              'goal':'What was the requested change or target?',
              'original':'Show just the original repetition or its timestamp.',
              'retry':'Show just the retry repetition or its timestamp.',
              'both':'Replay both intervals together for inspection.',
              'unknown':'Other questions including physical distance, technique, timing comparisons or other body parts.'}
    catalog = [dict(id=key,description=value) for key,value in topics.items()]
    reply = respond(query,dict(events=catalog,requested_wrist=query.side,requested_direction=query.direction),
                    'Select exactly one intent for the current question about a requested wrist peak height change. '
                    'Classify the latest question. A direction question can explicitly set the earlier minimum aside. Select trend for this. Use history only to resolve references. Choose other_side for a different wrist. Choose unknown for centimeters, physical height and technique.',
                    intent_only=True)
    return JSONResponse(reply,headers={'Cache-Control':'private, no-store'})


class MatchedPose(BaseModel):
    reviewer_confirmed: bool = False
    revision: int = Field(default=1,ge=1)
    superseded_number: int | None = Field(default=None,ge=1,le=2)
    frame: int = Field(ge=0)
    number: int = Field(ge=1,le=2)


class ReviewerOrigin(BaseModel):
    start_frame: int = Field(ge=0)
    start_pose: int = Field(ge=1,le=2)
    resumed_frame: int = Field(ge=0)
    resumed_pose: int = Field(ge=1,le=2)
    revision: int = Field(ge=1)


class TakeQuestion(Question):
    review_origin: ReviewerOrigin | None = None
    previous_match: MatchedPose | None = None
    pose_number: int | None = Field(default=None,ge=1,le=2)
    checkpoint_diagnostic: bool = False
    frame: int = Field(ge=0)


def longest_wrist_spans(lines, sides):
    current={}
    best={}
    for line in lines:
        row=json.loads(line)
        sample=row.get('pose_sample')
        if sample is None:
            continue
        if len(sample.get('candidates',[]))>1:
            return {}
        points=sample.get('points',{}) if sample.get('detected') else {}
        t=row['time_s']
        slot=int((t+1e-6)*10)
        for side in sides:
            shoulder=points.get(side+'_shoulder')
            wrist=points.get(side+'_wrist')
            if not shoulder or not wrist or wrist[1]>=shoulder[1]:
                current.pop(side,None)
                continue
            prev=current.get(side)
            start=prev[0] if prev and slot==prev[1]+1 and prev[2]==row['size'] else row
            current[side]=(start,slot,row['size'])
            duration=t-start['time_s']
            if slot-int((start['time_s']+1e-6)*10)<2 or duration<=best.get(side,{}).get('duration_s',0):
                continue
            best[side]=dict(id=side+'-sampled-span',kind='above_shoulder',side=side,frame=start['frame'],
                            end_frame=row['frame'],time_s=start['time_s'],start_s=start['time_s'],
                            end_s=t,duration_s=duration)
    return best


def sampled_peak_comparison(first, later):
    """Compare peaks on both sampling grids using the saved unrounded differences when available."""
    if first['side'] != later['side']:
        return None
    peaks = [e.get('peak_percent_image_height') for e in (first,later)]
    if None in peaks:
        return None
    primary = peaks[1]-peaks[0]
    alternate = [e.get('shifted_peak_percent_image_height') for e in (first,later)]
    shifted = None if None in alternate else alternate[1]-alternate[0]
    if later['repetition']==first['repetition']+1:
        primary = later.get('difference_from_previous_same_side_percentage_points',primary)
        shifted = later.get('shifted_difference_from_previous_percentage_points',shifted)
    if primary is None:
        return None
    side=first['side']
    subject=f"{side} wrist relative to its shoulder, raise {later['repetition']} minus raise {first['repetition']}"
    measurement=f'For the {subject} was {primary:+.2f} percentage points of image height.'
    if shifted is None:
        return measurement+' There were too few alternate samples to check which wrist peak was higher.'
    check=f'Moving the sample times by 0.10 seconds gave {shifted:+.2f} percentage points.'
    if primary==shifted==0:
        conclusion='The two sampled peaks were level on both grids.'
    elif primary*shifted<=0:
        conclusion='Which raise peaked higher is uncertain.'
    else:
        higher=later if primary>0 else first
        conclusion=f"Both grids put the peak of raise {higher['repetition']} higher in this camera view."
    return ' '.join((conclusion,measurement,check))


@router.post('/takes/{take_id}/chat')
def take_chat(take_id: str, query: TakeQuestion, request: Request):
    result = observations(take_id, request)
    lines = result.body.splitlines()
    if query.frame >= len(lines):
        raise HTTPException(422, 'Frame outside recording')
    indices = {0, query.frame, len(lines)-1}
    match=query.previous_match
    if match:
        if not query.pose_number or match.frame>=query.frame:
            raise HTTPException(422,'Invalid matched frames.')
        start,end=(json.loads(lines[i]) for i in (match.frame,query.frame))
        slot=lambda row:int((row['time_s']+1e-6)*10)
        if ((not match.reviewer_confirmed and (slot(end)!=slot(start)+1 or start['size']!=end['size'])) or
                any(len((r.get('pose_sample') or {}).get('candidates',[]))!=2 for r in (start,end))):
            raise HTTPException(422,'The match requires consecutive two-pose samples.')
        indices.add(match.frame)
    origin=query.review_origin
    selections={query.frame:query.pose_number}
    if match:
        selections[match.frame]=match.number
    if origin:
        if not match or not origin.start_frame<origin.resumed_frame<=query.frame:
            raise HTTPException(422,'Invalid reviewer decision interval.')
        for frame,number in ((origin.start_frame,origin.start_pose),(origin.resumed_frame,origin.resumed_pose)):
            if selections.setdefault(frame,number)!=number:
                raise HTTPException(422,'Conflicting endpoint selections.')
            indices.add(frame)
    prior_frames = []
    for turn in query.history:
        if not isinstance(turn, dict):
            continue
        cited = turn.get('cited_frames', [])
        candidates = [turn.get('frame'), *(cited[:4] if isinstance(cited, list) else [])]
        frames = list(dict.fromkeys(i for i in candidates if type(i) is int and 0 <= i < len(lines)))
        prior_frames.append(frames)
        indices.update(frames)
    events = []
    for i in sorted(indices):
        row = json.loads(lines[i])
        sample=row.get('pose_sample')
        event=dict(id=f'frame-{i}', frame=i, time_s=row['time_s'], image_size=row['size'],
                   pose_detection='unsampled or unavailable' if sample is None else
                                  ('pose detected' if sample['detected'] else 'no pose detected'))
        points=sample.get('points',{}) if sample else {}
        candidates=sample.get('candidates',[]) if sample else []
        if len(candidates)>1:
            event['pose_detection']='two candidate poses, frame-local identities'
            number=selections.get(i)
            if number:
                event['selected_pose_number']=number
                points=candidates[number-1]
        elif selections.get(i):
            raise HTTPException(422,'Select a pose on a frame with two candidates.')
        if points:
            w,h=row['size']
            event['sampled_landmarks_px']={name:[round(x*w,1),round(y*h,1)] for name,(x,y) in points.items()}
        if query.checkpoint_diagnostic:
            event.update(checkpoint=row['checkpoint'],unconditional_checkpoint_xy={
                k:[round(x,1) for x in xy] for k,xy in row['pixel_xy'].items()})
        events.append(event)
    record = dict(selected_frame=query.frame, prior_turn_frames=prior_frames, events=events,
                  checkpoint_diagnostic=query.checkpoint_diagnostic)
    raises = json.loads(lines[0]).get('raise_analysis')
    if raises:
        record['raise_analysis'] = {k:v for k,v in raises.items() if k!='events'}
        record['completed_counts'] = {s:sum(e['side']==s for e in raises['events']) for s in ('left','right')}
        if raises.get('ambiguous_samples'):
            record.pop('completed_counts')
            record['raise_analysis'].pop('measured',None)
            record['repetition_attribution']='unavailable across dancers'
        catalog = [dict(id='frame-estimates', contents='selected and previously cited frame pose detection status, available landmarks and any enabled checkpoint diagnostics')]
        catalog.extend(dict(id=e['id'], peak_s=e['time_s']) for e in raises['events'])
        duration_sides=('left','right') if raises.get('version',0)>=4 and not raises.get('ambiguous_samples') else ()
        catalog.extend(dict(id=s+'-sampled-span',contents='longest sampled time the '+s+' wrist stayed above its shoulder in this take') for s in duration_sides)
        lookup = respond(query, dict(events=catalog, selected_frame=query.frame),
                         'Retrieve event IDs for the answer. For repetition comparisons select both raised-wrist '
                         'repetition IDs. Use prior discussion to resolve which ones. For a count and requested replay '
                         'select the requested repetition. For how long a wrist stayed above its shoulder across the take select its sampled-span ID. For pixel coordinates at specific frames select frame-estimates.')
        selected = {e['id'] for e in lookup['events']}
        record['events'] = events if 'frame-estimates' in selected or not selected or not raises['events'] else []
        record['events'].extend(e for e in raises['events'] if e['id'] in selected)
        requested=[s for s in duration_sides if s+'-sampled-span' in selected]
        if requested:
            spans=longest_wrist_spans(lines,requested)
            record['events'].extend(spans.values())
            record['no_qualifying_span']=[s for s in requested if s not in spans]
            if not record['events']:record['events']=[events[0]]
    selected_event=next(e for e in events if e['frame']==query.frame)
    unresolved=selected_event['pose_detection'].startswith('two candidate') and not query.pose_number
    if match:
        record['events']=[e for e in events if e['frame'] in selections]
        record['association']=dict(source='viewer shoulder proximity, unique assignment in both images, estimated identity',
                                   previous_frame=match.frame,current_frame=query.frame)
        if match.reviewer_confirmed:
            record['association'].update(source='reviewer identified same dancer in these two endpoint images',
                                         revision=match.revision,superseded_pose_at_later_frame=match.superseded_number,
                                         inside_gap='no verified track or movement between these endpoints')
    if origin:
        record['reviewer_decision']=dict(**origin.model_dump(),
            source='reviewer matched endpoint images; subsequent local associations reported by viewer',
            movement_across_original_gap='unknown')
    if unresolved:
        record['events']=[selected_event]
        record['selection_status']='Two poses were detected in the selected frame. The reviewer has not chosen one.'
    instruction=('At this unresolved frame, answer from the selected event. Explicitly acknowledge that TWO poses were detected. '
                 'For a question about a person ask which pose, 1 or 2. Cite the selected frame. ' if unresolved else '')
    if origin and not match.reviewer_confirmed:
        instruction+=('For questions about the original correction, explicitly credit the reviewer for identifying the '
                      'start and resumed endpoint poses, then describe the later shoulder-based match separately. '
                      'Cite all three relevant frame IDs when explaining that sequence. ')
    if match and match.reviewer_confirmed:
        instruction+='Attribute this endpoint identification to the reviewer. Use the latest decision. Cite both endpoints. Movement and identity during the gap are unknown. '
    repetitions=sorted((e for e in record['events'] if 'repetition' in e),key=lambda e:e['frame'])
    comparison=sampled_peak_comparison(*repetitions) if len(repetitions)==2 else None
    if comparison:
        record['sampled_peak_comparison']=comparison
        instruction+='Use sampled_peak_comparison for this pair. Keep the direction uncertain whenever that comparison does. '
    answer = respond(query, record, instruction+'These are single-person model estimates in image pixels, origin upper left. '
                     'If two candidates are present, ask which pose number unless a pose is selected. Selected pose number is local '
                     'to the selected frame only. Where repetition attribution is unavailable, dancer-specific counts and '
                     'persistent identity is unknown. When association is supplied compare the two selected poses as a provisional match, citing both times. Cite the selected frame when discussing its candidates. '
                     'Sampled landmarks come from the pose detector. Unsampled frames have unknown detection status. '
                     'When no pose was detected, withhold observed dancer position and movement. A missed detection is possible. '
                     'For such answers cite the selected frame. When diagnostic mode is enabled report the requested '
                     'unconditional checkpoint coordinates explicitly as raw model predictions, which cannot establish person presence. '
                     'Use selected_frame for the current moment. prior_turn_frames lists each previous turn’s selected '
                     'frame first, then its evidence. For a follow-up comparison, use both relevant frame records. '
                     'For comparisons of completed repetitions use their sampled peak heights relative to their same-side '
                     'shoulders. Compare peak_percent_image_height in percentage points of image height. '
                     'Use the supplied signed difference when comparing with the preceding same-side raise. '
                     'When comparing heights give the primary difference and the shifted-grid difference if available. '
                     'If they differ in sign or one is zero, the direction is uncertain. An unavailable shifted '
                     'estimate means sensitivity to sample timing is unknown. This check is not a confidence interval. '
                     'Cite both repetition events so both intervals can replay. These are apparent differences in one '
                     'view and depend on the camera; physical height and technique are unknown. '
                     'For a sampled above-shoulder span give duration_s, start_s and end_s to three decimals and cite the interval. This is the longest span of at least three consecutive 10 Hz camera samples. Position between samples is unknown. If the side is in no_qualifying_span, withhold duration. '
                     'For completed raises use completed_counts and cite the requested repetition event. These are '
                     '5 Hz single-view MediaPipe image estimates; missing raise_analysis means repetition analysis is unavailable. '
                     'Unmeasured movement is unknown. Dance identity, presence, physical distance, technique and movement between samples are unknown.',
                     classify_wrist_comparison=bool(comparison),classify_physical_distance=bool(comparison),
                     constrain_citations=bool(comparison))
    side=answer.pop('wrist_comparison',None)
    distance=answer.pop('physical_distance_request',False)
    if comparison and side==repetitions[0]['side']:
        answer['answer']=comparison
        if distance:
            answer['answer']+=' Physical height in centimeters cannot be recovered from these image percentages.'
        answer['events']=repetitions
    answer['events'].sort(key=lambda event: event['frame'])

    # Inference can outlast a review grant or a submitted recording.
    owner = take_owner(take_id,request,True)
    with database() as db:
        if not db.execute('SELECT 1 FROM takes WHERE id=? AND owner=?',(take_id,owner)).fetchone():
            raise HTTPException(404)
    return JSONResponse(answer, headers={'Cache-Control': 'private, no-store'})


@router.api_route('/takes/{take_id}',methods=['GET','DELETE'])
def take(take_id: str,request: Request):
    owner=take_owner(take_id,request,request.method=='GET')
    with database() as db:
        row=db.execute('SELECT mime FROM takes WHERE id=? AND owner=?',(take_id,owner)).fetchone()
        if row is None:
            raise HTTPException(404)
        if request.method=='GET':
            return FileResponse(ROOT/take_id,media_type=row['mime'],headers={'Cache-Control':'private, no-store'})
        db.execute('DELETE FROM takes WHERE id=? AND owner=?',(take_id,owner))
    (ROOT/take_id).unlink(missing_ok=True)
    return Response(status_code=204)


if __name__=='__main__':
    import sys
    if len(sys.argv)!=3 or sys.argv[1]!='invite':
        raise SystemExit('Usage: takes_api.py invite ACCOUNT')
    token=secrets.token_urlsafe(32)
    with database() as db:
        db.execute('INSERT INTO accounts VALUES (?,?)',(hashlib.sha256(token.encode()).hexdigest(),sys.argv[2]))
    print(token)

if __package__:
    from .live_room import router as room_router
else:
    from live_room import router as room_router
router.include_router(room_router)
