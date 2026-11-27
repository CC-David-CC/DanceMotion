"""Named, parent-relative joint targets on one clock; never physical state.

A track is a fixed local rotation axis and a quintic scalar angle curve. This
bounded profile deliberately does not compose multiple writers at a joint.
Root/fixed-frame rotation tracks are rejected when bound to the mechanical profile.
An optional declared set of reference frame anchors determines ONLY desired root
translation. It never sees or writes the live physical body. Empty anchors retain
the original root target. Joint-space curves and controller execution are shared.
Historical arm recipes and the new torso recipe use this SAME evaluator.
"""
from __future__ import annotations
import copy
import math

SCHEMA = 'dancemotion.named_joint_timeline.v1'
IDENTITY = (1., 0., 0., 0.)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def smooth5(u: float) -> float:
    require(finite(u) and 0. <= u <= 1., 'Interpolation parameter outside [0,1]')
    return u*u*u*(10.+u*(-15.+6.*u))


def unit(q):
    require(isinstance(q, (list, tuple)) and len(q) == 4 and all(finite(x) for x in q), 'Invalid quaternion')
    n = math.hypot(*q)
    require(n > 1e-12, 'Zero quaternion')
    return tuple(x/n for x in q)


def multiply(a, b):
    w,x,y,z = a; W,X,Y,Z = b
    return (w*W-x*X-y*Y-z*Z, w*X+x*W+y*Z-z*Y,
            w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W)


def inverse(q):
    w,x,y,z = unit(q)
    return w,-x,-y,-z


def axis_quaternion(axis, degrees):
    n = math.hypot(*axis)
    require(len(axis) == 3 and n > 1e-12 and all(finite(v) for v in axis) and finite(degrees), 'Invalid axis/angle')
    a = math.radians(degrees)/2
    return [math.cos(a), *(math.sin(a)*x/n for x in axis)]


def rotation_distance_deg(a, b):
    a,b = unit(a),unit(b)
    chord = min(math.dist(a,b), math.dist(a,tuple(-x for x in b)))
    return math.degrees(4*math.asin(min(1.,chord/2)))


def rotation_component_deg(q, axis):
    """Signed projection of the shortest rotation vector, not an Euler angle."""
    q = unit(q)
    if q[0] < 0: q = tuple(-x for x in q)
    n = math.hypot(*q[1:]); an = math.hypot(*axis)
    require(an > 1e-12 and all(finite(x) for x in axis), 'Invalid measurement axis')
    if n < 1e-15: return 0.
    return math.degrees(2*math.atan2(n,q[0]))*sum(v*a/an for v,a in zip(q[1:],axis))/n


def heading_deg(q):
    """Yaw of local +Y projected into the enclosing XY plane; +Z turns to -X."""
    q = unit(q)
    f = multiply(multiply(q,(0.,0.,1.,0.)),inverse(q))[1:]
    require(math.hypot(f[0],f[1]) > 1e-8, 'Heading undefined for vertical forward axis')
    return math.degrees(math.atan2(-f[0],f[1]))


def angle_at(knots, t):
    require(finite(t) and t >= 0., 'Invalid reference clock')
    if t >= knots[-1][0]: return knots[-1][1]
    if t <= knots[0][0]: return knots[0][1]
    a,b = next((a,b) for a,b in zip(knots,knots[1:]) if a[0] <= t <= b[0])
    w = smooth5((t-a[0])/(b[0]-a[0]))
    return a[1]+(b[1]-a[1])*w


def validate(plan: dict) -> dict:
    require(isinstance(plan,dict) and set(plan) == {'schema','name','duration_s','tracks'}, 'Timeline fields differ')
    require(plan['schema'] == SCHEMA and isinstance(plan['name'],str) and plan['name'], 'Invalid timeline identity')
    duration = plan['duration_s']
    require(finite(duration) and 2 <= duration <= 120 and abs(duration*100-round(duration*100))<1e-8, 'Invalid bounded timeline duration')
    tracks = plan['tracks']
    require(isinstance(tracks,dict) and 1 <= len(tracks) <= 32, 'Missing/too many tracks')
    for joint,track in tracks.items():
        require(isinstance(joint,str) and joint and isinstance(track,dict) and
                set(track) == {'axis','knots','active_window_s','holds'}, 'Invalid named track')
        axis = track['axis']
        require(isinstance(axis,list) and len(axis)==3 and all(finite(v) for v in axis) and math.hypot(*axis)>1e-12, 'Invalid track axis')
        knots = track['knots']
        require(isinstance(knots,list) and 3 <= len(knots) <= 64 and all(isinstance(k,list) and len(k)==2 and all(finite(x) for x in k) for k in knots), 'Invalid knots')
        require(knots[0]==[0.,0.] and knots[-1]==[duration,0.] and all(a[0]<b[0] for a,b in zip(knots,knots[1:])), 'Clock must increase and start/end neutral')
        require(all(abs(k[1]) < 170 and abs(k[0]*100-round(k[0]*100))<1e-8 for k in knots), 'Bounded angles/100 Hz knot grid required')
        require(knots[-2][0] <= duration-1 and knots[-2][1] == 0., 'Final second must be neutral')
        nonzero = [(a,b) for a,b in zip(knots,knots[1:]) if a[1]!=0 or b[1]!=0]
        require(nonzero, 'An unchanging joint must not be a commanded track')
        w = track['active_window_s']
        require(isinstance(w,list) and len(w)==2 and all(finite(x) for x in w) and
                .5 <= w[0] < w[1] <= duration-1 and w[0] <= nonzero[0][0][0] and w[1]>=nonzero[-1][1][0], 'Active window cannot omit movement')
        require(angle_at(knots,.5)==0., 'Initial half-second must be neutral')
        holds = track['holds']
        require(isinstance(holds,list) and holds, 'Signed nonzero hold checks required')
        for hold in holds:
            require(isinstance(hold,dict) and set(hold)=={'window_s','angle_deg'}, 'Invalid hold fields')
            a,b = hold['window_s']; value = hold['angle_deg']
            require(all(finite(x) for x in (a,b,value)) and w[0]<=a<b<=w[1] and value!=0, 'Invalid hold window')
            checks = [a,b,*[k[0] for k in knots if a<k[0]<b]]
            require(all(angle_at(knots,t)==value for t in checks), 'Hold does not match constant reference')
        signs = {1 if k[1]>0 else -1 for k in knots if k[1]}
        require(signs <= {1 if h['angle_deg']>0 else -1 for h in holds}, 'Every commanded direction needs a hold check')
    return copy.deepcopy(plan)


def specification(plan):
    p = validate(plan); tracks=p['tracks']; duration=p['duration_s']
    joins=sorted({0.,duration,*[t for track in tracks.values() for t,_ in track['knots']]})
    return {'timeline':p,'moving_joints':list(tracks),
            'phase_windows_s':[[max(.5,a),b] for a,b in zip(joins,joins[1:]) if b>max(.5,a)],
            'recovery_window_s':[duration-1,duration],
            'maximum_command_speed_deg_s':{j:max(1.875*abs(b[1]-a[1])/(b[0]-a[0]) for a,b in zip(t['knots'],t['knots'][1:])) for j,t in tracks.items()},
            'semantics':'Parent-relative fixed-axis rotations from the initial local target; all unlisted joints retain initial targets; root is not actuated.'}


def evaluate(neutral, plan, t):
    """Public checked boundary; BoundTimeline uses its already-validated plan."""
    return _evaluate(neutral,validate(plan),t)


def _evaluate(neutral, plan, t):
    require(finite(t) and t>=0, 'Invalid reference clock')
    person=copy.deepcopy(neutral)
    for joint,track in plan['tracks'].items():
        dq=axis_quaternion(track['axis'],angle_at(track['knots'],t))
        base=person['local_rotations'].get(joint,IDENTITY)
        # Identity multiplication is deliberately avoided: legacy signed zero
        # components retain their original representation, not a second path.
        person['local_rotations'][joint]=dq if tuple(base)==IDENTITY else list(multiply(unit(base),dq))
    return person


def place_reference_root(rig, person, anchors):
    """One translation must satisfy EVERY declared world-frame position.

    This is a reference-kinematics constraint, not a floor-alignment repair. An
    inconsistent pose is rejected: no averaging, least-squares compromise, joint
    edits, floor-minimum lookup or access to MuJoCo state. The caller's pose is
    preserved. Desired root placement is recorded but the free root has no motor.
    """
    require(isinstance(anchors,dict), 'Invalid reference anchors')
    result=copy.deepcopy(person)
    if not anchors: return result
    require(all(j in rig.joints and j!=rig.root and isinstance(p,(list,tuple)) and
                len(p)==3 and all(finite(v) for v in p) for j,p in anchors.items()),
            'Invalid reference anchor coordinates')
    positions=rig.forward(result['local_rotations'],result['root_position'])[0]
    shifts={j:tuple(a-b for a,b in zip(anchors[j],positions[j])) for j in sorted(anchors)}
    shift=shifts[sorted(shifts)[0]]
    require(all(math.dist(shift,v)<=1e-9 for v in shifts.values()),
            'Reference anchors cannot be satisfied by one root translation')
    result['root_position']=[v+d for v,d in zip(result['root_position'],shift)]
    return result


class BoundTimeline:
    def __init__(self, rig, profile, mapping, pp, nq, neutral, plan, *, anchor_frames=()):
        self._plan=validate(plan); self._neutral=copy.deepcopy(neutral)
        self.rig,self.pp,self.nq=rig,pp,nq
        self.profile,self.mapping=copy.deepcopy(profile),copy.deepcopy(mapping)
        require(isinstance(anchor_frames,(tuple,list)) and
                all(isinstance(j,str) and j in rig.joints and j != rig.root for j in anchor_frames) and
                len(set(anchor_frames))==len(anchor_frames), 'Invalid reference anchor frames')
        self._anchor_frames=tuple(sorted(anchor_frames))
        initial=rig.forward(self._neutral['local_rotations'],self._neutral['root_position'])[0]
        self._anchor_positions={j:tuple(initial[j]) for j in self._anchor_frames}
        self.controlled=tuple(j for j in rig.order if profile[j]['type'] in ('ball','hinge'))
        require(set(self._plan['tracks']) <= set(self.controlled), 'Only existing actuated internal joints may have tracks')
        # Validate the entire fixed-axis path via its extrema. The monotone
        # quintic segment stays between each pair of endpoint scalar angles.
        for j,track in self._plan['tracks'].items():
            if profile[j]['type']=='hinge':
                a,b=track['axis'],profile[j]['axis'];n=math.hypot(*a)
                require(math.dist(tuple(x/n for x in a),tuple(b))<1e-12, 'Hinge track uses the wrong axis')
            for _,angle in track['knots']:
                p=copy.deepcopy(self._neutral)
                p['local_rotations'][j]=list(multiply(unit(p['local_rotations'].get(j,IDENTITY)),axis_quaternion(track['axis'],angle)))
                pp.encode_qpos(rig,p,self.mapping,self.profile,nq)
        self(0.)

    def specification(self):
        result=specification(self._plan)
        result['root_placement']={
            'schema':'dancemotion.reference_root_placement.v1',
            'initial_frame_anchors_m':{j:list(p) for j,p in self._anchor_positions.items()},
            'consistency_tolerance_m':1e-9,
            'empty_anchor_semantics':'Keep the initial desired root position',
            'physical_root_actuated':False}
        return result

    def person_at(self,t):
        person=_evaluate(self._neutral,self._plan,t)
        return place_reference_root(self.rig,person,self._anchor_positions)
    def __call__(self,t): return self.pp.encode_qpos(self.rig,self.person_at(t),self.mapping,self.profile,self.nq)
    def neutral(self): return copy.deepcopy(self._neutral)


def _track(axis,knots,active,holds):
    return {'axis':list(axis),'knots':[list(k) for k in knots], 'active_window_s':list(active),
            'holds':[{'window_s':list(w),'angle_deg':v} for w,v in holds]}


def arm_recipe(sides=('left','right'), offsets=None):
    """Recipe data only. Historical bilateral/unilateral/staggered regression cases."""
    require(isinstance(sides,(tuple,list)) and sides and len(set(sides))==len(sides) and set(sides)<= {'left','right'}, 'Invalid arm selection')
    sides=tuple(s for s in ('left','right') if s in sides)
    offsets={s:0. for s in sides} if offsets is None else offsets
    require(isinstance(offsets,dict) and set(offsets)==set(sides) and all(finite(v) and 0<=v<=60 for v in offsets.values()), 'Invalid arm timing')
    duration=12.+max(offsets.values());tracks={}
    curve=((0.,0.,0.),(1.,0.,0.),(3.,0.,30.),(5.,20.,30.),(6.,20.,30.),(8.,0.,30.),(10.,0.,0.),(12.,0.,0.))
    for s in sides:
        o=offsets[s];sign=-1 if s=='left' else 1
        for part,col,axis,scale in [('shoulder',1,(0.,1.,0.),-sign),('elbow',2,(1.,0.,sign),1.)]:
            knots=[[t+o,scale*row[col]] for row in curve for t in [row[0]]]
            if o:knots.insert(0,[0.,0.])
            if knots[-1][0]<duration:knots.append([duration,0.])
            tracks[s+'_'+part]=_track(axis,knots,[1+o,10+o],[([5+o,6+o],scale*(20. if col==1 else 30.))])
    return validate({'schema':SCHEMA,'name':'arm_regression','duration_s':duration,'tracks':tracks})


def torso_recipe():
    knots=[[0.,0.],[1.,0.],[3.,5.],[4.,5.],[6.,0.],[7.,0.],[9.,-5.],[10.,-5.],[12.,0.],[14.,0.]]
    return validate({'schema':SCHEMA,'name':'torso_turn','duration_s':14.,'tracks':{
        j:_track((0.,0.,1.),knots,[1.,12.],[([3.,4.],5.),([9.,10.],-5.)]) for j in ('lumbar','thoracic')}})


def geometry(reference, geoms, upper, surface, policy):
    rig=reference.rig;caps={c.name:c for c in surface.body_capsules(rig)}
    pairs=[(caps[a[8:]],caps[b[8:]]) for a,b in policy['enabled_pairs'] if a.startswith('surface_') and b.startswith('surface_')]
    require(len(pairs)==265, 'Changed independent collision scope')
    initial=rig.forward(reference.neutral()['local_rotations'],reference.neutral()['root_position'])[0]
    lower=[j for j in rig.order if j.startswith(('left_','right_')) and j.split('_',1)[1] in ('hip','knee','ankle','hindfoot','midfoot','forefoot','mtp','toe')]
    minimum=math.inf;floor=math.inf;displacement=0.;anchor_error=0.;witness=None
    anchors=reference.specification()['root_placement']['initial_frame_anchors_m']
    duration=reference.specification()['timeline']['duration_s'];count=round(duration*100)+1
    for i in range(count):
        t=i/100.;p=reference.person_at(t);xyz,q=rig.forward(p['local_rotations'],p['root_position'])
        gap,a,b=upper.arm_clearance(xyz,pairs)
        if gap<minimum:minimum,witness=gap,{'time_s':t,'pair':[a,b]}
        floor=min(floor,reference.pp.proxy_minimum_z(geoms,xyz,q))
        displacement=max(displacement,*(math.dist(xyz[j],initial[j]) for j in lower))
        anchor_error=max([anchor_error]+[math.dist(xyz[j],target) for j,target in anchors.items()])
    require(minimum>=-1e-9 and floor>=-1e-9 and anchor_error<=1e-9, 'Desired motion has a collision/floor/anchor violation')
    return {'status':'SAMPLED_REFERENCE_GEOMETRY_CHECKED','samples':count,'duration_s':duration,
            'pairs_per_sample':len(pairs),'minimum_enabled_capsule_gap_m':minimum,'worst_witness':witness,
            'minimum_collision_surface_z_m':floor,'maximum_lower_joint_displacement_m':displacement,
            'maximum_declared_anchor_error_m':anchor_error,'reference_anchor_frames':sorted(anchors),
            'scope':'100 Hz desired targets only, not native dynamics or continuous-time clearance'}
