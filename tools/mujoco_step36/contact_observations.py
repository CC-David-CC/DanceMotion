"""Domain-aware contact measurements for the existing posture-trial runner.

Floor reactions are external support. Actor--actor reactions within this ONE
mannequin are internal and never enter the floor impulse or support verdict.
An optional declared pair list is a measurement scope, also usable when those
contacts are deliberately disabled. It never alters model filters or state.
"""
from __future__ import annotations
import math

CUTOFF_M = .02


def require(ok, message):
    if not ok: raise ValueError(message)


class ContactObserver:
    def __init__(self, mj, np, model, floor_id, measurement_pairs=None):
        self.mj,self.np,self.model,self.floor_id=mj,np,model,int(floor_id)
        require(self.floor_id>=0,'Missing floor')
        self.names=[mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,i) for i in range(model.ngeom)]
        require(all(isinstance(n,str) and n for n in self.names),'Unnamed contact geometry')
        require(len(set(self.names))==len(self.names),'Duplicate geometry name')
        require(self.names[self.floor_id]=='floor','Wrong ground geometry')
        self.actor_ids={i for i in range(model.ngeom) if i!=self.floor_id and int(model.geom_bodyid[i])>0}
        require(len(self.actor_ids)==model.ngeom-1,'Unexpected additional static environment geometry')
        self.enabled={tuple(sorted((int(model.pair_geom1[i]),int(model.pair_geom2[i]))))
                      for i in range(model.npair)}
        require(all(a in self.actor_ids and b in self.actor_ids and a!=b for a,b in self.enabled),
                'Explicit pairs must be internal to the mannequin')
        if measurement_pairs is None:
            self.pairs=sorted(self.enabled)
        else:
            ids={n:i for i,n in enumerate(self.names)}; self.pairs=[]
            for pair in measurement_pairs:
                require(len(pair)==2 and all(n in ids for n in pair),'Unknown monitored geometry')
                a,b=sorted(ids[n] for n in pair)
                require(a!=b and a in self.actor_ids and b in self.actor_ids,'Invalid measured self-pair')
                self.pairs.append((a,b))
            require(len(set(self.pairs))==len(self.pairs),'Duplicate measured pair')
            require(self.enabled<=set(self.pairs),'Enabled pair missing from measurement scope')
        self.indices=np.asarray(self.pairs,dtype=int).reshape(-1,2)
        self.queries=0; self.states=0; self.active_samples=0
        self.min_gap=CUTOFF_M if self.pairs else None;self.worst_pair=None;self.worst_time=None
        self.min_contact=0.;self.peak_force=0.;self.first_positive=None;self.by_pair={}
        self.verify_bounds()

    def verify_bounds(self):
        """A radius-based broad phase may prune only genuinely separated pairs."""
        mj,np,model=self.mj,self.np,self.model
        for gid in self.actor_ids:
            kind=int(model.geom_type[gid]);radius=float(model.geom_rbound[gid])
            require(math.isfinite(radius) and radius>0,'Invalid collision bound')
            if kind==int(mj.mjtGeom.mjGEOM_SPHERE):needed=float(model.geom_size[gid,0])
            elif kind==int(mj.mjtGeom.mjGEOM_CAPSULE):needed=float(model.geom_size[gid,0]+model.geom_size[gid,1])
            elif kind==int(mj.mjtGeom.mjGEOM_MESH):
                mid=int(model.geom_dataid[gid]);start=int(model.mesh_vertadr[mid]);n=int(model.mesh_vertnum[mid])
                needed=float(np.max(np.linalg.norm(model.mesh_vert[start:start+n],axis=1)))
            else:raise ValueError('Unsupported collision bound type')
            require(needed<=radius+1e-7,'Compiled bounding sphere is not conservative: '+self.names[gid])

    def distances(self,data,prune=True):
        np,mj,model=self.np,self.mj,self.model
        if not self.pairs:return None,None
        indices=self.indices
        if prune:
            delta=data.geom_xpos[indices[:,0]]-data.geom_xpos[indices[:,1]]
            lower=np.linalg.norm(delta,axis=1)-model.geom_rbound[indices[:,0]]-model.geom_rbound[indices[:,1]]
            candidates=indices[lower<=CUTOFF_M+1e-7]
        else:candidates=indices
        best=CUTOFF_M;pair=None;witness=np.empty(6)
        for a,b in candidates:
            d=float(mj.mj_geomDistance(model,data,int(a),int(b),CUTOFF_M,witness))
            require(math.isfinite(d),'Nonfinite native shape distance')
            self.queries+=1
            if d<best:
                best=d;pair=[self.names[int(a)],self.names[int(b)]]
        return best,pair

    def measure(self,data,nonsole_threshold_N):
        mj,np,model=self.mj,self.np,self.model
        floor_force=np.zeros(3);min_floor=0.;active_floor=0;nonsole=False;events=[]
        floor_names=set(); min_self=0.;active_self=0;peak=0.
        for i in range(data.ncon):
            c=data.contact[i];a,b=int(c.geom1),int(c.geom2)
            require(a!=b and 0<=a<model.ngeom and 0<=b<model.ngeom,'Invalid contact participants')
            force=np.zeros(6);mj.mj_contactForce(model,data,i,force)
            require(np.all(np.isfinite(force)) and math.isfinite(float(c.dist)) and force[0]>=-1e-8,
                    'Nonfinite or tensile contact force')
            active=c.efc_address>=0 and float(force[0])>0.
            if self.floor_id in (a,b):
                other=b if a==self.floor_id else a
                require(other in self.actor_ids,'Unknown ground-contact participant')
                world=np.asarray(c.frame).reshape(3,3).T@force[:3]
                require(np.all(np.isfinite(world)),'Nonfinite ground reaction')
                floor_force+=world if a==self.floor_id else -world
                active_floor+=int(active);min_floor=min(min_floor,float(c.dist))
                floor_names.add(self.names[other])
                nonsole|=active and force[0]>nonsole_threshold_N and not self.names[other].startswith('sole_')
            else:
                key=tuple(sorted((a,b)))
                require(key in self.enabled,'Undeclared self contact: '+str((self.names[a],self.names[b])))
                # Internal forces cannot contribute to external floor support.
                min_self=min(min_self,float(c.dist));active_self+=int(active);peak=max(peak,float(force[0]))
                pair=[self.names[key[0]],self.names[key[1]]]
                events.append({'pair':pair,'distance_m':float(c.dist),'normal_force_N':float(force[0]),'active':bool(active)})
                k=' | '.join(pair)
                stat=self.by_pair.setdefault(k,{'pair':pair,'active_contact_samples':0,
                    'minimum_contact_distance_m':0.,'peak_normal_force_N':0.})
                stat['active_contact_samples']+=int(active)
                stat['minimum_contact_distance_m']=min(stat['minimum_contact_distance_m'],float(c.dist))
                stat['peak_normal_force_N']=max(stat['peak_normal_force_N'],float(force[0]))
        gap,pair=self.distances(data)
        self.states+=1;self.active_samples+=active_self
        self.min_contact=min(self.min_contact,min_self);self.peak_force=max(self.peak_force,peak)
        if active_self and self.first_positive is None:self.first_positive=float(data.time)
        if gap is not None and gap<self.min_gap:
            self.min_gap=gap;self.worst_pair=pair;self.worst_time=float(data.time)
        return {'floor_force_world_N':floor_force,'minimum_floor_contact_distance_m':min_floor,
            'active_floor_contacts':active_floor,'nonsole_floor_support':bool(nonsole),'floor_names':floor_names,
            'self_contacts':events,'self_gap_capped_m':gap,'self_gap_pair':pair}

    def summary(self):
        return {'measurement_pairs':len(self.pairs),'enabled_self_pairs':len(self.enabled),
            'states_checked':self.states,'native_distance_queries':self.queries,
            'distance_upper_cap_m':CUTOFF_M,'minimum_gap_capped_m':self.min_gap,
            'worst_pair':self.worst_pair,'worst_time_s':self.worst_time,
            'first_positive_force_time_s':self.first_positive,
            'active_self_contact_samples':self.active_samples,
            'minimum_self_contact_distance_m':self.min_contact,
            'peak_self_normal_force_N':self.peak_force,'pairs':list(self.by_pair.values()),
            'external_support_accounting':'Only contacts involving floor contribute to support force and impulse.',
            'scope':'Instantaneous native proxy distances at every recorded integration state; not continuous time.'}
