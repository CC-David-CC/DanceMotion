"""Complete targets and per-view masks, exclusively on the supervisor side."""
from __future__ import annotations
import copy
from dm59_common import *
from dm59_measure import union_coverage


def make_catalog(root,data,modules,measurements):
    old=data['catalog'];truth=copy.deepcopy(old.supervision);assets=copy.deepcopy(old.assets)
    io=modules['dm55_io']
    def ref(rel,pointer=''):
        h=sha(safe(root,rel));aid=io.object_id('asset',[rel,h])
        assets[aid]={'path':rel,'sha256':h,'kind':'supervision_source'}
        return {'asset_id':aid,'pointer':pointer}
    plan_ref=ref(WORK+'/surface_plan.json')
    byframe={x['source_frame']:x for x in measurements['samples']}
    for vid,v in truth['views'].items():
        world=truth['world_samples'][v['world_sample_id']];f=world['source_frame']
        ev=byframe[f]['evidence_file'];escaped=vid.replace('~','~0').replace('/','~1')
        v['surface_measurement_status']='measured_first_surface'
        v['surface_queries_ref']=ref(ev,f'/views/{escaped}/joint_queries')
        v['surface_query_indices']=list(range(sum(len(p['joints_world_m']) for p in data['frames'][f]['truth']['people'])))
        v['surface_exposure_ref']=ref(ev,f'/views/{escaped}')
        v['surface_probe_plan_ref']=plan_ref
        v['complete_pose_target_ref']=copy.deepcopy(world['joint_truth_ref'])
        v['completion_target_origin']='simulator_truth_not_prediction'
        v['joint_visibility_status']='not_established_by_surface_exposure'
    truth['source_acceptance']['oracle_obstruction_measurements']=ref(WORK+'/measurements.json')
    result=modules['dm55_catalog'].Catalog(old.observations,truth,assets)
    require(result.observations==old.observations,'Image-only observations changed')
    for key in ('world_samples','episodes','sessions','bindings'):
        require(result.supervision[key]==old.supervision[key],'Existing supervision identity changed: '+key)
    return result


class Supervisor:
    """Read complete targets and coverage without ever changing sensor inputs.

Only exact co-observations may be combined. Empty selections require an explicit
world target for offline inspection; that target is not a sensor observation.
"""
    def __init__(self,catalog,store,plan):
        self.catalog=catalog;self.store=store;self.plan=copy.deepcopy(plan)

    def target(self,observation_id):
        sup=self.catalog.supervised(observation_id);v=sup['view']
        require(v['complete_pose_target_ref']==sup['world_sample']['joint_truth_ref'],'Detached completion target')
        # Store caches source JSON. Returned training labels own their values.
        return copy.deepcopy({'origin':'simulator_truth_not_prediction','world_sample':sup['world_sample'],
                'complete_pose':self.store.resolve(v['complete_pose_target_ref']),
                'view_evidence':self.store.resolve(v['surface_exposure_ref']),
                'camera_supervision':self.store.resolve(v['camera_sample_ref'])})

    def coverage(self,observation_ids,*,world_sample_id=None):
        ids=list(observation_ids)
        if ids:
            group=self.catalog.group(ids) # rejects duplicates, cross-time, cross-room, alternate sessions
            wid=self.catalog.supervision['views'][self.catalog.supervision['bindings'][group['observation_ids'][0]]['view_id']]['world_sample_id']
            require(world_sample_id is None or world_sample_id==wid,'Wrong coverage world target')
        else:
            require(world_sample_id in self.catalog.supervision['world_samples'],'Empty inputs require an explicit supervisor target')
            wid=world_sample_id
        views={oid:self.store.resolve(self.catalog.supervised(oid)['view']['surface_exposure_ref']) for oid in ids}
        for oid,r in views.items():require(r['observation_id']==oid,'Cross-view evidence substitution')
        result=union_coverage(self.plan,views,ids,world_sample_id=wid)
        result['complete_pose_target_ref']=copy.deepcopy(self.catalog.supervision['world_samples'][wid]['joint_truth_ref'])
        return result
