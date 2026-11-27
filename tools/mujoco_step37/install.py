#!/usr/bin/env python3
"""Install shared contact observations for Step 37, with a guarded runner backup.

Only the existing Step 36 runner is replaced. Its controller and integration
scheme are unchanged. No existing evidence, model, tests or Blender files change.
Per-file publication is guarded, but the two-file install is NOT one atomic
filesystem transaction; do not edit concurrently. Rollback is best-effort and
preserves later modifications.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode=True
BASELINE = {'tools/mujoco_step36/bind_existing.py': '4359f639a94d09e41f51de24512a349b404639f3b47c8479214bb071894b9210',
 'tools/mujoco_step36/experiment.py': '42f1530e2b53b4d6ba9efd8f27a353b657270a5b9b4de4e1c08843e4d1587e5d',
 'tools/mujoco_step36/posture_control.py': '442812e6115d7ed472ead6a58d31016858e6d725fc81eef1915997a8de5e9d10',
 'tools/mujoco_step36/replay.py': 'a419c1b8a91345e817dcfae77b45750e12bb67c69518f79ac8901b2efc946314',
 'tools/mujoco_step36/run.sh': '4b906a1fd4d92001a6c7c1697dba12b5176bd3cc5145f9c08d7a3ec9be540b33',
 'tools/mujoco_step36/test_actuation_modes.py': '113d704c93726ee6d71d06c7648cc97a24918c3950041380997b1cba841b39dc',
 'tools/mujoco_step36/test_posture.py': '74b28bcf47ae978277849974394979079c11577dc1f22857d17b3a1fae97ff92'}

PAYLOAD = {'tools/mujoco_step36/contact_observations.py': '"""Domain-aware contact measurements for the '
                                                'existing posture-trial runner.\n'
                                                '\n'
                                                'Floor reactions are external support. '
                                                'Actor--actor reactions within this ONE\n'
                                                'mannequin are internal and never enter the floor '
                                                'impulse or support verdict.\n'
                                                'An optional declared pair list is a measurement '
                                                'scope, also usable when those\n'
                                                'contacts are deliberately disabled. It never '
                                                'alters model filters or state.\n'
                                                '"""\n'
                                                'from __future__ import annotations\n'
                                                'import math\n'
                                                '\n'
                                                'CUTOFF_M = .02\n'
                                                '\n'
                                                '\n'
                                                'def require(ok, message):\n'
                                                '    if not ok: raise ValueError(message)\n'
                                                '\n'
                                                '\n'
                                                'class ContactObserver:\n'
                                                '    def __init__(self, mj, np, model, floor_id, '
                                                'measurement_pairs=None):\n'
                                                '        '
                                                'self.mj,self.np,self.model,self.floor_id=mj,np,model,int(floor_id)\n'
                                                "        require(self.floor_id>=0,'Missing "
                                                "floor')\n"
                                                '        '
                                                'self.names=[mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,i) '
                                                'for i in range(model.ngeom)]\n'
                                                '        require(all(isinstance(n,str) and n for n '
                                                "in self.names),'Unnamed contact geometry')\n"
                                                '        '
                                                "require(len(set(self.names))==len(self.names),'Duplicate "
                                                "geometry name')\n"
                                                '        '
                                                "require(self.names[self.floor_id]=='floor','Wrong "
                                                "ground geometry')\n"
                                                '        self.actor_ids={i for i in '
                                                'range(model.ngeom) if i!=self.floor_id and '
                                                'int(model.geom_bodyid[i])>0}\n'
                                                '        '
                                                "require(len(self.actor_ids)==model.ngeom-1,'Unexpected "
                                                "additional static environment geometry')\n"
                                                '        '
                                                'self.enabled={tuple(sorted((int(model.pair_geom1[i]),int(model.pair_geom2[i]))))\n'
                                                '                      for i in '
                                                'range(model.npair)}\n'
                                                '        require(all(a in self.actor_ids and b in '
                                                'self.actor_ids and a!=b for a,b in '
                                                'self.enabled),\n'
                                                "                'Explicit pairs must be internal "
                                                "to the mannequin')\n"
                                                '        if measurement_pairs is None:\n'
                                                '            self.pairs=sorted(self.enabled)\n'
                                                '        else:\n'
                                                '            ids={n:i for i,n in '
                                                'enumerate(self.names)}; self.pairs=[]\n'
                                                '            for pair in measurement_pairs:\n'
                                                '                require(len(pair)==2 and all(n in '
                                                "ids for n in pair),'Unknown monitored geometry')\n"
                                                '                a,b=sorted(ids[n] for n in pair)\n'
                                                '                require(a!=b and a in '
                                                "self.actor_ids and b in self.actor_ids,'Invalid "
                                                "measured self-pair')\n"
                                                '                self.pairs.append((a,b))\n'
                                                '            '
                                                "require(len(set(self.pairs))==len(self.pairs),'Duplicate "
                                                "measured pair')\n"
                                                '            '
                                                "require(self.enabled<=set(self.pairs),'Enabled "
                                                "pair missing from measurement scope')\n"
                                                '        '
                                                'self.indices=np.asarray(self.pairs,dtype=int).reshape(-1,2)\n'
                                                '        self.queries=0; self.states=0; '
                                                'self.active_samples=0\n'
                                                '        self.min_gap=CUTOFF_M if self.pairs else '
                                                'None;self.worst_pair=None;self.worst_time=None\n'
                                                '        '
                                                'self.min_contact=0.;self.peak_force=0.;self.first_positive=None;self.by_pair={}\n'
                                                '        self.verify_bounds()\n'
                                                '\n'
                                                '    def verify_bounds(self):\n'
                                                '        """A radius-based broad phase may prune '
                                                'only genuinely separated pairs."""\n'
                                                '        mj,np,model=self.mj,self.np,self.model\n'
                                                '        for gid in self.actor_ids:\n'
                                                '            '
                                                'kind=int(model.geom_type[gid]);radius=float(model.geom_rbound[gid])\n'
                                                '            require(math.isfinite(radius) and '
                                                "radius>0,'Invalid collision bound')\n"
                                                '            if '
                                                'kind==int(mj.mjtGeom.mjGEOM_SPHERE):needed=float(model.geom_size[gid,0])\n'
                                                '            elif '
                                                'kind==int(mj.mjtGeom.mjGEOM_CAPSULE):needed=float(model.geom_size[gid,0]+model.geom_size[gid,1])\n'
                                                '            elif '
                                                'kind==int(mj.mjtGeom.mjGEOM_MESH):\n'
                                                '                '
                                                'mid=int(model.geom_dataid[gid]);start=int(model.mesh_vertadr[mid]);n=int(model.mesh_vertnum[mid])\n'
                                                '                '
                                                'needed=float(np.max(np.linalg.norm(model.mesh_vert[start:start+n],axis=1)))\n'
                                                "            else:raise ValueError('Unsupported "
                                                "collision bound type')\n"
                                                "            require(needed<=radius+1e-7,'Compiled "
                                                'bounding sphere is not conservative: '
                                                "'+self.names[gid])\n"
                                                '\n'
                                                '    def distances(self,data,prune=True):\n'
                                                '        np,mj,model=self.np,self.mj,self.model\n'
                                                '        if not self.pairs:return None,None\n'
                                                '        indices=self.indices\n'
                                                '        if prune:\n'
                                                '            '
                                                'delta=data.geom_xpos[indices[:,0]]-data.geom_xpos[indices[:,1]]\n'
                                                '            '
                                                'lower=np.linalg.norm(delta,axis=1)-model.geom_rbound[indices[:,0]]-model.geom_rbound[indices[:,1]]\n'
                                                '            '
                                                'candidates=indices[lower<=CUTOFF_M+1e-7]\n'
                                                '        else:candidates=indices\n'
                                                '        '
                                                'best=CUTOFF_M;pair=None;witness=np.empty(6)\n'
                                                '        for a,b in candidates:\n'
                                                '            '
                                                'd=float(mj.mj_geomDistance(model,data,int(a),int(b),CUTOFF_M,witness))\n'
                                                "            require(math.isfinite(d),'Nonfinite "
                                                "native shape distance')\n"
                                                '            self.queries+=1\n'
                                                '            if d<best:\n'
                                                '                '
                                                'best=d;pair=[self.names[int(a)],self.names[int(b)]]\n'
                                                '        return best,pair\n'
                                                '\n'
                                                '    def measure(self,data,nonsole_threshold_N):\n'
                                                '        mj,np,model=self.mj,self.np,self.model\n'
                                                '        '
                                                'floor_force=np.zeros(3);min_floor=0.;active_floor=0;nonsole=False;events=[]\n'
                                                '        floor_names=set(); '
                                                'min_self=0.;active_self=0;peak=0.\n'
                                                '        for i in range(data.ncon):\n'
                                                '            '
                                                'c=data.contact[i];a,b=int(c.geom1),int(c.geom2)\n'
                                                '            require(a!=b and 0<=a<model.ngeom and '
                                                "0<=b<model.ngeom,'Invalid contact participants')\n"
                                                '            '
                                                'force=np.zeros(6);mj.mj_contactForce(model,data,i,force)\n'
                                                '            require(np.all(np.isfinite(force)) '
                                                'and math.isfinite(float(c.dist)) and '
                                                'force[0]>=-1e-8,\n'
                                                "                    'Nonfinite or tensile contact "
                                                "force')\n"
                                                '            active=c.efc_address>=0 and '
                                                'float(force[0])>0.\n'
                                                '            if self.floor_id in (a,b):\n'
                                                '                other=b if a==self.floor_id else '
                                                'a\n'
                                                '                require(other in '
                                                "self.actor_ids,'Unknown ground-contact "
                                                "participant')\n"
                                                '                '
                                                'world=np.asarray(c.frame).reshape(3,3).T@force[:3]\n'
                                                '                '
                                                "require(np.all(np.isfinite(world)),'Nonfinite "
                                                "ground reaction')\n"
                                                '                floor_force+=world if '
                                                'a==self.floor_id else -world\n'
                                                '                '
                                                'active_floor+=int(active);min_floor=min(min_floor,float(c.dist))\n'
                                                '                '
                                                'floor_names.add(self.names[other])\n'
                                                '                nonsole|=active and '
                                                'force[0]>nonsole_threshold_N and not '
                                                "self.names[other].startswith('sole_')\n"
                                                '            else:\n'
                                                '                key=tuple(sorted((a,b)))\n'
                                                '                require(key in '
                                                "self.enabled,'Undeclared self contact: "
                                                "'+str((self.names[a],self.names[b])))\n"
                                                '                # Internal forces cannot '
                                                'contribute to external floor support.\n'
                                                '                '
                                                'min_self=min(min_self,float(c.dist));active_self+=int(active);peak=max(peak,float(force[0]))\n'
                                                '                '
                                                'pair=[self.names[key[0]],self.names[key[1]]]\n'
                                                '                '
                                                "events.append({'pair':pair,'distance_m':float(c.dist),'normal_force_N':float(force[0]),'active':bool(active)})\n"
                                                "                k=' | '.join(pair)\n"
                                                '                '
                                                "stat=self.by_pair.setdefault(k,{'pair':pair,'active_contact_samples':0,\n"
                                                '                    '
                                                "'minimum_contact_distance_m':0.,'peak_normal_force_N':0.})\n"
                                                '                '
                                                "stat['active_contact_samples']+=int(active)\n"
                                                '                '
                                                "stat['minimum_contact_distance_m']=min(stat['minimum_contact_distance_m'],float(c.dist))\n"
                                                '                '
                                                "stat['peak_normal_force_N']=max(stat['peak_normal_force_N'],float(force[0]))\n"
                                                '        gap,pair=self.distances(data)\n'
                                                '        '
                                                'self.states+=1;self.active_samples+=active_self\n'
                                                '        '
                                                'self.min_contact=min(self.min_contact,min_self);self.peak_force=max(self.peak_force,peak)\n'
                                                '        if active_self and self.first_positive is '
                                                'None:self.first_positive=float(data.time)\n'
                                                '        if gap is not None and gap<self.min_gap:\n'
                                                '            '
                                                'self.min_gap=gap;self.worst_pair=pair;self.worst_time=float(data.time)\n'
                                                '        return '
                                                "{'floor_force_world_N':floor_force,'minimum_floor_contact_distance_m':min_floor,\n"
                                                '            '
                                                "'active_floor_contacts':active_floor,'nonsole_floor_support':bool(nonsole),'floor_names':floor_names,\n"
                                                '            '
                                                "'self_contacts':events,'self_gap_capped_m':gap,'self_gap_pair':pair}\n"
                                                '\n'
                                                '    def summary(self):\n'
                                                '        return '
                                                "{'measurement_pairs':len(self.pairs),'enabled_self_pairs':len(self.enabled),\n"
                                                '            '
                                                "'states_checked':self.states,'native_distance_queries':self.queries,\n"
                                                '            '
                                                "'distance_upper_cap_m':CUTOFF_M,'minimum_gap_capped_m':self.min_gap,\n"
                                                '            '
                                                "'worst_pair':self.worst_pair,'worst_time_s':self.worst_time,\n"
                                                '            '
                                                "'first_positive_force_time_s':self.first_positive,\n"
                                                '            '
                                                "'active_self_contact_samples':self.active_samples,\n"
                                                '            '
                                                "'minimum_self_contact_distance_m':self.min_contact,\n"
                                                '            '
                                                "'peak_self_normal_force_N':self.peak_force,'pairs':list(self.by_pair.values()),\n"
                                                "            'external_support_accounting':'Only "
                                                'contacts involving floor contribute to support '
                                                "force and impulse.',\n"
                                                "            'scope':'Instantaneous native proxy "
                                                'distances at every recorded integration state; '
                                                "not continuous time.'}\n",
 'tools/mujoco_step36/experiment.py': '#!/usr/bin/env python3\n'
                                      '"""Qualify bounded internal actuation, then MEASURE a '
                                      'four-second posture hold.\n'
                                      '\n'
                                      'Behavioral failures are outcomes, not hidden resets. No '
                                      'free-root motor,\n'
                                      'external support, pose overwrite in integration, balancing '
                                      'planner or learning.\n'
                                      '"""\n'
                                      'from __future__ import annotations\n'
                                      'import argparse\n'
                                      'import copy\n'
                                      'import gzip\n'
                                      'import io\n'
                                      'import json\n'
                                      'import math\n'
                                      'from pathlib import Path\n'
                                      'import platform\n'
                                      'import sys\n'
                                      'import time\n'
                                      'import traceback\n'
                                      '\n'
                                      'sys.dont_write_bytecode = True\n'
                                      'from bind_existing import bind, accepted_inputs, ordinary\n'
                                      'from contact_observations import ContactObserver\n'
                                      'from posture_control import (PROFILE, CRITERIA, '
                                      'channels_for, make_actuated_xml,\n'
                                      '    expected_torque, apply_controller, joint_error_metrics, '
                                      'hold_verdict, require)\n'
                                      '\n'
                                      '\n'
                                      'def check_version(mj, bridge):\n'
                                      '    require(mj.__version__ == bridge.MUJOCO_VERSION and\n'
                                      '            mj.mj_versionString() == bridge.MUJOCO_VERSION, '
                                      "'Use the accepted MuJoCo 3.14.0 environment')\n"
                                      '\n'
                                      '\n'
                                      'def bind_actuators(mj, np, model, base, rig, profile, '
                                      'mapping, channels):\n'
                                      '    require(model.nu == len(channels) == 35 and model.na == '
                                      '0,\n'
                                      "            'Expected 35 stateless internal actuator "
                                      "channels')\n"
                                      '    require(model.neq == 0 and model.nmocap == 0 and '
                                      'model.ntendon == 0,\n'
                                      "            'Unexpected equality support, mocap body or "
                                      "tendon')\n"
                                      "    require(np.all(model.body_gravcomp == 0), 'Body gravity "
                                      "compensation forbidden')\n"
                                      '    require(model.nq == base.nq and model.nv == base.nv and '
                                      'model.nbody == base.nbody\n'
                                      "            and model.ngeom == base.ngeom, 'Physical model "
                                      "dimensions changed')\n"
                                      '    # Verify engine-compiled mechanics, not only the XML '
                                      'source transformation.\n'
                                      "    for attr in ('body_mass', 'body_inertia', 'body_ipos', "
                                      "'body_iquat', 'body_parentid',\n"
                                      "                 'body_pos', 'body_quat', 'body_gravcomp', "
                                      "'jnt_type', 'jnt_bodyid',\n"
                                      "                 'jnt_qposadr', 'jnt_dofadr', 'jnt_pos', "
                                      "'jnt_axis', 'jnt_range',\n"
                                      "                 'jnt_limited', 'jnt_stiffness', "
                                      "'dof_damping', 'dof_armature',\n"
                                      "                 'dof_frictionloss', 'geom_type', "
                                      "'geom_bodyid', 'geom_pos',\n"
                                      "                 'geom_quat', 'geom_size', 'geom_contype', "
                                      "'geom_conaffinity',\n"
                                      "                 'geom_friction', 'geom_solref', "
                                      "'geom_solimp', 'geom_margin', 'geom_gap'):\n"
                                      '        require(np.array_equal(getattr(model, attr), '
                                      'getattr(base, attr)),\n'
                                      "                'Compiled mechanics changed: '+attr)\n"
                                      '    require(np.array_equal(model.opt.gravity, '
                                      "base.opt.gravity), 'Gravity changed')\n"
                                      "    for attr in ('integrator', 'solver', 'cone', "
                                      "'iterations', 'tolerance', 'disableflags', 'enableflags'):\n"
                                      '        require(getattr(model.opt, attr) == '
                                      "getattr(base.opt, attr), 'Solver settings changed: '+attr)\n"
                                      '    bindings, used = [], set()\n'
                                      '    for ch in channels:\n'
                                      "        name = ch['joint']\n"
                                      '        jid = int(mj.mj_name2id(model, '
                                      "mj.mjtObj.mjOBJ_JOINT, 'joint_'+name))\n"
                                      '        aid = int(mj.mj_name2id(model, '
                                      "mj.mjtObj.mjOBJ_ACTUATOR, ch['name']))\n"
                                      '        require(jid >= 0 and aid >= 0 and '
                                      "profile[name]['type'] in ('ball', 'hinge'), 'Missing "
                                      "internal channel')\n"
                                      '        require(int(model.actuator_trntype[aid]) == '
                                      'int(mj.mjtTrn.mjTRN_JOINT)\n'
                                      '                and int(model.actuator_trnid[aid, 0]) == '
                                      "jid, 'Wrong actuator transmission: '+ch['name'])\n"
                                      '        require(np.array_equal(model.actuator_gear[aid], '
                                      "ch['gear']), 'Wrong gear: '+ch['name'])\n"
                                      '        require(int(model.actuator_dyntype[aid]) == '
                                      'int(mj.mjtDyn.mjDYN_NONE)\n'
                                      '                and int(model.actuator_gaintype[aid]) == '
                                      'int(mj.mjtGain.mjGAIN_FIXED)\n'
                                      '                and int(model.actuator_biastype[aid]) == '
                                      "int(mj.mjtBias.mjBIAS_AFFINE), 'Wrong actuator law')\n"
                                      '        require(float(model.actuator_gainprm[aid, 0]) == 1. '
                                      'and\n'
                                      '                np.all(model.actuator_gainprm[aid, 1:] == '
                                      "0), 'Wrong actuator gain')\n"
                                      '        expected_bias = '
                                      'np.zeros(model.actuator_biasprm.shape[1])\n'
                                      "        expected_bias[2] = -ch['kd_Nm_s_per_rad']\n"
                                      '        require(np.array_equal(model.actuator_biasprm[aid], '
                                      "expected_bias), 'Wrong native velocity damping')\n"
                                      '        require(bool(model.actuator_forcelimited[aid]) and\n'
                                      '                '
                                      'np.array_equal(model.actuator_forcerange[aid], '
                                      "[-ch['limit_Nm'], ch['limit_Nm']]),\n"
                                      "                'Actuator torque limit absent or changed')\n"
                                      "        dof = int(model.jnt_dofadr[jid])+ch['axis']\n"
                                      "        require(dof not in used, 'Duplicate controlled "
                                      "degree of freedom')\n"
                                      '        used.add(dof)\n'
                                      '        bindings.append(dict(ch, actuator_id=aid, '
                                      'dof_address=dof))\n'
                                      "    root_jid = mapping[rig.root]['joint_id']\n"
                                      '    root_dof = int(model.jnt_dofadr[root_jid])\n'
                                      '    free = set(range(root_dof, root_dof+6))\n'
                                      '    require(used.isdisjoint(free) and used | free == '
                                      'set(range(model.nv)),\n'
                                      "            'Free root actuated or internal axis missing')\n"
                                      '    return bindings, sorted(free)\n'
                                      '\n'
                                      '\n'
                                      'def actuation_enabled(mj, model):\n'
                                      '    """The compiled engine flag is the authority, not a '
                                      'second audit mode."""\n'
                                      '    return not bool(int(model.opt.disableflags) & '
                                      'int(mj.mjtDisableBit.mjDSBL_ACTUATION))\n'
                                      '\n'
                                      '\n'
                                      'def audit_motor_output(mj, np, model, data, bindings, '
                                      'root_dofs):\n'
                                      '    """Audit one refreshed state under MuJoCo 3.14\'s '
                                      'actual actuation mode.\n'
                                      '\n'
                                      '    With global actuation disabled, mj_fwdVelocity zeroes '
                                      'actuator_velocity;\n'
                                      '    mj_fwdActuation zeroes actuator_force and '
                                      'qfrc_actuator. qvel still records\n'
                                      '    moving joints. Those zeroed fields are NOT measurements '
                                      'of joint speed.\n'
                                      '    Enabled unit-axis transmissions retain the original '
                                      'velocity/torque checks.\n'
                                      '    This function reads but never repairs telemetry, '
                                      'physical state or flags.\n'
                                      '    """\n'
                                      '    enabled = actuation_enabled(mj, model)\n'
                                      "    for field in ('qvel', 'ctrl', 'actuator_velocity', "
                                      "'actuator_force',\n"
                                      "                  'qfrc_actuator', 'qfrc_applied', "
                                      "'xfrc_applied'):\n"
                                      '        require(np.all(np.isfinite(getattr(data, field))), '
                                      "'Nonfinite motor audit field: '+field)\n"
                                      '    expected = np.zeros(model.nv)\n'
                                      '    saturated = 0\n'
                                      '    if enabled:\n'
                                      '        for ch in bindings:\n'
                                      "            aid, dof = ch['actuator_id'], "
                                      "ch['dof_address']\n"
                                      '            actual_v, joint_v = '
                                      'float(data.actuator_velocity[aid]), float(data.qvel[dof])\n'
                                      '            require(abs(actual_v-joint_v) < 1e-8,\n'
                                      "                    f'Enabled actuator velocity mismatch: "
                                      '{ch["name"]}; \'\n'
                                      "                    f'actuator={actual_v:.17g}, "
                                      "joint={joint_v:.17g}, t={float(data.time):.17g}')\n"
                                      '            torque, clip = '
                                      'expected_torque(float(data.ctrl[aid]), joint_v, ch)\n'
                                      '            '
                                      'require(abs(float(data.actuator_force[aid])-torque) <= '
                                      '1e-7*(1+abs(torque)),\n'
                                      "                    'Native actuator output disagrees with "
                                      "bounded affine torque law: '+ch['name'])\n"
                                      '            expected[dof] += torque\n'
                                      '            saturated += int(clip)\n'
                                      '        require(np.max(np.abs(data.qfrc_actuator-expected)) '
                                      '<= 1e-7,\n'
                                      "                'Generalized actuator torque mapping "
                                      "mismatch')\n"
                                      '    else:\n'
                                      '        # These exact zeros are produced by the pinned '
                                      "engine's disabled path,\n"
                                      '        # not relaxed tolerances or a silent skip of the '
                                      'passive-control audit.\n'
                                      "        for field in ('actuator_velocity', "
                                      "'actuator_force', 'qfrc_actuator'):\n"
                                      '            require(np.all(getattr(data, field) == 0),\n'
                                      "                    'Disabled actuation must zero '+field)\n"
                                      '    require(np.max(np.abs(data.qfrc_actuator[root_dofs])) '
                                      "<= 1e-12, 'Free-root actuation detected')\n"
                                      '    require(np.all(data.qfrc_applied == 0) and '
                                      'np.all(data.xfrc_applied == 0),\n'
                                      "            'External force/support detected')\n"
                                      '    return saturated\n'
                                      '\n'
                                      '\n'
                                      'def native_actuation_modes_probe(mj, np, model, bindings, '
                                      'root_dofs):\n'
                                      '    """Nonzero-velocity on/off/on probe; isolated data, no '
                                      'integration.\n'
                                      '\n'
                                      '    A zero-velocity-only probe cannot expose the original '
                                      'false assertion.\n'
                                      '    Mode switches restore the original model flag even if a '
                                      'check fails.\n'
                                      '    """\n'
                                      '    previous_flags = int(model.opt.disableflags)\n'
                                      '    bit = int(mj.mjtDisableBit.mjDSBL_ACTUATION)\n'
                                      '    checks, rejected = [], []\n'
                                      '    data = mj.MjData(model)\n'
                                      "    indices = [ch['dof_address'] for ch in bindings]\n"
                                      "    aids = [ch['actuator_id'] for ch in bindings]\n"
                                      '    try:\n'
                                      '        for sign in (1., -1.):\n'
                                      '            data.qvel[:] = sign*np.linspace(.05, .35, '
                                      'model.nv)\n'
                                      '            data.ctrl[:] = sign*np.linspace(-.7, .9, '
                                      'model.nu)\n'
                                      '            for enabled in (True, False, True):\n'
                                      '                model.opt.disableflags = ((previous_flags & '
                                      '~bit) if enabled else (previous_flags | bit))\n'
                                      '                physical_before = (data.qpos.copy(), '
                                      'data.qvel.copy(), float(data.time), data.ctrl.copy())\n'
                                      '                mj.mj_forward(model, data)\n'
                                      '                require(np.array_equal(data.qpos, '
                                      'physical_before[0]) and\n'
                                      '                        np.array_equal(data.qvel, '
                                      'physical_before[1]) and\n'
                                      '                        float(data.time) == '
                                      'physical_before[2] and\n'
                                      '                        np.array_equal(data.ctrl, '
                                      'physical_before[3]),\n'
                                      "                        'Actuation-mode probe forward call "
                                      "changed supplied state or controls')\n"
                                      '                audit_motor_output(mj, np, model, data, '
                                      'bindings, root_dofs)\n'
                                      '                mismatch = '
                                      'float(np.max(np.abs(data.actuator_velocity[aids]-data.qvel[indices])))\n'
                                      '                if not enabled:\n'
                                      '                    require(mismatch > .01,\n'
                                      "                            'Disabled regression did not "
                                      "exercise moving joints against zeroed telemetry')\n"
                                      "                checks.append({'enabled': enabled, "
                                      "'velocity_sign': sign,\n"
                                      "                    'physical_joint_speed_max_rad_s': "
                                      'float(np.max(np.abs(data.qvel[indices]))),\n'
                                      "                    'native_actuator_velocity_max_abs': "
                                      'float(np.max(np.abs(data.actuator_velocity))),\n'
                                      "                    'native_joint_velocity_difference_max': "
                                      'mismatch,\n'
                                      "                    'actuator_force_max_abs_Nm': "
                                      'float(np.max(np.abs(data.actuator_force))),\n'
                                      "                    'qfrc_actuator_max_abs': "
                                      'float(np.max(np.abs(data.qfrc_actuator))),\n'
                                      '                    '
                                      "'legacy_disabled_velocity_assertion_would_fail': (not "
                                      'enabled and mismatch >= 1e-8)})\n'
                                      '                # Negative controls perturb only isolated '
                                      'diagnostic arrays;\n'
                                      '                # telemetry must be rejected, not silently '
                                      'recomputed by audit.\n'
                                      "                fields = ('actuator_velocity', "
                                      "'actuator_force', 'qfrc_actuator',\n"
                                      "                          'qfrc_applied', 'xfrc_applied')\n"
                                      '                for field in fields:\n'
                                      '                    value = getattr(data, field)\n'
                                      '                    saved = value.copy()\n'
                                      '                    flat = value.reshape(-1)\n'
                                      '                    flat[0] += .01\n'
                                      '                    caught = False\n'
                                      '                    try:\n'
                                      '                        audit_motor_output(mj, np, model, '
                                      'data, bindings, root_dofs)\n'
                                      '                    except ValueError:\n'
                                      '                        caught = True\n'
                                      '                    finally:\n'
                                      '                        value[:] = saved\n'
                                      "                    require(caught, 'Motor audit accepted "
                                      "corrupted '+field)\n"
                                      "                    rejected.append({'enabled': enabled, "
                                      "'field': field, 'velocity_sign': sign})\n"
                                      '                audit_motor_output(mj, np, model, data, '
                                      'bindings, root_dofs)\n'
                                      '    finally:\n'
                                      '        model.opt.disableflags = previous_flags\n'
                                      '    require(int(model.opt.disableflags) == previous_flags, '
                                      "'Actuation probe failed to restore engine options')\n"
                                      "    print('MUJOCO_ACTUATION_MODES_VERIFIED cases=6 "
                                      "corrupted_telemetry_rejected=30', flush=True)\n"
                                      "    return {'status': 'MUJOCO_ACTUATION_MODES_VERIFIED', "
                                      "'cases': checks,\n"
                                      "            'corruption_cases_rejected': rejected, "
                                      "'model_flags_restored': True,\n"
                                      '            '
                                      "'legacy_disabled_velocity_assertion_reproduced': True,\n"
                                      "            'simulation_steps': 0,\n"
                                      "            'meaning': 'Native refreshed telemetry under "
                                      "enabled/disabled/re-enabled actuation, not standing'}\n"
                                      '\n'
                                      '\n'
                                      'def native_actuator_probe(mj, np, model, base, mapping, '
                                      'bindings, root_dofs,\n'
                                      '                          rig, profile, geoms, clip, pp, '
                                      'ground, bridge, channels):\n'
                                      '    data = mj.MjData(model)\n'
                                      '    cases = 0\n'
                                      '    max_geometry = 0.\n'
                                      '    # Test at two different joint orientations, not just '
                                      'identity.\n'
                                      "    for ordinal in (0, len(clip['frames'])//2):\n"
                                      "        person = clip['frames'][ordinal]['people'][0]\n"
                                      '        data.qpos[:] = pp.encode_qpos(rig, person, mapping, '
                                      'profile, model.nq)\n'
                                      '        data.qvel[:] = 0.\n'
                                      '        data.ctrl[:] = 0.\n'
                                      '        mj.mj_forward(model, data)\n'
                                      "        canonical = rig.forward(person['local_rotations'], "
                                      "person['root_position'])\n"
                                      '        bridge.compare_world(canonical, '
                                      "bridge.read_world(data, mapping), 'Step36 actuator model "
                                      "pose')\n"
                                      '        max_geometry = max(max_geometry, '
                                      'ground.compiled_geometry_audit(\n'
                                      '            mj, np, model, data, geoms, canonical, '
                                      'bridge))\n'
                                      '        for ch in bindings:\n'
                                      '            for sign in (-1., 1.):\n'
                                      '                data.ctrl[:] = 0.\n'
                                      "                data.ctrl[ch['actuator_id']] = sign\n"
                                      '                mj.mj_fwdActuation(model, data)\n'
                                      '                audit_motor_output(mj, np, model, data, '
                                      'bindings, root_dofs)\n'
                                      '                cases += 1\n'
                                      '        data.qvel[:] = np.linspace(-0.15, 0.15, model.nv)\n'
                                      '        for ch in bindings:\n'
                                      "            data.ctrl[ch['actuator_id']] = (1 if ch['axis'] "
                                      "% 2 == 0 else -1)*4*ch['limit_Nm']\n"
                                      '        mj.mj_forward(model, data)\n'
                                      '        require(audit_motor_output(mj, np, model, data, '
                                      'bindings, root_dofs) == len(bindings),\n'
                                      "                'Deliberate saturation was not clamped')\n"
                                      '        cases += 1\n'
                                      '        target = data.qpos.copy()\n'
                                      '        # Deliberately give free-root target absurd '
                                      'translation; it must NOT affect commands.\n'
                                      '        error = apply_controller(mj, np, model, data, '
                                      'target, bindings)\n'
                                      '        baseline = data.ctrl.copy()\n'
                                      "        root_address = mapping[rig.root]['qpos_address']\n"
                                      '        target[root_address:root_address+3] += [10., -11., '
                                      '12.]\n'
                                      '        for name, entry in mapping.items():\n'
                                      "            if entry['kind'] in ('free', 'ball'):\n"
                                      "                a = entry['qpos_address']+(3 if "
                                      "entry['kind'] == 'free' else 0)\n"
                                      '                target[a:a+4] *= -1\n'
                                      '        changed = apply_controller(mj, np, model, data, '
                                      'target, bindings)\n'
                                      '        require(np.max(np.abs(data.ctrl-baseline)) < 1e-8,\n'
                                      "                'Commands depend on quaternion sign or a "
                                      "free-root target')\n"
                                      '        cases += 1\n'
                                      '    # A corrupted root transmission must fail binding '
                                      'before any experiment is allowed.\n'
                                      "    victim = int(bindings[0]['actuator_id'])\n"
                                      '    previous = int(model.actuator_trnid[victim, 0])\n'
                                      '    model.actuator_trnid[victim, 0] = '
                                      "mapping[rig.root]['joint_id']\n"
                                      '    rejected = False\n'
                                      '    try:\n'
                                      '        bind_actuators(mj, np, model, base, rig, profile, '
                                      'mapping, channels)\n'
                                      '    except ValueError:\n'
                                      '        rejected = True\n'
                                      '    finally:\n'
                                      '        model.actuator_trnid[victim, 0] = previous\n'
                                      "    require(rejected, 'Deliberate free-root transmission "
                                      "was not rejected')\n"
                                      '    modes = native_actuation_modes_probe(mj, np, model, '
                                      'bindings, root_dofs)\n'
                                      "    print(f'MUJOCO_ACTUATION_VERIFIED "
                                      'channels={len(bindings)} cases={cases} '
                                      "root_motor_rejected=True', flush=True)\n"
                                      "    return {'status': 'MUJOCO_ACTUATION_VERIFIED', "
                                      "'channels': len(bindings),\n"
                                      "            'native_cases': cases, "
                                      "'free_root_motor_corruption_rejected': rejected,\n"
                                      "            'maximum_compiled_geometry_support_error_m': "
                                      'max_geometry,\n'
                                      "            'kinematics_and_mechanics_preserved': True, "
                                      "'actuation_modes': modes}\n"
                                      '\n'
                                      '\n'
                                      'def limit_excess_deg(data, mapping, profile):\n'
                                      '    excess = 0.\n'
                                      '    for name, spec in profile.items():\n'
                                      "        a = mapping[name]['qpos_address']\n"
                                      "        if spec['type'] == 'hinge':\n"
                                      '            angle = float(data.qpos[a]); lo, hi = '
                                      "spec['range_rad']\n"
                                      '            excess = max(excess, lo-angle, angle-hi)\n'
                                      "        elif spec['type'] == 'ball':\n"
                                      '            q = data.qpos[a:a+4]\n'
                                      '            angle = 2*math.atan2(math.hypot(*(float(x) for '
                                      'x in q[1:])), abs(float(q[0])))\n'
                                      '            excess = max(excess, '
                                      "angle-spec['range_rad'][1])\n"
                                      '    return math.degrees(max(0., excess))\n'
                                      '\n'
                                      '\n'
                                      'def foot_points(np, data, mapping):\n'
                                      '    # Fixed MATERIAL points on the rear-foot and toe rigid '
                                      'bodies, not changing\n'
                                      '    # contact minima or contact-list indices. Neutral sole '
                                      'samples are explicit.\n'
                                      '    result = []\n'
                                      "    for side in ('left', 'right'):\n"
                                      "        for frame, local in ((side+'_ankle', (0., -.045, "
                                      '-.10)),\n'
                                      "                             (side+'_mtp', (0., .05, "
                                      '-.04))):\n'
                                      "            bid = mapping[frame]['body_id']\n"
                                      '            p = '
                                      'data.xpos[bid]+np.asarray(data.xmat[bid]).reshape(3,3) @ '
                                      'np.asarray(local)\n'
                                      '            result.append(p[:2].copy())\n'
                                      '    return np.asarray(result)\n'
                                      '\n'
                                      '\n'
                                      'def run_trial(mj, np, model, mapping, rig, profile, pp, '
                                      'ground, bridge,\n'
                                      '              bindings, root_dofs, initial, target, label, '
                                      'duration_s, enabled,\n'
                                      '              out, check_fall=True, '
                                      'contact_observer=None):\n'
                                      '    """One initialization. Only native stepping advances '
                                      'the physical state."""\n'
                                      '    require(isinstance(enabled, bool) and enabled == '
                                      'actuation_enabled(mj, model),\n'
                                      "            'Trial actuation request differs from engine "
                                      "disableflags')\n"
                                      '    data = mj.MjData(model)\n'
                                      '    data.qpos[:] = pp.encode_qpos(rig, initial, mapping, '
                                      'profile, model.nq)\n'
                                      '    data.qvel[:] = 0.\n'
                                      '    mj.mj_forward(model, data)\n'
                                      '    mj.mj_subtreeVel(model, data)\n'
                                      "    root_body = mapping[rig.root]['body_id']\n"
                                      '    initial_com = '
                                      'np.asarray(data.subtree_com[root_body]).copy()\n'
                                      '    initial_com_v = '
                                      'np.asarray(data.subtree_linvel[root_body]).copy()\n'
                                      '    initial_pelvis = float(data.xpos[root_body, 2])\n'
                                      '    mass = float(np.sum(model.body_mass))\n'
                                      '    h = float(model.opt.timestep); steps = '
                                      'round(duration_s/h)\n'
                                      '    require(abs(h*steps-duration_s) < 1e-12 and steps > 0, '
                                      "'Non-integral trial step count')\n"
                                      '    floor_id = int(mj.mj_name2id(model, '
                                      "mj.mjtObj.mjOBJ_GEOM, 'floor'))\n"
                                      '    observer = contact_observer or ContactObserver(mj, np, '
                                      'model, floor_id)\n'
                                      '    require(observer.model is model and observer.states == '
                                      "0, 'Observer belongs to another model or trial')\n"
                                      "    trace = out/(label+'.jsonl.gz')\n"
                                      "    canonical_path = out/(label+'_canonical.jsonl.gz')\n"
                                      '    tail = []\n'
                                      '    floor_impulse = np.zeros(3)\n'
                                      '    minimum_distance = 0.\n'
                                      '    max_limit = max_torque = peak_floor = 0.\n'
                                      '    foot_origin = None\n'
                                      '    foot_drift = 0.\n'
                                      '    nonsole = 0\n'
                                      '    reason = None\n'
                                      '    contact_samples = 0\n'
                                      '    samples = canonical_samples = 0\n'
                                      '    last_progress = -1\n'
                                      "    print(f'STEP36_TRIAL {label} dt={h:g} "
                                      "duration={duration_s:g} powered={enabled}', flush=True)\n"
                                      "    with (trace.open('xb') as raw, "
                                      "canonical_path.open('xb') as cr,\n"
                                      "          gzip.GzipFile(fileobj=raw, mode='wb', "
                                      "filename='', mtime=0) as compressed,\n"
                                      "          gzip.GzipFile(fileobj=cr, mode='wb', filename='', "
                                      'mtime=0) as cc):\n'
                                      '        for step in range(steps+1):\n'
                                      '            require(abs(float(data.time)-step*h) < 1e-8, '
                                      "'Engine time jumped or reset')\n"
                                      '            require(np.all(np.isfinite(data.qpos)) and '
                                      "np.all(np.isfinite(data.qvel)), 'Nonfinite physical "
                                      "state')\n"
                                      '            warnings = {str(i): int(data.warning[i].number) '
                                      'for i in range(int(mj.mjtWarning.mjNWARNING))\n'
                                      '                        if data.warning[i].number}\n'
                                      "            require(not warnings, f'Engine warning in "
                                      "{label}: {warnings}')\n"
                                      '            state_before = (data.qpos.copy(), '
                                      'data.qvel.copy(), float(data.time))\n'
                                      '            error = apply_controller(mj, np, model, data, '
                                      'target, bindings)\n'
                                      '            # Control is frozen until the next step. '
                                      'Forward refresh includes the\n'
                                      '            # current control in contact forces but never '
                                      'integrates or sets poses.\n'
                                      '            mj.mj_forward(model, data)\n'
                                      '            mj.mj_subtreeVel(model, data)\n'
                                      '            require(np.array_equal(data.qpos, '
                                      'state_before[0]) and np.array_equal(data.qvel, '
                                      'state_before[1])\n'
                                      '                    and float(data.time) == '
                                      "state_before[2], 'Controller/telemetry changed the physical "
                                      "state')\n"
                                      '            require(np.all(np.isfinite(data.qacc)), '
                                      "'Nonfinite acceleration')\n"
                                      '            require(enabled == actuation_enabled(mj, '
                                      "model), 'Trial actuation mode changed')\n"
                                      '            sat = audit_motor_output(mj, np, model, data, '
                                      'bindings, root_dofs)\n'
                                      '            contact = observer.measure(data, '
                                      "CRITERIA['nonsole_force_threshold_N'])\n"
                                      "            force = contact['floor_force_world_N']\n"
                                      '            distance = '
                                      "contact['minimum_floor_contact_distance_m']\n"
                                      "            active = contact['active_floor_contacts']\n"
                                      '            require(np.array_equal(data.qpos, '
                                      'state_before[0]) and np.array_equal(data.qvel, '
                                      'state_before[1])\n'
                                      '                    and float(data.time) == '
                                      "state_before[2], 'Contact observation changed physical "
                                      "state')\n"
                                      '            contact_samples += active\n'
                                      '            minimum_distance = min(minimum_distance, '
                                      'distance)\n'
                                      '            peak_floor = max(peak_floor, float(force[2]))\n'
                                      '            torque_max = '
                                      'float(np.max(np.abs(data.actuator_force)))\n'
                                      '            max_torque = max(max_torque, torque_max)\n'
                                      '            excess = limit_excess_deg(data, mapping, '
                                      'profile)\n'
                                      '            max_limit = max(max_limit, excess)\n'
                                      '            tilt = math.degrees(math.acos(max(-1., min(1., '
                                      'float(data.xmat[root_body, 8])))))\n'
                                      '            z = float(data.xpos[root_body, 2])\n'
                                      '            rms_error, max_error = '
                                      'joint_error_metrics(error, bindings)\n'
                                      '            speed = '
                                      'float(np.linalg.norm(data.subtree_linvel[root_body]))\n'
                                      '            nonsole += '
                                      "int(contact['nonsole_floor_support'])\n"
                                      '            if step*h >= .5-1e-12:\n'
                                      '                points = foot_points(np, data, mapping)\n'
                                      '                if foot_origin is None:\n'
                                      '                    foot_origin = points.copy()\n'
                                      '                foot_drift = max(foot_drift, '
                                      'float(np.max(np.linalg.norm(points-foot_origin, axis=1))))\n'
                                      '            if step*h >= '
                                      "duration_s-CRITERIA['tail_window_s']-1e-12:\n"
                                      '                tail.append((z, tilt, rms_error, max_error, '
                                      'speed, float(force[2]), sat/len(bindings)))\n'
                                      '            falling = check_fall and (z < '
                                      "CRITERIA['fall_root_height_m'] or tilt > "
                                      "CRITERIA['fall_tilt_deg'])\n"
                                      "            record = {'time_seconds': float(data.time), "
                                      "'qpos': data.qpos.tolist(),\n"
                                      "                'qvel': data.qvel.tolist(), 'ctrl': "
                                      'data.ctrl.tolist(),\n'
                                      "                'actuator_force_Nm': "
                                      'data.actuator_force.tolist(),\n'
                                      "                'floor_force_world_N': force.tolist(), "
                                      "'active_floor_contacts': active,\n"
                                      "                'minimum_contact_distance_m': distance, "
                                      "'pelvis_z_m': z,\n"
                                      "                'root_tilt_deg': tilt, 'com_m': "
                                      'data.subtree_com[root_body].tolist(),\n'
                                      "                'com_velocity_m_s': "
                                      'data.subtree_linvel[root_body].tolist(),\n'
                                      "                'joint_rms_error_rad': rms_error, "
                                      "'joint_max_error_rad': max_error,\n"
                                      "                'saturated_channels': sat, "
                                      "'joint_limit_excess_deg': excess,\n"
                                      "                'self_contacts': contact['self_contacts'], "
                                      "'self_gap_capped_m': contact['self_gap_capped_m'],\n"
                                      "                'self_gap_pair': contact['self_gap_pair']}\n"
                                      '            compressed.write((json.dumps(record, '
                                      "allow_nan=False, separators=(',', ':'))+'\\n').encode())\n"
                                      '            samples += 1\n'
                                      '            if step % max(1, round(.01/h)) == 0 or step == '
                                      'steps or falling:\n'
                                      '                actual = pp.canonical_from_qpos(rig, '
                                      "data.qpos, mapping, profile, initial['id'])\n"
                                      '                '
                                      "bridge.compare_world(rig.forward(actual['local_rotations'], "
                                      "actual['root_position']),\n"
                                      '                                     '
                                      "bridge.read_world(data, mapping), label+'/canonical')\n"
                                      "                cc.write((json.dumps({'time_seconds': "
                                      "float(data.time), 'person': actual},\n"
                                      "                        allow_nan=False, separators=(',', "
                                      "':'))+'\\n').encode())\n"
                                      '                canonical_samples += 1\n'
                                      '            second = int((step*h)+1e-9)\n'
                                      '            if second != last_progress:\n'
                                      "                print(f'STEP36_PROGRESS {label} "
                                      "t={step*h:.3f}s pelvis={z:.3f}m tilt={tilt:.2f}deg '\n"
                                      '                      '
                                      "f'error_rms={math.degrees(rms_error):.2f}deg "
                                      "saturation={sat}/{len(bindings)}', flush=True)\n"
                                      '                last_progress = second\n'
                                      '            if falling:\n'
                                      "                reason = 'fall_height_or_tilt'\n"
                                      '                break\n'
                                      '            if step == steps:\n'
                                      '                break\n'
                                      '            floor_impulse += force*h\n'
                                      '            mj.mj_step(model, data)\n'
                                      '            mj.mj_forward(model, data)\n'
                                      '    # All output streams are closed before computing '
                                      'receipts.\n'
                                      '    completed = step == steps and reason is None\n'
                                      '    if tail:\n'
                                      '        values = np.asarray(tail)\n'
                                      "        tm = {'samples': len(tail), 'minimum_pelvis_z_m': "
                                      'float(min(values[:, 0])),\n'
                                      "            'maximum_root_tilt_deg': float(max(values[:, "
                                      '1])),\n'
                                      "            'joint_rms_error_deg': "
                                      'math.degrees(float(np.sqrt(np.mean(values[:, 2]**2)))),\n'
                                      "            'maximum_joint_error_deg': "
                                      'math.degrees(float(max(values[:, 3]))),\n'
                                      "            'com_speed_rms_m_s': "
                                      'float(np.sqrt(np.mean(values[:, 4]**2))),\n'
                                      "            'mean_floor_force_N': float(np.mean(values[:, "
                                      '5])),\n'
                                      "            'saturation_fraction': float(np.mean(values[:, "
                                      '6]))}\n'
                                      '    else:\n'
                                      "        tm = {k: None for k in ('minimum_pelvis_z_m', "
                                      "'maximum_root_tilt_deg', 'joint_rms_error_deg',\n"
                                      "              'maximum_joint_error_deg', "
                                      "'com_speed_rms_m_s', 'mean_floor_force_N', "
                                      "'saturation_fraction')}\n"
                                      "        tm['samples'] = 0\n"
                                      '    final_com = '
                                      'np.asarray(data.subtree_com[root_body]).copy()\n'
                                      '    final_v = '
                                      'np.asarray(data.subtree_linvel[root_body]).copy()\n'
                                      "    result = {'label': label, 'completed': completed, "
                                      "'stop_reason': reason,\n"
                                      "        'powered': enabled, 'integration_steps': step, "
                                      "'trace_samples': samples,\n"
                                      "        'canonical_samples': canonical_samples, "
                                      "'timestep_s': h, 'duration_s': float(data.time),\n"
                                      "        'initial_pelvis_z_m': initial_pelvis, "
                                      "'initial_com_m': initial_com.tolist(),\n"
                                      "        'initial_com_velocity_m_s': initial_com_v.tolist(), "
                                      "'final_com_m': final_com.tolist(),\n"
                                      "        'final_com_velocity_m_s': final_v.tolist(), "
                                      "'weight_N': mass*9.81,\n"
                                      "        'peak_floor_vertical_force_N': peak_floor, "
                                      "'minimum_contact_distance_m': minimum_distance,\n"
                                      "        'maximum_limit_excess_deg': max_limit, "
                                      "'maximum_actuator_axis_torque_Nm': max_torque,\n"
                                      "        'foot_landmark_drift_after_half_second_m': "
                                      'foot_drift,\n'
                                      "        'nonsole_support_samples': nonsole, "
                                      "'active_contact_samples': contact_samples,\n"
                                      "        'tail': tm, 'floor_impulse_world_Ns': "
                                      'floor_impulse.tolist(),\n'
                                      "        'impulse_momentum_residual_Ns': "
                                      '(mass*(final_v-initial_com_v)-\n'
                                      '            '
                                      'mass*np.asarray(model.opt.gravity)*float(data.time)-floor_impulse).tolist(),\n'
                                      "        'pose_assignments_after_initialization': 0, "
                                      "'external_forces_or_root_actuators': False,\n"
                                      "        'trace_file': trace.name, 'trace_sha256': "
                                      'bridge.digest(trace.read_bytes()),\n'
                                      "        'canonical_file': canonical_path.name, "
                                      "'canonical_sha256': "
                                      'bridge.digest(canonical_path.read_bytes()),\n'
                                      "        'model_disableflags': int(model.opt.disableflags),\n"
                                      "        'motor_telemetry_audit': "
                                      "('enabled_unit_axis_velocity_and_bounded_torque' if "
                                      'enabled\n'
                                      '                                  else '
                                      "'disabled_zero_motor_telemetry_and_forces; "
                                      "qvel_remains_physical'),\n"
                                      "        'self_contact_observations': observer.summary(),\n"
                                      "        'final_canonical_state': "
                                      'pp.canonical_from_qpos(rig, data.qpos, mapping, profile, '
                                      "initial['id'])}\n"
                                      "    result['posture_hold'] = hold_verdict(result) if "
                                      "duration_s == CRITERIA['duration_s'] else None\n"
                                      "    bridge.save_json_new(out/(label+'_summary.json'), "
                                      'result)\n'
                                      "    print(f'STEP36_TRIAL_RECORDED {label} "
                                      "completed={completed} '\n"
                                      '          f\'hold={result["posture_hold"]["passed"] if '
                                      'result["posture_hold"] else "not_applicable"}\', '
                                      'flush=True)\n'
                                      '    return result\n'
                                      '\n'
                                      '\n'
                                      'def run(args):\n'
                                      '    import mujoco as mj\n'
                                      '    import numpy as np\n'
                                      '    start = time.monotonic()\n'
                                      '    root = Path(args.project).resolve()\n'
                                      '    bridge, rig, pp, ground, validate_scene, snapshots = '
                                      'bind(root)\n'
                                      '    check_version(mj, bridge)\n'
                                      '    clip, receipt, base_xml, profile, geoms, mass_record = '
                                      'accepted_inputs(\n'
                                      '        root, bridge, rig, pp, ground, validate_scene, '
                                      'snapshots)\n'
                                      '    for path in '
                                      "Path(__file__).resolve().parent.glob('*.py'):\n"
                                      '        snapshots[str(path)] = path.read_bytes()\n'
                                      '    require(args.output_name and all(c.isalnum() or c in '
                                      "'_-.' for c in args.output_name)\n"
                                      "            and args.output_name not in ('.', '..'), "
                                      "'Unsafe output name')\n"
                                      "    out = ordinary(root, 'data/'+args.output_name)\n"
                                      "    require(not out.exists(), 'Output exists; preserve it "
                                      "and inspect its report/failure instead of overwriting')\n"
                                      '    out.mkdir()\n'
                                      '    try:\n'
                                      '        channels = channels_for(profile)\n'
                                      '        xml = make_actuated_xml(base_xml, channels)\n'
                                      "        bridge.write_new(out/'actuated_model.xml', "
                                      'xml.encode())\n'
                                      "        snapshots[str(out/'actuated_model.xml')] = "
                                      'xml.encode()\n'
                                      '        base = mj.MjModel.from_xml_string(base_xml)\n'
                                      '        mapping = ground.bind_physical(mj, base, rig, '
                                      'profile, geoms, bridge)\n'
                                      '        model = mj.MjModel.from_xml_string(xml)\n'
                                      '        bindings, root_dofs = bind_actuators(mj, np, model, '
                                      'base, rig, profile, mapping, channels)\n'
                                      "        for row in mass_record['bodies']:\n"
                                      "            bid = mapping[row['frame']]['body_id']\n"
                                      '            '
                                      "require(abs(float(model.body_mass[bid])-row['mass_kg']) < "
                                      '1e-10 and\n'
                                      '                    '
                                      "np.max(np.abs(model.body_inertia[bid]-row['principal_inertia_kg_m2'])) "
                                      '< 1e-10,\n'
                                      "                    'Compiled mass/inertia differ from Step "
                                      "35 receipt')\n"
                                      "        bridge.save_json_new(out/'controller_profile.json', "
                                      '{\n'
                                      "            'profile': PROFILE, 'channels': bindings, "
                                      "'criteria': CRITERIA,\n"
                                      "            'root_actuated': False,\n"
                                      "            'law': 'clamp(kp*geodesic_joint_error + "
                                      "internal qfrc_bias - kd*joint_velocity, +/- axis_limit)',\n"
                                      "            'derivative_term': 'Native affine actuator "
                                      "velocity bias; implicitfast handles its damping',\n"
                                      "            'target': 'Stationary initial internal joint "
                                      "pose; no world/base/COM target feedback',\n"
                                      "            'torque_limit_scope': 'Per actuator axis; "
                                      "ball-vector limit can reach sqrt(3)*per-axis limit',\n"
                                      "            'mass_scope': 'UNCHANGED Step 35 "
                                      'geometry-derived 70 kg mannequin, not human mass/strength '
                                      "data'})\n"
                                      "        print(f'STEP36_ACTUATED_MODEL_COMPILED "
                                      "channels={model.nu} free_root_dofs={len(root_dofs)}', "
                                      'flush=True)\n'
                                      '        native = native_actuator_probe(mj, np, model, base, '
                                      'mapping, bindings, root_dofs,\n'
                                      '            rig, profile, geoms, clip, pp, ground, bridge, '
                                      'channels)\n'
                                      "        bridge.save_json_new(out/'actuation_report.json', "
                                      'native)\n'
                                      '        nominal = '
                                      "copy.deepcopy(clip['frames'][0]['people'][0])\n"
                                      "        nominal['id'] = 'physics_dancer_001'\n"
                                      "        nominal['root_position'][:2] = [0., 0.]\n"
                                      "        nominal['root_position'][2] += "
                                      '.001-pp.proxy_minimum_z(geoms,\n'
                                      "            *rig.forward(nominal['local_rotations'], "
                                      "nominal['root_position']))\n"
                                      '        target = np.asarray(pp.encode_qpos(rig, nominal, '
                                      'mapping, profile, model.nq))\n'
                                      '        variants = [\n'
                                      "            ('powered_no_contact', .001, .30, True, False, "
                                      '0.),\n'
                                      "            ('passive_1000hz', .001, "
                                      "CRITERIA['duration_s'], False, True, 0.),\n"
                                      "            ('hold_1000hz', .001, CRITERIA['duration_s'], "
                                      'True, True, 0.),\n'
                                      "            ('hold_2000hz', .0005, CRITERIA['duration_s'], "
                                      'True, True, 0.),\n'
                                      "            ('tilt_forward_1000hz', .001, "
                                      "CRITERIA['duration_s'], True, True, -2.),\n"
                                      '        ]\n'
                                      '        trials = []\n'
                                      '        airborne_check = None\n'
                                      '        for label, h, duration, enabled, contacts, angle in '
                                      'variants:\n'
                                      '            trial_model = mj.MjModel.from_xml_string(xml)\n'
                                      '            trial_model.opt.timestep = h\n'
                                      '            if not contacts:\n'
                                      '                trial_model.opt.disableflags |= '
                                      'int(mj.mjtDisableBit.mjDSBL_CONTACT)\n'
                                      '            if not enabled:\n'
                                      '                trial_model.opt.disableflags |= '
                                      'int(mj.mjtDisableBit.mjDSBL_ACTUATION)\n'
                                      '            initial = copy.deepcopy(nominal)\n'
                                      '            if angle:\n'
                                      "                initial['local_rotations'][rig.root] = "
                                      'list(bridge.axis_angle((1., 0., 0.), math.radians(angle)))\n'
                                      '                # INITIAL placement only: do not start a '
                                      'tilted sole inside the floor.\n'
                                      "                initial['root_position'][2] += "
                                      '.001-pp.proxy_minimum_z(geoms,\n'
                                      '                    '
                                      "*rig.forward(initial['local_rotations'], "
                                      "initial['root_position']))\n"
                                      '            result = run_trial(mj, np, trial_model, '
                                      'mapping, rig, profile, pp, ground, bridge,\n'
                                      '                bindings, root_dofs, initial, target, '
                                      'label, duration, enabled, out, check_fall=contacts)\n'
                                      '            if not contacts:\n'
                                      "                n = result['integration_steps']; dt = "
                                      "result['timestep_s']\n"
                                      '                expected = '
                                      "np.asarray(result['initial_com_m'])+np.asarray([0.,0.,-9.81])*dt*dt*n*(n+1)/2\n"
                                      '                expected_v = '
                                      'np.asarray([0.,0.,-9.81])*n*dt\n'
                                      '                pos_error = '
                                      "float(np.linalg.norm(np.asarray(result['final_com_m'])-expected))\n"
                                      '                vel_error = '
                                      "float(np.linalg.norm(np.asarray(result['final_com_velocity_m_s'])-expected_v))\n"
                                      "                require(result['active_contact_samples'] == "
                                      "0 and result['peak_floor_vertical_force_N'] == 0.,\n"
                                      "                        'Powered no-contact control has "
                                      "floor support')\n"
                                      '                # Internal actuator motion makes this a '
                                      'numerical COM consistency\n'
                                      '                # check, not the exact rigid-translation '
                                      'test in Step 35.\n'
                                      "                require(result['completed'] and pos_error "
                                      '<= .005 and vel_error <= .05,\n'
                                      "                        'Powered airborne COM deviates from "
                                      'gravity-only reference; investigate before standing '
                                      "claims')\n"
                                      "                airborne_check = {'position_error_m': "
                                      "pos_error, 'velocity_error_m_s': vel_error,\n"
                                      "                    'position_budget_m': .005, "
                                      "'velocity_budget_m_s': .05,\n"
                                      "                    'meaning': 'Numerical freefall COM "
                                      'check with internal actuation, not exact analytic dynamics '
                                      "of every limb'}\n"
                                      '            trials.append(result)\n'
                                      "        a, b = [next(t for t in trials if t['label'] == "
                                      "name) for name in ('hold_1000hz', 'hold_2000hz')]\n"
                                      "        achieved = a['posture_hold']['passed'] and "
                                      "b['posture_hold']['passed']\n"
                                      '        bridge.ensure_unchanged(snapshots)\n'
                                      '        for trial in trials:\n'
                                      "            for file_key, hash_key in (('trace_file', "
                                      "'trace_sha256'), ('canonical_file', 'canonical_sha256')):\n"
                                      '                '
                                      'require(bridge.digest((out/trial[file_key]).read_bytes()) '
                                      '== trial[hash_key],\n'
                                      "                        'Output changed during experiment: "
                                      "'+trial[file_key])\n"
                                      "        result = {'schema': "
                                      "'dancemotion.posture_hold_experiment.v1',\n"
                                      "            'status': 'POSTURE_HOLD_EXPERIMENT_COMPLETE',\n"
                                      "            'actuation_status': native['status'],\n"
                                      "            'standing_status': "
                                      "'BOUNDED_POSTURE_HOLD_ESTABLISHED' if achieved else "
                                      "'STANDING_NOT_ESTABLISHED',\n"
                                      "            'audit_revision': "
                                      "'actuation_mode_semantics.v2',\n"
                                      "            'mujoco_version': mj.mj_versionString(), "
                                      "'python_version': platform.python_version(),\n"
                                      "            'accepted_ground_probe_sha256': "
                                      "bridge.digest(snapshots[str(root/'data/mujoco_step35/report.json')]),\n"
                                      "            'source_sha256': receipt['source_sha256'],\n"
                                      "            'base_model_sha256': receipt['model_sha256'], "
                                      "'model_file': 'actuated_model.xml',\n"
                                      "            'model_sha256': bridge.digest(xml.encode()), "
                                      "'inputs_unchanged': True,\n"
                                      "            'criteria': CRITERIA, 'controller': PROFILE, "
                                      "'actuation_probe': native,\n"
                                      "            'airborne_com_check': airborne_check,\n"
                                      "            'implementation_sha256': {p.name: "
                                      'bridge.digest(p.read_bytes()) for p in '
                                      "Path(__file__).resolve().parent.glob('*.py')},\n"
                                      "            'controller_profile_sha256': "
                                      "bridge.digest((out/'controller_profile.json').read_bytes()),\n"
                                      "            'simulation_steps': sum(x['integration_steps'] "
                                      'for x in trials),\n'
                                      "            'trials': trials, "
                                      "'neutral_timestep_comparison': {\n"
                                      "                'both_holds_passed': achieved,\n"
                                      "                'final_com_difference_m': "
                                      "math.dist(a['final_com_m'], b['final_com_m']),\n"
                                      "                'meaning': 'Two step sizes, no convergence "
                                      "proof; compare after behavioral outcomes'},\n"
                                      "            'elapsed_seconds': time.monotonic()-start,\n"
                                      "            'limitations': [\n"
                                      "                'Experimental posture servo, not a "
                                      'COM/balance planner, learned controller or danced '
                                      "phrase.',\n"
                                      "                'Target internal posture only. No root "
                                      'motor, welded foot, external support or per-step state '
                                      "resets.',\n"
                                      "                'Engine bias feedforward applies through "
                                      'bounded internal torque channels; the free base receives '
                                      "none.',\n"
                                      "                'Gains and torque bounds are engineering "
                                      "parameters, not human strength or motor calibration.',\n"
                                      "                'Inherited geometry-derived masses and "
                                      'approximate articulated sole proxies remain '
                                      "uncalibrated.',\n"
                                      "                'Ground contacts only. Self-contact and "
                                      "multiple interacting actors remain excluded.',\n"
                                      "                'A passing nominal four-second hold is not "
                                      'general stability, disturbance recovery or biomechanical '
                                      "validity.',\n"
                                      "                'Falls and failed hold criteria are "
                                      'retained outcomes; experiment completion is not standing '
                                      "success.',\n"
                                      "                'Soft contact penetration is measured, not "
                                      'corrected in output. No Blender export or training labels '
                                      "generated.',\n"
                                      "                'Canonical trace samples are at 100 Hz; "
                                      'dense native state/force traces include every integration '
                                      "state.',\n"
                                      "                'Impulse residuals are diagnostic, not a "
                                      "validated force-conservation certificate.']}\n"
                                      "        bridge.save_json_new(out/'report.json', result)\n"
                                      "        print('POSTURE_HOLD_EXPERIMENT_COMPLETE', "
                                      'flush=True)\n'
                                      "        print(result['standing_status'], flush=True)\n"
                                      "        print('Report:', out/'report.json', flush=True)\n"
                                      '        return result\n'
                                      '    except BaseException as error:\n'
                                      '        try:\n'
                                      "            bridge.save_json_new(out/'failure.json', "
                                      "{'status': 'STEP36_EXECUTION_FAILED',\n"
                                      "                'error_type': type(error).__name__, "
                                      "'error': str(error),\n"
                                      "                'partial_outputs_preserved': True, "
                                      "'success_report_written': (out/'report.json').exists()})\n"
                                      '        except Exception:\n'
                                      '            pass\n'
                                      '        raise\n'
                                      '\n'
                                      '\n'
                                      'def main():\n'
                                      '    p = argparse.ArgumentParser(description=__doc__)\n'
                                      "    p.add_argument('--project', default='.')\n"
                                      "    p.add_argument('--output-name', "
                                      "default='mujoco_step36')\n"
                                      '    try:\n'
                                      '        run(p.parse_args())\n'
                                      '    except Exception as error:\n'
                                      "        print('STEP36_STOP:', error, file=sys.stderr, "
                                      'flush=True)\n'
                                      '        traceback.print_exc()\n'
                                      '        raise SystemExit(1)\n'
                                      '\n'
                                      '\n'
                                      "if __name__ == '__main__':\n"
                                      '    main()\n'}

def digest(raw): return hashlib.sha256(raw).hexdigest()

def owned(root,relative):
    p=Path(relative)
    if p.is_absolute() or not p.parts or any(x in ('.','..') for x in p.parts):
        raise ValueError('Expected ordinary project-relative path')
    q=root
    for part in p.parts:
        q=q/part
        if q.is_symlink():raise ValueError('Symlink forbidden: '+str(q))
    q.resolve().relative_to(root.resolve())
    return q


def check(root):
    state={}
    for rel,want in BASELINE.items():
        path=owned(root,rel);raw=path.read_bytes();state[rel]=raw
        expected=digest(PAYLOAD[rel].encode()) if rel in PAYLOAD else want
        if digest(raw) not in {want,expected}:raise ValueError('Source conflict: '+rel)
    names=list(PAYLOAD)
    full=all(owned(root,n).is_file() and owned(root,n).read_bytes()==v.encode() for n,v in PAYLOAD.items())
    if full:return state,True
    for rel,v in PAYLOAD.items():
        path=owned(root,rel)
        if rel in BASELINE:
            if digest(path.read_bytes())!=BASELINE[rel]:raise ValueError('Partial installation: '+rel)
        elif path.exists():raise ValueError('New destination occupied: '+rel)
    return state,False


def preflight(root):
    here=Path(__file__).resolve().parent
    for name in ('collision_policy.py','qualify_self_contact.py','test_self_contact.py'):
        compile((here/name).read_text(),name,'exec')
    with tempfile.TemporaryDirectory(prefix='.step37-preflight-',dir=owned(root,'data')) as td:
        stage=Path(td)
        for rel in BASELINE:
            p=stage/Path(rel).name;p.write_bytes(owned(root,rel).read_bytes())
        for rel,text in PAYLOAD.items():
            compile(text,rel,'exec');(stage/Path(rel).name).write_text(text)
        commands=[(str(stage/'test_posture.py'),['--project',str(root)]),
                  (str(stage/'test_actuation_modes.py'),[]),
                  (str(here/'test_self_contact.py'),['--project',str(root),'--runner-dir',str(stage)])]
        for script,args in commands:
            print('Preflight:',Path(script).name,flush=True)
            subprocess.run([sys.executable,'-B',script,*args],cwd=root,check=True,timeout=1800)
    print('STEP37_PREFLIGHT_PASS (contract/array tests; no native engine)',flush=True)


def publish(path,raw,replace=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
        if replace:os.replace(tmp,path)
        else:os.link(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)


def apply(root,do_apply=True):
    root=Path(root).resolve();old,already=check(root)
    preflight(root)
    # Check again after tests; concurrent changes must not be silently replaced.
    current,now_full=check(root)
    if old!=current or already!=now_full:raise ValueError('Source changed during preflight')
    if not do_apply:
        print('STEP37_CHECK_ONLY_PASS; source unchanged',flush=True);return None
    if already:
        print('STEP37_CONTACT_RUNNER_ALREADY_INSTALLED',flush=True);return None
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    checkpoint=owned(root,'data/source_backups/step37-self-contact-'+stamp)
    checkpoint.mkdir(parents=True,exist_ok=False)
    for rel in PAYLOAD:
        if rel in old:publish(checkpoint/rel,old[rel])
    publish(checkpoint/'manifest.json',(json.dumps({'baseline_sha256':BASELINE,
        'installed_sha256':{k:digest(v.encode()) for k,v in PAYLOAD.items()},
        'boundary':'Guarded per-file operations; not a multi-file atomic transaction.'},indent=2)+'\n').encode())
    written=[]
    try:
        # Dependency is published before the importing runner.
        for rel in sorted(PAYLOAD):
            path=owned(root,rel);raw=PAYLOAD[rel].encode()
            if rel in old:
                if path.read_bytes()!=old[rel]:raise ValueError('Source changed before replacement: '+rel)
            elif path.exists():raise ValueError('Destination occupied during install: '+rel)
            publish(path,raw,replace=rel in old);written.append(rel)
            print('Installed:',rel,flush=True)
        if not check(root)[1]:raise ValueError('Installed files do not match payload')
    except BaseException:
        for rel in reversed(written):
            path=owned(root,rel)
            if path.is_file() and path.read_bytes()==PAYLOAD[rel].encode():
                if rel in old:publish(path,old[rel],replace=True)
                else:path.unlink()
            else:print('Preserved a later edit during rollback:',rel,file=sys.stderr)
        raise
    print('Checkpoint:',checkpoint,flush=True)
    print('STEP37_CONTACT_RUNNER_INSTALLED',flush=True)
    return checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--apply',action='store_true');mode.add_argument('--check',action='store_true')
    a=p.parse_args()
    try:apply(a.project,a.apply)
    except Exception as e:raise SystemExit('STEP37_INSTALL_STOP: '+str(e)) from None

if __name__=='__main__':main()
