"""Sample synchronized or transport-degraded windows from admitted single- and two-person scenes."""
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def camera_readout(ticks, views, seed):
    """At each receiver tick, return the freshest exposure delivered by that instant."""
    rng=np.random.default_rng(seed)
    delay=rng.integers(0,5,(ticks,views))
    dropped=rng.random((ticks,views))<.02
    exposure=np.arange(ticks)[:,None]
    arrivals=exposure+delay
    readout=np.full((ticks,views),-1,dtype=int)
    for c in range(views):
        valid=(~dropped[:,c])&(arrivals[:,c]<ticks)
        np.maximum.at(readout[:,c],arrivals[valid,c],exposure[valid,0])
    return np.maximum.accumulate(readout,axis=0),delay,dropped


def simulate_sensor(rgb, seed):
    rng=np.random.default_rng(seed)
    sigma=rng.uniform(0,5)
    blur=rng.uniform(0,.8)
    quality=int(rng.integers(48,96))
    frames=[]
    for x in rgb:
        image=Image.fromarray(x).filter(ImageFilter.GaussianBlur(blur))
        noisy=np.asarray(image).astype(np.float32)+rng.normal(0,sigma,x.shape)
        buffer=BytesIO()
        Image.fromarray(noisy.round().clip(0,255).astype(np.uint8)).save(buffer,"JPEG",quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:frames.append(np.array(decoded.convert("RGB")))
    return np.stack(frames)


def preceding_physics(folder, ticks, times):
    """The first exposure has no preceding transition. All physics values are targets."""
    valid=ticks>0
    result=dict(available=valid)
    with np.load(folder/"camera-intervals.npz") as intervals:
        np.testing.assert_array_equal(intervals["time_start_s"],times[:-1])
        np.testing.assert_array_equal(intervals["time_end_s"],times[1:])
        for name in ("time_start_s","time_end_s","shoe_mean_normal_force_N","shoe_normal_impulse_Ns",
                     "ground_impulse_world_Ns","work_J","delta_mechanical_energy_J"):
            values=intervals[name]
            selected=np.full((len(ticks),*values.shape[1:]),np.nan)
            selected[valid]=values[ticks[valid]-1]
            result[name]=selected
        result["shoe_sides"]=intervals["shoe_sides"]
        result["work_terms"]=intervals["work_terms"]
        if "subjects" in intervals:
            result["subjects"]=intervals["subjects"]
    return result


class Sequences:
    def __init__(self, root, split, seed, people=1, minimum_views=1, collection="release"):
        self.root=Path(root).resolve()
        self.split=split
        self.rng=np.random.default_rng(seed)
        if people not in (1,2):raise ValueError("Supported person counts are 1 and 2")
        self.people=people
        if collection in ("dart","dart-refined","dip-balance","repeated-lift") and split!="development":
            raise ValueError("Guided fixtures are development data")
        if collection=="dart-refined" and people!=1:
            raise ValueError("The matched half-millisecond captures contain one dancer")
        if collection in ("dart","dip-balance") and people==2:
            rows=[]
            directory="dart-groups" if collection=="dart" else "dip-groups"
            for check in sorted((self.root/"balance-pilot"/directory).glob("*/group-check.json")):
                group=json.loads(check.read_text())
                if collection=="dip-balance" and "physics_intervals_sha256" not in group:
                    continue
                sources=json.loads((check.parent/"sources.json").read_text())
                assert [s["controller_trial"] for s in sources]==[s["controller_trial"] for s in group["subjects"]]
                rows.append(dict(shard=str(check.parent.relative_to(self.root)),
                                 packed=str((check.parent/"training.npz").relative_to(self.root.parent)),
                                 split=group["split"],skill="+".join(s["skill"] for s in sources),
                                 group="+".join(sorted(s["split_group"] for s in sources)),
                                 build="+".join(s["build"] for s in sources),views=len(group["cameras"]),
                                 physics_intervals="physics_intervals_sha256" in group))
        elif collection=="repeated-lift":
            if people!=1:
                raise ValueError("Repeated-lift captures contain one dancer")
            rows=json.loads((self.root/"repeated-lift-development.json").read_text())
        elif collection=="dip-balance":
            pilot=self.root/"balance-pilot"
            rows=[]
            for review in sorted(pilot.glob("dip-prompt-*/development-captures/review.json")):
                inventory=json.loads(review.with_name("inventory.json").read_text())
                approved={(r["clip"],r["rig"]) for r in json.loads(review.read_text())["takes"]}
                for take in inventory["rows"]:
                    if (take["clip"],take["build"]) not in approved:
                        continue
                    folder=(pilot/take["inventory"]).parent
                    motion=json.loads((folder/"motion-check.json").read_text())["physics"]
                    source=Path(motion["source"])
                    assert source.name==take["clip"] and motion["native_trajectory_sha256"]==take["native_sha256"]
                    skill={"right-stance":"right-foot balance","left-stance":"left-foot balance"}[source.parent.name]
                    rows.append(dict(shard=str(folder.relative_to(self.root)),packed=str((folder/"training.npz").relative_to(self.root.parent)),
                                     split="development",skill=skill,group=take["split_group"],build=take["build"],
                                     views=len(take["fixed"])+len(take["moving"]),physics_intervals=True,shoe_surfaces=True))
        elif collection in ("dart","dart-refined"):
            pilot=self.root/"balance-pilot"
            evidence=json.loads((pilot/"dart-basic-evidence.json").read_text())
            actions={r["source_sha256"]:case["action"] for case in evidence["cases"]
                     for r in case["trials"] if "source_sha256" in r}
            rows=[]
            captures=evidence.get("refined_captures",[])
            if collection=="dart":
                captures=evidence["captures"]+captures
            else:
                captures=[c for c in captures if c.get("head_surface") and c.get("physics_intervals")
                          and c.get("wrist_surfaces") and np.isclose(c["timestep_ms"],.5)]
            for capture in captures:
                folder=(pilot/capture["inventory"]).parent
                trial=Path(capture["controller_trial"])
                rows.append(dict(shard=str(folder.relative_to(self.root)),packed=str((folder/"training.npz").relative_to(self.root.parent)),
                                 split=split,skill=actions[capture["source_sha256"]],group=capture["split_group"],build=capture.get("build",trial.name),
                                 views=len(capture["cameras"]),physics_intervals=capture.get("physics_intervals"),
                                 wrist_surfaces=capture.get("wrist_surfaces")))
        elif collection=="release":
            release=json.loads((self.root/"release.json").read_text())
            rows=release["shards"]
            family_splits = {}
            for shard in rows:
                family = shard.get("split_group", shard["group"])
                if family_splits.setdefault(family, shard["split"]) != shard["split"]:
                    raise ValueError(f"Motion family {family} appears in multiple release splits")
        else:
            raise ValueError(f"Unknown collection {collection}")
        if people==2 and collection=="release":
            lookup={r["shard"]:r for r in rows}
            rows=[]
            for scene in release["multi_person"]:
                actors=[lookup[p["shard"]] for p in scene["subjects"]]
                if any(actor["split"] != scene["split"] for actor in actors):
                    raise ValueError(f"Scene {scene['scene']} crosses source splits")
                rows.append(dict(shard=scene["scene"],packed=scene["packed"],split=scene["split"],
                    skill="+".join(r["skill"] for r in actors),group="+".join(r["group"] for r in actors),
                    build="+".join(r["build"] for r in actors)))
        self.strata={}
        for row in rows:
            if row["split"]==split and row.get("views",4)>=minimum_views:
                self.strata.setdefault(row["skill"],{}).setdefault(row["group"],[]).append(row)
        if not self.strata:raise ValueError(f"No complete shards for {split}")

    def window(self, length=32, nviews=None, transport=False, sensor=False, full_resolution=False, skill=None):
        if self.split!="train" and (transport or sensor):
            raise ValueError("Sensor and transport perturbations are training-only")
        rng=self.rng
        # Equal weight per skill and source, irrespective of clip length or render count.
        if skill is None:
            skill=rng.choice(sorted(self.strata))
        elif skill not in self.strata:
            raise ValueError(f"No reviewed captures for skill {skill!r} in {self.split}")
        sources=self.strata[skill]
        rows=sources[rng.choice(sorted(sources))]
        row=rows[rng.integers(len(rows))]
        folder=(self.root.parent/row["packed"]).parent
        with np.load(folder/"training.npz") as f:
            room=int(rng.integers(len(f["rooms"])))
            room_name=str(f["rooms"][room])
            views=sorted(rng.choice(len(f["cameras"]),size=nviews or int(rng.choice([1,2,4])),replace=False))
            t=f["time_s"]
            if length<=0 or length>len(t):raise ValueError("Invalid window length")
            start=int(rng.integers(len(t)-length+1))
            ticks=np.arange(start,start+length)
            seed=int(rng.integers(2**32))
            indices=(camera_readout(len(t),len(views),seed)[0][ticks] if transport
                     else np.broadcast_to(ticks[:,None],(length,len(views))))
            valid=indices>=0
            source=np.maximum(indices,0)
            ix=(room,source,np.array(views)[None,:])
            cameras=f["cameras"][views]
            if full_resolution:
                images=[]
                for exposures in source:
                    frame=[]
                    for i,c in zip(exposures,cameras,strict=True):
                        with Image.open(folder/room_name/("50hz" if self.people==1 else "rgb")/c/f"{i:04}.png") as im:
                            frame.append(np.array(im.convert("RGB")))
                    images.append(frame)
                rgb=np.array(images)
            else:
                rgb=f["rgb"][ix]
            if sensor:
                for c in range(len(views)):
                    _,first,inverse=np.unique(source[:,c],return_index=True,return_inverse=True)
                    rgb[:,c]=simulate_sensor(rgb[first,c],int(rng.integers(2**32)))[inverse]
            rgb[~valid]=0
            K=f["K" if full_resolution else "K_rgb"][ix]
            cv=f["cv"][ix]
            K[~valid]=0; cv[~valid]=0
            x=dict(rgb=rgb,K=K,world_to_camera=cv,source_tick=indices,source_time_s=np.where(valid,t[source],np.nan),
                   available=valid,receiver_time_s=t[ticks],cameras=cameras)
            world=f["xyz"] if self.people==1 else f["world_m"][room]
            y=dict(target_world_m=world[ticks],target_tick=ticks)
            if self.people==2:
                ids=f["subjects"].tolist()
                y["source_in_frame"]=f["in_frame"][ix]&valid[:,:,None,None]
                y["source_within_clip"]=f["within_clip"][ix]&valid[:,:,None,None]
                y["source_first_surface_class"]=np.where(valid[:,:,None,None],f["first_surface_class"][ix].astype(np.int16),-1)
                y["source_first_surface_owner"]=np.where(valid[:,:,None,None],f["first_surface_owner"][ix].astype(np.int16),-2)
            else:
                ids=["dancer_001"]
            px=f["joints_rgb_px"][ix]*(6 if full_resolution else 1)
            px[~valid]=np.nan
            y["source_joints_px"]=px
        if row.get("physics_intervals"):
            interval=preceding_physics(folder,ticks,t)
            if self.people==2:
                np.testing.assert_array_equal(interval["subjects"],ids)
            y["preceding_physics_interval"]=interval
        if row.get("physics_intervals") or row.get("support_windows"):
            support_path=folder/"support-window-labels.npz"
            if support_path.is_file():
                with np.load(support_path) as labels:
                    ends=labels["frame_end"]
                    start=int(ends[0])
                    np.testing.assert_array_equal(ends,np.arange(start,len(t)))
                    available=ticks>=start
                    values=labels["sustained_load_above_10N"]
                    if self.people==2:
                        np.testing.assert_array_equal(labels["subjects"],ids)
                    sustained=np.zeros((len(ticks),*values.shape[1:]),dtype=bool)
                    sustained[available]=values[ticks[available]-start]
                    y["support_window"]=dict(available=available,shoe_sides=labels["shoe_sides"],
                        frame_start=np.where(available,ticks-start,-1),frame_end=ticks.copy(),
                        sustained_load_above_10N=sustained)
        if self.people==1 and row.get("joint_view_labels",True):
            with np.load(folder/room_name/"joint-view-labels.npz") as labels:
                np.testing.assert_array_equal(labels["cameras"][views],cameras)
                ix=(source,np.array(views)[None,:])
                y["source_in_frame"]=labels["in_frame"][ix]&valid[:,:,None]
                y["source_within_clip"]=labels["within_clip"][ix]&valid[:,:,None]
                y["source_first_surface_class"]=np.where(valid[:,:,None],labels["first_surface_class"][ix].astype(np.int16),-1)
            for part in ("wrist","shoe"):
                if not row.get(part+"_surfaces"):
                    continue
                with np.load(folder/room_name/(part+"-surfaces.npz")) as skin:
                    np.testing.assert_array_equal(skin["time_s"],t)
                    np.testing.assert_array_equal(skin["cameras"][views],cameras)
                    y["source_"+part+"_surface"]=dict(joints=skin["joints"],bones=skin["bones"],
                        local_weight=np.where(valid[:,:,None],skin["local_weight"][ix],np.nan),
                        skin_weights=np.where(valid[:,:,None,None],skin["skin_weights"][ix],np.nan),
                        face_index=np.where(valid[:,:,None],skin["face_index"][ix],-1))
        return x,y,dict(group=row["group"],skill=skill,build=row["build"],room=room_name,shard=row["shard"],
                        readout_seed=seed,subjects=ids)
