"""Audit and index locally available supervised packs. Count distinct underlying motion separately."""
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
dataset=here.parent
history=dataset/"planted-capture"
design=json.loads((here/"shards.json").read_text())
controls=json.loads((here/"controls.json").read_text())
lower=json.loads((here/"lower-body.json").read_text())
eight=json.loads((here/"eight-view.json").read_text())
extra=json.loads((here/"additional-training.json").read_text())
historical=json.loads((history/"dataset.json").read_text())["rows"]
assignment={}
rows=[]
segments=defaultdict(dict)
for origin,entries in (("original",historical),("mixed",design),("matched_camera",controls),("lower_body",lower),("eight_view",eight),("additional_performance",extra)):
    for row in entries:
        split=row["split"] if row["split"]!="held_out" else "development"
        group=row["group"]
        if assignment.setdefault(group,split)!=split:raise ValueError("Source leakage across splits")
        if origin=="original":
            folder=history/row["take"]
            key=row["take"]
            build="baseline"
            remote=row["original_capture"]
        else:
            folder=here/"shards"/row["shard"]
            key=row["shard"];build=row["build"]
            if not (folder/"completion.json").exists():continue
            remote=json.loads((folder/"completion.json").read_text())["originals"]
        generation=json.loads((folder/"generation.json").read_text())
        with np.load(folder/"motion.npz") as raw:
            assert hashlib.sha256(raw["positions_y_up"].tobytes()).hexdigest()==group
        quality=json.loads((folder/"view-quality.json").read_text())
        admission=json.loads((folder/"motion-check.json").read_text())
        rig=json.loads((folder/"rig-report.json").read_text())
        physics=admission["physics"]
        assert admission["admission"]["accepted"] and physics["peak_cm"]<1 and not physics["pose_violations"]
        domains=Counter()
        cam_ranges=[]
        with np.load(folder/"training.npz") as f:
            assert str(f["group"])==group
            xyz=f["xyz"]; cv=f["cv"]; intrinsics=f["K"]
            times=f["time_s"]; names=f["cameras"].tolist()
            np.testing.assert_allclose(np.diff(times),.02)
            if build=="baseline":
                wrists=xyz[:,20:22].reshape(len(xyz),6)
                norm_phase=np.linspace(0,len(wrists)-1,101)
                segments[row["skill"]][group]=np.stack([np.interp(norm_phase,np.arange(len(xyz)),w) for w in wrists.T],1).reshape(-1,2,3)
            for i,room in enumerate(f["rooms"].tolist()):
                label=folder/room/"joint-view-labels.npz"
                assert hashlib.sha256((folder/room/"capture-50hz.json").read_bytes()).hexdigest()==quality[room]["camera_manifest_sha256"]
                assert hashlib.sha256(label.read_bytes()).hexdigest()==quality[room]["archive_sha256"]
                with np.load(label) as q:
                    np.testing.assert_array_equal(times,q["time_s"])
                    np.testing.assert_array_equal(names,q["cameras"])
                    cls=q["first_surface_class"]
                    assert cls.shape==(len(times),len(names),22)
                    # Fixed skeleton slots 13/14 duplicate 16/17.
                    assert np.array_equal(cls[:,:,13:15],cls[:,:,16:18])
                    assert not np.isin(cls,[3,5]).any()
                domains.update(quality[room]["classes"])
                center=-np.einsum("tcab,tca->tcb",cv[i,...,:3],cv[i,...,3])
                distance=np.linalg.norm(center-xyz[:,None,0,:],axis=-1)
                fov=np.degrees(2*np.arctan(288/(2*intrinsics[i,:,:,1,1])))
                for c,cam in enumerate(names):
                    cam_ranges.append(dict(room=room,camera=cam,
                        travel_m=float(np.linalg.norm(np.diff(center[:,c],axis=0),axis=-1).sum()),
                        vertical_fov_deg=float(np.mean(fov[:,c])),min_height_m=float(center[:,c,2].min()),
                        max_height_m=float(center[:,c,2].max()),subject_distance_m=[float(distance[:,c].min()),float(distance[:,c].max())]))
        packed=folder/"training.npz"
        rows.append(dict(shard=key,origin=origin,split=split,group=group,skill=row["skill"],build=build,
                         views=len(names),images=len(times)*len(names)*2,frames=len(times),native_capture=remote,
                         packed=str(packed.relative_to(dataset)),sha256=hashlib.sha256(packed.read_bytes()).hexdigest(),
                         prompt=generation["prompt"],seed=generation["seed"],generator_revision=generation["revision"],
                         checkpoint_sha256=generation["checkpoint_sha256"],generator_fps=generation["fps"],
                         generated_peak_cm=physics["generated_peak_cm"],mass_kg=rig["mass_kg"],peak_cm=physics["peak_cm"],first_surfaces=domains,calibration=cam_ranges))
similar=[]
for skill,paths in segments.items():
    for i,(a,p) in enumerate(paths.items()):
        for b,q in list(paths.items())[i+1:]:
            if assignment[a]!=assignment[b]:
                similar.append(dict(skill=skill,first=a,second=b,mean_wrist_distance_cm=float(np.linalg.norm(p-q,axis=-1).mean()*100)))
summary={}
for split in ("train","development","test"):
    selected=[r for r in rows if r["split"]==split]
    summary[split]=dict(performances=len({r["group"] for r in selected}),shards=len(selected),
                        images=sum(r["images"] for r in selected),skills=dict(Counter(r["skill"] for r in selected)),
                        body_builds=dict(Counter(r["build"] for r in selected)))
ready=len([r for r in rows if r["origin"]=="mixed"])
record=dict(scope="Planted basic actions with single-person and composed two-person scenes",planned_mixed_shards=len(design),verified_mixed_shards=ready,
            planned_camera_controls=len(controls),verified_camera_controls=sum(r["origin"]=="matched_camera" for r in rows),
            planned_lower_body_shards=len(lower),verified_lower_body_shards=sum(r["origin"]=="lower_body" for r in rows),
            planned_extra_performances=len(extra),verified_extra_performances=sum(r["origin"]=="additional_performance" for r in rows),
            planned_eight_view=len(eight),verified_eight_view=sum(r["origin"]=="eight_view" for r in rows),
            complete=len(rows)==len(historical)+len(design)+len(controls)+len(lower)+len(eight)+len(extra),summary=summary,cross_split_motion_distances=similar,shards=rows)
record["multi_person"]=[]
for check in sorted((here/"groups").glob("*/group-check.json")):
    group=json.loads(check.read_text())
    packed=check.with_name("training.npz")
    assert hashlib.sha256(packed.read_bytes()).hexdigest()==group["sha256"]
    assert all(assignment[s["group"]]==group["split"] for s in group["subjects"])
    record["multi_person"].append(dict(scene=check.parent.name,packed=str(packed.relative_to(dataset)),
        native_capture=f"llm-60:dancecoach-planted-capture/dancecoach/dataset/coverage-v1/groups/{check.parent.name}",
        **group))
record["complete"]=record["complete"] and {r["scene"] for r in record["multi_person"]}=={"train-raises","train-open-wave","development-wave-raise","test-wave-raise"}
tmp=here/"release.json.tmp"
tmp.write_text(json.dumps(record,indent=2)+"\n")
tmp.replace(here/"release.json")
print(summary,ready,"/",len(design))
