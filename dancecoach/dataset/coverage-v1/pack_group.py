"""Check the two-person fixture against both physical sources and pack RGB with persistent IDs."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from PIL import Image

folder=Path(sys.argv[1]).resolve()
manifest_paths = [Path(arg) for arg in sys.argv[2:]] or [folder.parents[1]/"shards.json"]
manifest = [row for path in manifest_paths for row in json.loads(path.read_text())]
design={r["shard"]:r for r in manifest}
assert len(design)==len(manifest)
rooms=("studio","rehearsal")
packed={}
summary={}
joint_names=None
for room in rooms:
    base=folder/room
    meta=json.loads((base/"scene.json").read_text())
    srcs=meta["subjects"]
    roles={design[p["shard"]]["split"] for p in srcs}
    assert len(roles)==1
    role=roles.pop()
    if room==rooms[0]: split=role; subjects=srcs
    else: assert role==split and subjects==srcs
    with np.load(base/"observations.npz") as f:
        cams=f["cameras"].tolist()
        xyz=f["xyz"]; times=f["time_s"]; k=f["K"]; cv=f["cv"][...,:3,:]
        uv=f["uv_px"]; cl=f["first_surface_class"]; owners=f["first_surface_owner"]
        assert len(set(cams))==len(cams) and len(srcs)==2
        assert cl.shape==(len(times),len(cams),2,xyz.shape[2]) and not np.isin(cl,[5]).any()
        if room==rooms[0]:
            first_cameras=cams
            first_times=times
        else:
            assert cams==first_cameras
            np.testing.assert_array_equal(times,first_times)
        for p,source in enumerate(srcs):
            entry=design[source["shard"]]
            assert source["group"]==entry["group"]
            source_folder=(folder/entry["capture_directory"]).resolve() if "capture_directory" in entry else folder.parents[1]/"shards"/source["shard"]
            if "split_group" in entry:
                assert source["split_group"]==entry["split_group"] and source["controller_trial"]==entry["controller_trial"]
            with np.load(source_folder/"geometry.npz") as original:
                start,end=source["source_start_tick"],source["source_end_tick"]
                assert 0 <= start <= end < len(original["time_s"]) and end-start+1==len(times)
                section=slice(start,end+1)
                np.testing.assert_allclose(original["xyz"][section]+source["translation_m"],xyz[:,p],atol=1e-9,rtol=0)
                np.testing.assert_allclose(original["time_s"][section]-original["time_s"][start],times,atol=1e-10,rtol=0)
                if "joint_names" in original:
                    names=original["joint_names"].tolist()
                    if joint_names is None:joint_names=names
                    assert names==joint_names
            own=owners[:,:,p]
            valid=cl[:,:,p]==3
            assert np.all(own[valid]==2-p)
            assert np.all(own[cl[:,:,p]==2]==1+p)
        view=np.einsum("tcab,tpjb->tcpja",cv[...,:3],xyz)+cv[...,None,None,3].transpose(0,1,3,4,2)
        uvw=np.einsum("tcab,tcpjb->tcpja",k,view)
        np.testing.assert_allclose(uvw[...,:2]/uvw[...,2:],uv,atol=.001,rtol=0)
        image_manifest=json.loads((base/"images.json").read_text())
        assert len(image_manifest)==len(times)*len(cams)
        rgb=np.empty((len(times),len(cams),48,64,3),np.uint8)
        for i,r in enumerate(image_manifest):
            t,c=divmod(i,len(cams))
            assert r["tick"]==t and r["camera"]==cams[c]
            img=base/r["file"]
            assert hashlib.sha256(img.read_bytes()).hexdigest()==r["sha256"]
            with Image.open(img) as im:
                assert im.size==(384,288)
                rgb[t,c]=im.convert("RGB").resize((64,48),Image.Resampling.BOX)
        values=dict(rgb=rgb,K=k,K_rgb=np.diag([1/6,1/6,1])@k,cv=cv,world_m=xyz,
                    joints_rgb_px=uv/6,first_surface_class=cl,first_surface_owner=owners,
                    in_frame=f["in_frame"],within_clip=f["within_clip"])
        for key,x in values.items():packed.setdefault(key,[]).append(x)
        summary[room]=dict(images=len(image_manifest),cross_person_hits=int((cl==3).sum()),
                           per_person_cross_hits=[int((cl[:,:,i]==3).sum()) for i in range(2)])
extra={}
if all("split_group" in p for p in subjects):extra["split_groups"]=[p["split_group"] for p in subjects]
if joint_names is not None:extra["joint_names"]=joint_names
np.savez_compressed(folder/"training.npz",**extra,**{k:np.stack(v) for k,v in packed.items()},rooms=rooms,
                    cameras=cams,subjects=[p["id"] for p in srcs],groups=[p["group"] for p in srcs],time_s=times)
(folder/"group-check.json").write_text(json.dumps(dict(split=split,subjects=subjects,rooms=summary,cameras=cams,
                          sha256=hashlib.sha256((folder/"training.npz").read_bytes()).hexdigest()),indent=2)+"\n")
