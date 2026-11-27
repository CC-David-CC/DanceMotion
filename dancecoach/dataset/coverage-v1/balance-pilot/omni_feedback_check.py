"""Compare the two spatial guidance strengths using identical noise and measured guide sequences."""
import hashlib
import json
from pathlib import Path

import numpy as np

from screen import HERE,measure,longest


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


if __name__=="__main__":
    folder=HERE/"omni-replay-feedback"
    lineage=json.loads((folder/"lineage.json").read_text())
    guide=folder/"guides.npz"
    assert digest(guide)==lineage["guides_sha256"]
    with np.load(guide) as data:
        path=data["targets"]
        ticks=data["time_s"]
        joints=data["joints"]
    controls=[]
    rows=[]
    for s,side in enumerate(("left","right")):
        xyz=path[s]
        free=xyz[:,[8-s,11-s],1]
        stance=xyz[:,[7+s,10+s]][:,:,[0,2]]
        rise=(free-free[0]).min(axis=1)
        slip=np.linalg.norm(stance-stance[0],axis=-1).max(axis=1)
        span=longest(ticks,(rise>=.03)&(slip<=.02))
        normalized=measure(xyz,20,s)
        returned=bool(np.abs(free[-1]-free[0]).max()<=.02)
        assert span["duration_s"]>=2 and normalized["candidate"] and returned
        controls.append(dict(stance=side,absolute_hold=span,returned=returned,maximum_stance_travel_cm=100*slip.max(),
                             body_scaled=normalized))
    paired={}
    counts={}
    for bank,strength in [("omni-feedback",3),("omni-feedback7",7)]:
        screen=json.loads((HERE/bank/"screen.json").read_text())
        excerpts=json.loads((HERE/(bank+"-excerpts")/"screen.json").read_text())
        counts[bank]=dict(raw=len(screen["candidates"]),one_second_excerpt=len(excerpts["candidates"]),distinct=screen["distinct"])
        assert screen["proposals"]==screen["distinct"]==24
        for record in screen["rows"]:
            p=HERE/record["path"]
            meta=json.loads((p/"generation.json").read_text())
            s=int(meta["guide_stance"]=="right")
            assert meta["spatial_scale"]==strength and meta["guides_sha256"]==lineage["guides_sha256"]
            assert meta["anchor_sha256"]==lineage["anchor_sha256"]
            key=(meta["seed"],meta["batch_index"])
            shared={k:meta[k] for k in ("prompt","batch_size","cfg","steps","clip_revision","checkpoint_sha256","stats")}
            if key in paired:
                assert paired[key]==shared
            paired[key]=shared
            with np.load(p/"motion.npz") as generated:
                np.testing.assert_array_equal(generated["hint_joints"],joints)
                np.testing.assert_allclose(generated["hint_xyz"],path[s][:,joints],rtol=1e-6,atol=1e-7)
                raw=generated["positions_y_up"]
                assert digest(p/"motion.npz")==record["absolute"]["sha256"]
                error=np.linalg.norm(raw[:,joints]-path[s][:,joints],axis=2)
                foot=np.isin(joints,[7+s,10+s])
                rows.append(dict(source=record["path"],seed=key[0],batch_index=key[1],strength=strength,
                                 first_stance_marker_peak_cm=100*error[0,foot].max(),
                                 joint_rms_cm=100*np.sqrt(np.mean(error**2)),peak_cm=100*error.max()))
    assert len(rows)==48 and len(paired)==24
    out=dict(guide_controls=controls,guide_sha256=lineage["guides_sha256"],counts=counts,rows=rows)
    (folder/"generation-check.json").write_text(json.dumps(out,indent=2)+"\n")
