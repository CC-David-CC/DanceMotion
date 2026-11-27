"""Keep original phone media and align its presentation frames using three shared visual cues."""
import argparse
from bisect import bisect_left
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def digest(path):
    h=sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect(path):
    command=["ffprobe","-v","error","-select_streams","v:0","-show_frames","-show_streams",
             "-show_entries","stream=codec_name,time_base,width,height:frame=best_effort_timestamp","-of","json",str(path)]
    probe=json.loads(subprocess.check_output(command))
    stream,=probe["streams"]
    pts=[int(f["best_effort_timestamp"]) for f in probe["frames"]]
    if len(pts)<3 or any(a>=b for a,b in zip(pts,pts[1:])):
        raise ValueError(f"Expected strictly increasing video presentation timestamps for {path.name}")
    return dict(stream=stream,pts=pts,sha256=digest(path),bytes=path.stat().st_size)


def alignment(media, marks, tolerance_s):
    seconds=[]
    for m,indices in zip(media,marks,strict=True):
        pts=m["pts"]
        if len(indices)!=3 or any(type(i) is not int for i in indices) or not 0<=indices[0]<indices[1]<indices[2]<len(pts):
            raise ValueError("Each camera needs start, independent check and end cue frame indices in order")
        base=Fraction(m["stream"]["time_base"])
        seconds.append([float((t-pts[0])*base) for t in pts])
    a,b=seconds
    (a0,am,a1),(b0,bm,b1)=marks
    scale=(a[a1]-a[a0])/(b[b1]-b[b0])
    offset=a[a0]-scale*b[b0]
    other=[scale*t+offset for t in b]
    residual=other[bm]-a[am]
    check_pass=abs(residual)<=tolerance_s+1e-10
    samples=[]
    for i in range(a0,a1+1):
        j=bisect_left(other,a[i],b0,b1+1)
        candidates={min(j,b1),max(b0,j-1)}
        j=min(candidates,key=lambda k:(abs(other[k]-a[i]),k))
        skew=other[j]-a[i]
        samples.append(dict(primary_frame=i,time_s=a[i],other_frame=j if check_pass and abs(skew)<=tolerance_s+1e-10 else None,
                            nearest_frame=j,nearest_skew_s=skew))
    return dict(primary_clock="Seconds since the first presented frame of camera 1",
                other_clock_scale=scale,other_clock_offset_s=offset,independent_check_error_s=residual,
                independent_check_pass=check_pass,
                paired_ticks=sum(r["other_frame"] is not None for r in samples),samples=samples)


def apply_cue_marks(spec, marks):
    if marks.get("format")!="dancecoach-cue-marks-v1" or marks.get("session_id")!=spec["session_id"] or marks.get("cue_labels")!=spec["cue_labels"]:
        raise ValueError("Cue marks belong to a different session or cue list")
    reviewer=marks.get("reviewer")
    if not isinstance(reviewer,str) or not reviewer.strip():
        raise ValueError("Cue marks need the reviewer's alias")
    cameras=marks.get("cameras",[])
    if [c["id"] for c in cameras]!=[c["id"] for c in spec["cameras"]]:
        raise ValueError("Cue camera IDs differ from the specification")
    for camera,mark in zip(spec["cameras"],cameras,strict=True):
        camera["cue_frames"]=mark["cue_frames"]
    return reviewer.strip()


def ingest(specification, output, marks_file=None):
    spec=json.loads(specification.read_text())
    if spec["kind"] not in ("synthetic-rehearsal","real-pilot") or not spec["session_id"]:
        raise ValueError("Declare a session ID and its origin")
    permission=spec.get("permission_reference")
    if spec["kind"]=="real-pilot" and not (isinstance(permission,str) and permission.strip()):
        raise ValueError("Identify the recording permission for this session")
    if len(spec["cameras"])!=2 or len({c["id"] for c in spec["cameras"]})!=2 or any(not c['id'] for c in spec['cameras']):
        raise ValueError("Expected two distinct camera IDs")
    if len(spec["cue_labels"])!=3 or len(set(spec["cue_labels"]))!=3:
        raise ValueError("Identify the three shared cues")
    subjects=spec.get("subjects",[])
    if not isinstance(subjects,list) or any(not isinstance(s,str) or not s.strip() for s in subjects) or len(set(subjects))!=len(subjects):
        raise ValueError("Subject IDs must be distinct nonempty strings")
    tolerance=float(spec["max_skew_ms"])/1000
    if not math.isfinite(tolerance) or tolerance<=0:
        raise ValueError("Declare the maximum accepted timing discrepancy")
    if marks_file is not None:
        marks_bytes=marks_file.read_bytes()
        marks=json.loads(marks_bytes)
        reviewer=apply_cue_marks(spec,marks)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        bundle=Path(tmp)/"session"
        bundle.mkdir(mode=0o700)
        media=[]
        for number,camera in enumerate(spec["cameras"],1):
            source=(specification.parent/camera["media"]).resolve(strict=True)
            kept=bundle/f"camera-{number}{source.suffix}"
            shutil.copyfile(source,kept)
            item=inspect(kept)
            if item["sha256"]!=digest(source):
                raise ValueError("Source media changed during intake")
            if marks_file is not None:
                mark=marks["cameras"][number-1]
                if item["sha256"]!=mark.get("sha256") or item["stream"]["time_base"]!=mark.get("time_base"):
                    raise ValueError("Marked video or video time base differs from the retained original")
                frames=camera["cue_frames"]
                if len(frames)!=3 or any(type(i) is not int or not 0<=i<len(item["pts"]) for i in frames):
                    raise ValueError("Cue index outside the marked video")
                if mark.get("cue_pts")!=[str(item["pts"][i]) for i in frames]:
                    raise ValueError("Cue timestamps differ from the decoded original")
            media.append(dict(**item,id=camera["id"],file=kept.name,cue_frames=camera["cue_frames"],
                              view_note=camera.get("view_note")))
        if media[0]["sha256"]==media[1]["sha256"]:
            raise ValueError("A pair requires two separate recordings")
        timing=alignment(media,[c["cue_frames"] for c in media],tolerance)
        record=dict(version=1,kind=spec["kind"],session_id=spec["session_id"],subjects=subjects,permission_reference=permission,
                    cue_labels=spec["cue_labels"],max_skew_ms=spec["max_skew_ms"],cameras=media,timing=timing)
        if marks_file is not None:
            (bundle/"cue-marks.json").write_bytes(marks_bytes)
            record["cue_review"]=dict(reviewer=reviewer,file="cue-marks.json",sha256=sha256(marks_bytes).hexdigest())
        (bundle/"session.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
        bundle.rename(output)
    return timing


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specification",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--marks",type=Path,help="Use the cue worksheet's exported marks")
    args=parser.parse_args()
    timing=ingest(args.specification,args.output,args.marks)
    print(timing["paired_ticks"],"paired frames; independent cue residual",timing["independent_check_error_s"],"s")
