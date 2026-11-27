"""Build an offline frame worksheet from two originals or a previously imported session."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory

from import_session import digest, inspect


def decode_frames(source, directory, media):
    directory.mkdir()
    log=directory/"decode.log"
    with log.open("w") as stream:
        subprocess.run(["ffmpeg","-v","info","-nostats","-copyts","-i",str(source),"-map","0:v:0","-an",
                        "-vf","showinfo,scale=w='min(960,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease",
                        "-fps_mode","passthrough","-q:v","3","-start_number","0",str(directory/"%06d.jpg")],
                       stdout=subprocess.DEVNULL,stderr=stream,check=True)
    lines=log.read_text()
    timebase=Fraction(re.search(r"config in time_base:\s*(\d+/\d+)",lines)[1])
    decoded=re.findall(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)",lines)
    original=Fraction(media["stream"]["time_base"])
    if len(decoded)!=len(media["pts"]) or len(list(directory.glob("*.jpg")))!=len(decoded):
        raise ValueError("Decoded frame count differs from the original recording")
    for i,((index,pts),expected) in enumerate(zip(decoded,media["pts"],strict=True)):
        if int(index)!=i or int(pts)*timebase!=expected*original:
            raise ValueError(f"Decoded frame {i} differs from its presentation timestamp")
    log.unlink()


def prepare(specification, output, session=False, align_url=None, save_review_url=None):
    source_record=specification.read_bytes()
    record=json.loads(source_record)
    if len(record["cameras"])!=2 or len({c["id"] for c in record["cameras"]})!=2:
        raise ValueError("Expected two different camera IDs")
    if len(record["cue_labels"])!=3 or len(set(record["cue_labels"]))!=3:
        raise ValueError("Expected three distinct shared cue names")
    if not session and record["kind"]=="real-pilot" and not (record.get("permission_reference") or "").strip():
        raise ValueError("Identify the recording permission in the specification")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        root=Path(temp)/"worksheet"
        root.mkdir(mode=0o700)
        cameras=[]
        for i,camera in enumerate(record["cameras"]):
            source=(specification.parent/camera["file" if session else "media"]).resolve(strict=True)
            media=inspect(source)
            if session and (media["sha256"]!=camera["sha256"] or media["pts"]!=camera["pts"]):
                raise ValueError("Session media differs from its timing record")
            directory=f"frames-{i+1}"
            decode_frames(source,root/directory,media)
            if digest(source)!=media["sha256"]:
                raise ValueError("Source changed during frame decoding")
            cameras.append(dict(id=camera["id"],sha256=media["sha256"],pts=[str(x) for x in media["pts"]],
                                time_base=media["stream"]["time_base"],directory=directory,view_note=camera.get("view_note")))
        contents=dict(session_id=record["session_id"],kind=record["kind"],cue_labels=record["cue_labels"],cameras=cameras)
        if align_url:
            contents["align_url"]=align_url
        resources=Path(__file__).resolve().parent
        template=(resources/"frame_review.html").read_text()
        for asset in ("frame_review.css","frame_review.js"):
            copyfile(resources/asset,root/asset)
        def write_page(name, annotation=False):
            data=json.dumps(contents,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
            page=template.replace("<!--SESSION_DATA-->",data)
            if annotation:
                page=page.replace("<!--ACTION_REVIEW-->",(resources/"action_review.html").read_text())
                page=page.replace("</html>",'<script src="action_review.js"></script></html>')
            (root/name).write_text(page)
        if session:
            contents["has_replay"]=True
            contents["saved_cues"]=[c["cue_frames"] for c in record["cameras"]]
            contents["cue_reviewer"]=record.get("cue_review",{}).get("reviewer","")
            contents["focus_cue"]=0 if record["timing"]["independent_check_pass"] else 1
            write_page("mark-cues.html")
            contents["timing"]=record["timing"]
            contents["max_skew_ms"]=record["max_skew_ms"]
            contents["has_action_review"]=True
        write_page("index.html")
        if session:
            rubric_file=resources/"action-rubric.json"
            contents.update(subjects=record["subjects"],session_sha256=sha256(source_record).hexdigest(),
                            rubric=json.loads(rubric_file.read_text()),rubric_sha256=digest(rubric_file),annotating=True)
            if save_review_url:
                contents["save_review_url"]=save_review_url
            copyfile(resources/"action_review.js",root/"action_review.js")
            write_page("annotate.html",annotation=True)
        root.rename(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specification",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--session",action="store_true",help="Inspect the accepted exposure pairs in an imported session.json")
    args=parser.parse_args()
    prepare(args.specification,args.output,args.session)
