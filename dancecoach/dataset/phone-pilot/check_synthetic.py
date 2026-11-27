"""Exercise the phone intake on offset 50 and 25 fps recordings from the paired Blender room."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from import_session import alignment, digest, ingest


HERE=Path(__file__).resolve().parent
GROUP=HERE.parent/"coverage-v1/balance-pilot/dart-groups/wave-raise"


def verify_movie(file, expected):
    command=["ffmpeg","-v","error","-i",str(file),"-vsync","0","-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
    worst=0.
    with subprocess.Popen(command,stdout=subprocess.PIPE) as proc:
        for target in expected:
            pixels=np.frombuffer(proc.stdout.read(384*288*3),dtype=np.uint8).reshape(288,384,3)
            small=Image.fromarray(pixels).resize((64,48),Image.Resampling.BOX)
            worst=max(worst,float(np.abs(np.asarray(small).astype(float)-target).mean()))
        assert proc.stdout.read(1)==b"" and proc.wait()==0
    if worst>=4:
        raise AssertionError(f"{file.name}: encoded frames disagree with the native exposures ({worst})")
    return worst


def main(inputs):
    folder=HERE/"synthetic-wave-raise"
    spec=dict(kind="synthetic-rehearsal",session_id="synthetic-wave-raise",subjects=["dancer_001","dancer_002"],max_skew_ms=12,
              cue_labels=["Blender exposure 25","Blender exposure 255","Blender exposure 495"],
              cameras=[dict(id="front",media=str((inputs/"front.mp4").resolve()),cue_frames=[25,255,495]),
                       dict(id="side",media=str((inputs/"side.mp4").resolve()),cue_frames=[5,120,240])])
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"input.json"
        path.write_text(json.dumps(spec))
        if not folder.exists():
            ingest(path,folder)
    record=json.loads((folder/"session.json").read_text())
    timing=record["timing"]
    cameras=record["cameras"]
    assert [len(c["pts"]) for c in cameras]==[511,248] and record["subjects"]==spec["subjects"]
    assert timing["independent_check_pass"] and abs(timing["independent_check_error_s"]) < 1e-10
    worst=[]
    with np.load(GROUP/"training.npz") as pack:
        cams=pack["cameras"].tolist()
        rgb=pack["rgb"][pack["rooms"].tolist().index("studio")]
        for cam,item,expected in zip(cameras,spec["cameras"],[rgb[:,cams.index("Fixed")],rgb[15::2,cams.index("Side")]],strict=True):
            file=folder/cam["file"]
            assert digest(file)==cam["sha256"]==digest(Path(item["media"]))
            worst.append(verify_movie(file,expected))
    for sample in timing["samples"]:
        frame=sample["primary_frame"]
        expected=(frame-15)//2 if frame%2 else None
        assert sample["other_frame"]==expected
    assert len(timing["samples"])==471 and timing["paired_ticks"]==236
    misaligned=alignment(cameras,[[25,255,495],[5,122,240]],.012)
    assert not misaligned["independent_check_pass"] and misaligned["paired_ticks"]==0
    result=dict(session_id=record["session_id"],origin=record["kind"],native_instants=511,second_camera_native_start_tick=15,
                independent_cue_error_s=timing["independent_check_error_s"],frames_per_camera=[len(c["pts"]) for c in cameras],
                paired_ticks=timing["paired_ticks"],unpaired_primary_ticks=len(timing["samples"])-timing["paired_ticks"],
                bad_check_cue_error_s=misaligned["independent_check_error_s"],bad_check_pairs=misaligned["paired_ticks"],
                max_per_frame_mean_rgb_error_8bit=worst)
    (folder/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoded_sources",type=Path)
    main(parser.parse_args().encoded_sources)
