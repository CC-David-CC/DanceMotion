"""Compare projections of the registered DART target and actuated joints through saved Blender cameras."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
BUILDS = ("mri-small", "mri-baseline", "mri-large")
VIEWS = (("studio","Fixed"), ("rehearsal","LowDolly"))


def project(world, cv, intrinsics):
    camera = np.einsum("rtcij,tkj->rtcki", cv[..., :3], world) + cv[..., 3][..., None, :]
    pixels = np.einsum("rtcij,rtckj->rtcki", intrinsics, camera)
    if not np.all(pixels[..., 2] > 0):
        raise ValueError("A landmark crosses the camera plane")
    return pixels[..., :2] / pixels[..., 2:]


def camera_designs(folder):
    designs={}
    with np.load(folder/"training.npz") as pack:
        cv,K=pack["cv"],pack["K"]
        center=-np.einsum("rtcij,rtci->rtcj",cv[..., :3],cv[...,3])
        for r,room in enumerate(pack["rooms"].tolist()):
            designs[room]={}
            for c,name in enumerate(pack["cameras"].tolist()):
                positions=center[r,:,c]
                shift=np.linalg.norm(positions-positions[0],axis=1).max()
                forward=cv[r,:,c,2,:3]
                forward=forward/np.linalg.norm(forward,axis=1,keepdims=True)
                turn=np.rad2deg(np.arccos(np.clip(forward@forward[0],-1,1))).max()
                fx,cx=K[r,:,c,0,0],K[r,:,c,0,2]
                fov=np.rad2deg(np.arctan(cx/fx)+np.arctan((384-cx)/fx))
                designs[room][name]=dict(motion="travel" if shift>1e-4 else "pan" if turn>.01 else "fixed",
                    max_displacement_m=float(shift),max_optical_axis_change_deg=float(turn),
                    height_from_floor_m=[float(positions[:,2].min()),float(positions[:,2].max())],
                    horizontal_fov_deg=[float(fov.min()),float(fov.max())])
    return designs


def inspect(folder):
    with np.load(folder/"training.npz") as pack, np.load(folder/"trajectory.npz") as trace:
        cv, intrinsics = pack["cv"], pack["K"]
        np.testing.assert_array_equal(trace["time_s"], pack["time_s"])
        np.testing.assert_array_equal(trace["actual"], pack["xyz"])
        actual = project(trace["actual"], cv, intrinsics)
        target = project(trace["generated"], cv, intrinsics)
        np.testing.assert_allclose(actual, 6*pack["joints_rgb_px"], atol=.001, rtol=0)
        rooms, cameras, joints = [pack[name].tolist() for name in ("rooms","cameras","joint_names")]
        times = trace["time_s"]
    inside = np.all((actual>=0)&(actual<[384,288])&(target>=0)&(target<[384,288]),axis=-1)
    errors = np.linalg.norm(actual-target,axis=-1)
    r,t,c,j = np.unravel_index(np.where(inside, errors, -1.).argmax(), errors.shape)
    # Hash the camera transforms on their unrounded clock, in the same axis order for each take.
    calibration = hashlib.sha256()
    for array in (times, cv, intrinsics):
        calibration.update(array.tobytes())
    wrists = [joints.index(side+"_wrist") for side in ("left","right")]
    wrist_errors = errors[..., wrists][inside[..., wrists]]
    info = dict(calibration_sha256=calibration.hexdigest(),images=int(np.prod(errors.shape[:3])),
                projections=int(errors.size),both_centers_in_image=int(inside.sum()),
                median_px=float(np.median(errors[inside])),p95_px=float(np.quantile(errors[inside],.95)),
                max_px=float(errors[r,t,c,j]),worst=dict(room=rooms[r],camera=cameras[c],joint=joints[j],time_s=float(times[t])),
                wrist_centers_in_image=int(wrist_errors.size),max_wrist_px=float(wrist_errors.max()))
    targets=[]; measured=[]
    for room,name in VIEWS:
        index=(rooms.index(room),slice(None),cameras.index(name))
        targets.append(target[index][:,wrists])
        measured.append(actual[index][:,wrists])
    return info,times,np.array(targets),np.array(measured)


def render(action, folders, data, output):
    titles = {"stand":"Stand in place","raise-left":"Raise left arm","raise-right":"Raise right arm",
              "open-arms":"Open both arms","right-wave":"Wave the right hand twice"}
    font=ImageFont.truetype("DejaVuSans.ttf",18)
    note=ImageFont.truetype("DejaVuSans.ttf",15)
    times=data[0][1]
    width,height=1152,684
    tmp=output.with_suffix(".partial.mp4")
    command=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}","-r","50","-i","-",
             "-an","-c:v","libx264","-threads","4","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
        for tick,time_s in enumerate(times):
            frame=Image.new("RGB",(width,height),"#162025")
            draw=ImageDraw.Draw(frame)
            draw.text((10,5),f"{titles[action]}    {time_s:05.2f} s",font=font)
            draw.text((445,6),"Both wrists     Orange ring = DART target     Cyan dot = MuJoCo",font=note)
            for col,(folder,(_,clock,target,actual)) in enumerate(zip(folders,data,strict=True)):
                assert clock[tick]==time_s
                x=384*col
                draw.text((x+10,34),BUILDS[col].removeprefix("mri-").capitalize()+" adult rig",font=font)
                for row,(room,camera) in enumerate(VIEWS):
                    y=61+310*row
                    with Image.open(folder/room/"50hz"/camera/f"{tick:04d}.png") as view:
                        assert view.size==(384,288)
                        panel=view.convert("RGB")
                    overlay=ImageDraw.Draw(panel)
                    for u,v in target[row,tick]:
                        overlay.ellipse((u-4,v-4,u+4,v+4),outline="#ffba45",width=2)
                    for u,v in actual[row,tick]:
                        overlay.ellipse((u-1.5,v-1.5,u+1.5,v+1.5),fill="#54eeff")
                    frame.paste(panel,(x,y))
                    draw.text((x+8,y+289),room.capitalize()+" · "+camera,font=note)
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("ffmpeg could not encode the comparison")
    tmp.replace(output)


def run(matrix, output, video):
    records=json.loads(matrix.read_text())["actions"]
    output.mkdir(parents=True,exist_ok=True)
    scores={}
    hashes=set()
    replays={}
    designs=None
    for action,builds in records.items():
        folders=[(HERE/builds[b]["inventory"]).parent for b in BUILDS]
        if designs is None:
            designs=camera_designs(folders[0])
        data=[inspect(folder) for folder in folders]
        scores[action]=dict(zip(BUILDS,(d[0] for d in data),strict=True))
        hashes.update(d[0]["calibration_sha256"] for d in data)
        if video:
            movie=output/(action+".mp4")
            render(action,folders,data,movie)
            probe=subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
                "-show_entries","stream=nb_read_frames,avg_frame_rate,width,height","-of","json",str(movie)])
            stream,=json.loads(probe)["streams"]
            assert int(stream["nb_read_frames"])==len(data[0][1]) and stream["avg_frame_rate"]=="50/1"
            assert (stream["width"],stream["height"])==(1152,684)
            replays[action]=dict(file=movie.name,sha256=hashlib.sha256(movie.read_bytes()).hexdigest(),**stream)
    if len(hashes)!=1:
        raise ValueError("Intrinsics, extrinsics or capture clock differ between performances")
    (output/"projection-check.json").write_text(json.dumps(dict(
        method="Euclidean pixel separation between rig-registered generator targets and simulated landmarks at 50 Hz in 384 x 288 imagery. In-frame joint centers may be occluded.",
        shared_camera_clock_and_calibration_sha256=hashes.pop(), camera_designs=designs, actions=scores),indent=2)+"\n")
    if video:
        (output/"replays.json").write_text(json.dumps(dict(views=VIEWS,rig_order=BUILDS,actions=replays),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--video",action="store_true",help="Run on the render host with full-resolution images")
    args=parser.parse_args()
    run(args.matrix,args.output,args.video)
