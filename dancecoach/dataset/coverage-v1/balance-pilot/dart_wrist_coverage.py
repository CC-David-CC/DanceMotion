"""Measure how often camera subsets see a surface weighted to the intended forearm and hand."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE=Path(__file__).resolve().parent
SUBSETS={"front":("Fixed",), "front_side":("Fixed","Side"), "four":("Fixed","Moving","Side","RearDiagonal")}
BONE_LABELS={"Skeleton_neck_joint_1":"neck","Skeleton_neck_joint_2":"head",
             "Skeleton_torso_joint_1":"pelvis","Skeleton_torso_joint_2":"lower torso","torso_joint_3":"chest",
             "Skeleton_arm_joint_L__4_":"left upper arm","Skeleton_arm_joint_L__3_":"left forearm",
             "Skeleton_arm_joint_L__2_":"left hand","Skeleton_arm_joint_R":"right upper arm",
             "Skeleton_arm_joint_R__2_":"right forearm","Skeleton_arm_joint_R__3_":"right hand"}
for prefix,side in (("L","left"),("R","right")):
    for suffix,segment in ((1,"thigh"),(2,"lower leg"),(3,"foot"),(5,"toes")):
        BONE_LABELS[f"leg_joint_{prefix}_{suffix}"]=side+" "+segment


def check(folder):
    by_view={}
    example=None
    with np.load(folder/"training.npz") as packed:
        xyz=packed["xyz"]
        names=packed["joint_names"].tolist()
        wrist=[names.index(n+"_wrist") for n in ("left","right")]
        shoulder=[names.index(n+"_shoulder") for n in ("left","right")]
        high=xyz[:,wrist,2]>xyz[:,shoulder,2]
        cameras=packed["cameras"].tolist()
        rooms=packed["rooms"].tolist()
    for room in rooms:
        with np.load(folder/room/"wrist-surfaces.npz") as surface:
            local=surface["local_weight"]
            classes=surface["first_surface_class"]
            weights=surface["skin_weights"]
            bones=surface["bones"]
            hit_dancer=surface["face_index"]>=0
            np.testing.assert_array_equal(hit_dancer,classes==2)
            np.testing.assert_array_equal(np.isfinite(local),hit_dancer)
            np.testing.assert_allclose(weights[hit_dancer].sum(axis=-1),1.,atol=1e-6)
            eligible=local>=.5
            all_views=np.arange(len(cameras))
            by_view[room]={}
            for key,indices in {**{k:[cameras.index(c) for c in names] for k,names in SUBSETS.items()},"eight":all_views}.items():
                counts=eligible[:,indices].sum(axis=1)
                by_view[room][key]=dict(wrist_times=int(counts.size),at_least_one=int((counts>=1).sum()),
                    at_least_two=int((counts>=2).sum()),above_shoulder=int(high.sum()),
                    above_shoulder_at_least_one=int((high&(counts>=1)).sum()),above_shoulder_at_least_two=int((high&(counts>=2)).sum()))
            # A simultaneous fixed camera pair with contrasting first surfaces, preferentially on a raised wrist.
            front,side=cameras.index("Fixed"),cameras.index("Side")
            for hidden,clear in ((front,side),(side,front)):
                contrast=(local[:,hidden]<.05)&(local[:,clear]>.95)
                for j in (0,1):
                    candidates=np.where(contrast[:,j])[0]
                    if not len(candidates):
                        continue
                    dominant=np.argmax(weights[candidates,hidden,j],axis=-1)
                    trunk=np.array(["torso" in n or "neck" in n for n in bones])[dominant]
                    # Choose a named body region between the camera and wrist as an illustrative case.
                    score=2*high[candidates,j].astype(int)+trunk.astype(int)
                    best=int(np.argmax(score))
                    t=int(candidates[best])
                    if example is None or int(score[best])>example["selection_score"]:
                        example=dict(selection_score=int(score[best]),room=room,tick=t,time_s=float(surface["time_s"][t]),
                            wrist=surface["joints"].tolist()[j], cameras=[cameras[hidden],cameras[clear]],
                            local_weight=local[t,[hidden,clear],j].astype(float).tolist(),
                            dominant_bones=bones[np.argmax(weights[t,[hidden,clear],j],axis=-1)].tolist())
    return by_view,example


def image(folder,example,dest):
    tick=example["tick"]
    font=ImageFont.truetype("DejaVuSans.ttf",17)
    small=ImageFont.truetype("DejaVuSans.ttf",14)
    canvas=Image.new("RGB",(768,394),"#162025")
    draw=ImageDraw.Draw(canvas)
    draw.text((8,6),example["action"].replace("-"," ").capitalize()+" · "+example["build"].removeprefix("mri-")+
              " rig · "+example["wrist"].replace("_"," ")+" · "+f'{example["time_s"]:.2f} s',font=font)
    with np.load(folder/"training.npz") as data:
        xy=6*data["joints_rgb_px"][data["rooms"].tolist().index(example["room"]),tick,:,
                                   data["joint_names"].tolist().index(example["wrist"])]
        for i,cam in enumerate(example["cameras"]):
            x=i*384
            with Image.open(folder/example["room"]/"50hz"/cam/f"{tick:04d}.png") as photo:
                panel=photo.convert("RGB")
            u,v=xy[data["cameras"].tolist().index(cam)]
            mark=ImageDraw.Draw(panel)
            mark.ellipse((u-7,v-7,u+7,v+7),outline="#ffee57",width=2)
            canvas.paste(panel,(x,36))
            draw.text((x+8,328),cam+" · "+example["room"],font=font)
            draw.text((x+8,354),f'Forearm + hand skin weight {example["local_weight"][i]:.0%}',font=small)
            draw.text((x+8,373),"Largest influence · "+BONE_LABELS[example["dominant_bones"][i]],font=small)
    canvas.save(dest)


def run(matrix,output,preview):
    records=json.loads(matrix.read_text())["actions"]
    data={}
    totals={}
    best=None
    for act,builds in records.items():
        data[act]={}
        for build,row in builds.items():
            folder=(HERE/row["inventory"]).parent
            subsets,example=check(folder)
            data[act][build]=subsets
            for rooms in subsets.values():
                for name,values in rooms.items():
                    total=totals.setdefault(name,{k:0 for k in values})
                    for key,val in values.items():
                        total[key]+=val
            if example and (best is None or example["selection_score"]>best["selection_score"]):
                best=dict(**example,inventory=row["inventory"],action=act,build=build)
    output.mkdir(parents=True,exist_ok=True)
    (output/"wrist-coverage.json").write_text(json.dumps(dict(
        definition="A local surface has at least 50% combined skinning weight from the intended forearm and hand. Counts use both wrists at every camera time in each room.",
        subsets={**SUBSETS,"eight":"all cameras"},total=totals,example=best,actions=data),indent=2)+"\n")
    if preview and best:
        image((HERE/best["inventory"]).parent,best,output/"wrist-camera-pair.png")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--preview",action="store_true",help="Use the native PNGs on the render host")
    args=parser.parse_args()
    run(args.matrix,args.output,args.preview)
