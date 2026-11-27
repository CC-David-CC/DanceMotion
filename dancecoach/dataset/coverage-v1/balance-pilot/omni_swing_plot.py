"""Plot absolute and hip-relative knee error on a shared clock for the two baseline takes."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np

from omni_alignment import HERE,MOTION
from omni_swing_comparison import BASE
from world_reference import SLOTS,reference,sample

folder=HERE/"omni-trunk-physics"
comparisons=json.loads((folder/"swing-comparison.json").read_text())
cases=[r for r in comparisons if r["build"]=="mri-baseline"]
manifest=json.loads((folder/f"timing-{BASE}.json").read_text())
fig,panels=plt.subplots(2,2,figsize=(11,6.2),sharex=True,layout="constrained")
for col,c in enumerate(cases):
    src=HERE/c["source"]
    before,=[r for r in manifest if r["source"]==c["source"]]
    event,=next(iter(before["runs"].values()))["source_foot"]["spans_s"]
    leg=int(c["stance"]=="left")
    for variant,ink,label in [("height","#936522","Lift-height controller"),("direction","#087481","Thigh and shin tracking")]:
        run=c["runs"][variant]
        trial=MOTION/run["trial"]
        model=mj.MjModel.from_xml_path(str(trial/"actuated_model.xml"))
        t,path=reference(model,np.load(src/"motion.npz")["positions_y_up"],20)
        with np.load(trial/"motion.npz") as a:
            ticks=a["time_s"]
            actual=a["positions_y_up"][:,SLOTS][...,[0,2,1]]*[1,-1,1]
        delta=actual-sample(t,path,ticks)
        for ax,vec in zip(panels[:,col],[delta[:,4+leg],delta[:,4+leg]-delta[:,1+leg]]):
            ax.plot(ticks,100*np.linalg.norm(vec,axis=1),lw=1.8,label=label,color=ink)
    for ax in panels[:,col]:
        ax.axvspan(*event,color="#009688",alpha=.08)
        ax.axvline(c["runs"]["direction"]["gate_s"],ls="--",color="#515862",lw=1.25)
        ax.set_xlim(0,t[-1])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y",alpha=.22)
        ax.spines[["right","top"]].set_visible(False)
    panels[0,col].set_title(c["stance"].capitalize()+"-foot balance")
    panels[1,col].set_xlabel("Source time (s)")
panels[0,0].set_ylabel("Swing knee in the room\n3D error (cm)")
panels[1,0].set_ylabel("Swing knee relative to hip\n3D error (cm)")
panels[0,0].legend(loc="upper right",fontsize=8)
fig.suptitle("Knee tracking on the baseline rig\nShading shows the requested lift. The dashed line marks release by the support controller.",fontsize=13)
fig.savefig(folder/"swing-knee-tracking.png",dpi=150)
