"""Run the synthetic wave tracker on paired front-over-oblique RGB video."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'observer/single_view'))
from triangulate import reconstruct
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'motiongpt'))
from run_standing_suite import wave_crossings

views=('front','oblique')

def features(clip):
    raw=subprocess.check_output(['ffmpeg','-threads','1','-v','error','-i',str(clip),'-vf','scale=64:128:flags=area',
                                 '-f','rawvideo','-pix_fmt','gray','-'])
    return np.frombuffer(raw,np.uint8).reshape(-1,2,4096).astype(np.float32)/255

def distances(x,y):
    return np.maximum(0,(x*x).sum(axis=1)[:,None]+(y*y).sum(axis=1)-2*x@y.T)

def predict(x,model):
    inputs={}
    for i,v in enumerate(views):
        d=distances(x[:,i]-model[v+'_center'],model[v+'_support'])
        pts=(np.exp(-d/model[v+'_bandwidth'])@model[v+'_alpha']+model[v+'_bias']).reshape(len(x),-1,2)
        inputs[v]=pts
    return inputs


def supported_excursions(xyz,pixels,max_missing=0, *, min_excursion_m=0.08, relative_to_elbow=False):
    """Count observed sweeps on a regular capture grid; NaNs denote absent observations."""
    valid=np.isfinite(xyz).all(axis=(1,2))
    for p in pixels.values():
        valid &= np.isfinite(p).all(axis=(1,2))
    indices=np.flatnonzero(valid)
    intervals=[]
    for group in np.split(indices,np.flatnonzero(np.diff(indices)>max_missing+1)+1):
        if not len(group):continue
        arm=xyz[group,2]-xyz[group,0]
        raised=arm[:,2]>0
        for p in pixels.values():
            raised &= p[group,0,1]>p[group,2,1]
        lateral = xyz[group,2,0] - xyz[group,1 if relative_to_elbow else 0,0]
        for start,frames in wave_crossings(lateral,raised,min_excursion_m):
            intervals.append((int(group[start]),group[frames].tolist()))
    return intervals


def arm_relative_events(xyz, pixels, *, relative_to_elbow=False):
    """Measure one tracked dancer using the median reconstructed two-segment arm length."""
    segments = np.linalg.norm(np.diff(xyz, axis=1), axis=2)
    usable = (np.isfinite(segments) & (segments > 0)).all(axis=1)
    for view in pixels.values():
        usable &= np.isfinite(view).all(axis=(1, 2))
    # 8 cm on the baseline 61.5 cm mannequin arm is about 0.13 arm lengths.
    fraction = 0.13
    record = dict(criterion="Right wrist above shoulder in both views and 3D; alternating lateral sweeps along room X.",
                  lateral_origin="right elbow" if relative_to_elbow else "right shoulder",
                  threshold_arm_lengths=fraction, scale_samples=int(usable.sum()),
                  scale_method="Clip median of reconstructed shoulder-elbow plus elbow-wrist lengths")
    if not usable.any():
        return dict(record, status="unmeasurable", arm_length_m=None, threshold_m=None,
                    intervals=[], complete_cycles=None)
    length = float(np.median(segments[usable].sum(axis=1)))
    observed = xyz.copy()
    observed[~usable] = np.nan
    intervals = supported_excursions(observed, pixels, min_excursion_m=fraction * length,
                                     relative_to_elbow=relative_to_elbow)
    events = [dict(first_raised_frame=start, excursion_frames=frames, complete_cycles=len(frames)//2)
              for start, frames in intervals if frames]
    return dict(record, status="measured", arm_length_m=length, threshold_m=fraction * length,
                intervals=events, complete_cycles=sum(event["complete_cycles"] for event in events))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path,help='320 by 640 RGB video, front above oblique')
    parser.add_argument('calibration',type=Path)
    parser.add_argument('output',type=Path,help='NPZ of projected pixels and Blender world coordinates (meters)')
    parser.add_argument('--weights',type=Path,default=Path(__file__).with_name('wave-kernel-four-weights.npz'))
    parser.add_argument('--events',type=Path,help='Also save candidate right-hand wave intervals on this fixed camera rig.')
    parser.add_argument('--wave-scale', choices=('fixed', 'arm-relative', 'forearm-sweep'), default='fixed',
                        help='Use the original 8 cm gate or 13%% of arm length, measured from shoulder (arm-relative) or elbow (forearm-sweep).')
    args=parser.parse_args()
    source=json.loads(args.calibration.read_text())['views']
    cameras={v:{k:source[v][k] for k in ('resolution','projection','world_to_camera')} for v in views}
    with np.load(args.weights) as model:
        pixels=predict(features(args.video),model)
    xyz=reconstruct(pixels,cameras)
    np.savez_compressed(args.output,xyz=xyz,**pixels)
    if args.events:
        if args.wave_scale != 'fixed':
            record = arm_relative_events(xyz, pixels, relative_to_elbow=args.wave_scale == 'forearm-sweep')
        else:
            intervals = supported_excursions(xyz, pixels)
            events = [dict(first_raised_frame=start, excursion_frames=frames, complete_cycles=len(frames)//2)
                      for start, frames in intervals if frames]
            record = dict(criterion="Right wrist above its shoulder in both camera images and in 3D, with alternating 8 cm lateral excursions along calibrated room X.",
                          intervals=events, complete_cycles=sum(e["complete_cycles"] for e in events))
        record.update(video=args.video.name, model=args.weights.name, frame_index_origin=0)
        args.events.write_text(json.dumps(record, indent=2) + '\n')
