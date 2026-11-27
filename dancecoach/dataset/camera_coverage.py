"""Write a deterministic design bank, plus measured coverage of a captured stereo clip."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def design(count, seed):
    rng = np.random.default_rng(seed)
    def sample(low, high):
        return low + (high-low)*(rng.permutation(count)+rng.random(count))/count
    columns = dict(ceiling_height_m=sample(2.6,6), floor_clearance_fraction=sample(.08,.94),
                   room_width_m=sample(12,22), room_length_m=sample(12,22),
                   azimuth_deg=sample(-180,180), horizontal_radius_m=sample(1.5,5),
                   horizontal_fov_deg=sample(35,105), target_height_m=sample(.6,1.7),
                   sensor_width_mm=sample(4,36), exposure_ms=sample(1,18),
                   read_noise_std_8bit=sample(0,8), rolling_shutter_readout_ms=sample(0,16))
    profiles = rng.permutation(count) % 3
    for i in range(count):
        row = {k:float(v[i]) for k,v in columns.items()}
        z = row.pop('floor_clearance_fraction')*row['ceiling_height_m']
        radius = row['horizontal_radius_m']
        angle = np.radians(row['azimuth_deg'])
        row.update(id=f'cam-{i:04}',status='planned',floor_z_m=0,ceiling_clearance_m=row['ceiling_height_m']-z,
                   camera_height_m=z,initial_camera_xyz_m=[radius*np.cos(angle),radius*np.sin(angle),z],
                   initial_target_xyz_m=[0,0,row['target_height_m']],
                   initial_target_distance_m=np.hypot(radius,z-row['target_height_m']),
                   focal_length_mm=row['sensor_width_mm']/(2*np.tan(np.radians(row['horizontal_fov_deg']/2))),
                   resolution_px=[[640,480],[1280,720],[1920,1080]][profiles[i]],
                   capture_hz=50,path=['stationary','orbit'][i%2],
                   orbit_amplitude_deg=(0 if i%2==0 else 30),orbit_period_s=31)
        yield row


def measure(trial, video):
    cameras = json.loads((trial/'orbit/cameras.json').read_text())
    data = np.load(trial/'motion.npz')
    pelvis = data['positions_y_up'][:,0,[0,2,1]].copy()
    pelvis[:,1] *= -1
    times = data['time_s']
    probe = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,bit_rate','-of','json',str(video)]))['streams'][0]
    assert int(probe['nb_frames']) == len(times)
    result = dict(video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(), stream=probe,
        coordinate_frame='Blender world, Z up, meters', floor_z_m=0, floor_source='MuJoCo stage reference',
        ceiling_z_m=None, ceiling_status='No ceiling modeled in this capture', target='simulated dancer pelvis',
        sensor_quality='Workbench synthetic render; physical sensor noise, exposure and readout uncharacterized', views={})
    for name,c in cameras.items():
        samples=c.get('samples')
        view=np.array([s['world_to_camera'] for s in samples]) if samples else np.broadcast_to(c['world_to_camera'],(len(times),4,4))
        center=np.linalg.inv(view)[:,:3,3]
        if samples:
            assert np.allclose([s['video_s'] for s in samples],times-times[0])
        proj=np.array(c['projection'])
        assert np.allclose(proj[:2,2],0)  # symmetric perspective in this fixture
        result['views'][name]=dict(resolution_px=c['resolution'],
            fov_xy_deg=np.degrees(2*np.arctan(1/np.diag(proj)[:2])).tolist(),
            columns=['video_s','simulation_s','camera_x_m','camera_y_m','camera_z_m','floor_clearance_m','pelvis_distance_m'],
            samples=np.column_stack((times-times[0],times,center,center[:,2],np.linalg.norm(center-pelvis,axis=1))).tolist())
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--count',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=731)
    parser.add_argument('--trial',type=Path)
    parser.add_argument('--video',type=Path)
    args=parser.parse_args()
    if bool(args.trial)!=bool(args.video) or args.count<1:
        parser.error('Supply both trial and video for measurement, and a positive bank size.')
    if args.trial:
        args.output.write_text(json.dumps(measure(args.trial,args.video))+'\n')
    else:
        args.output.write_text(''.join(json.dumps(r)+'\n' for r in design(args.count,args.seed)))
