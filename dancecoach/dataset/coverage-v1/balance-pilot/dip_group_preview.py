"""Show a lifted ankle in two synchronized camera views with both dancers' measured shoe loads."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def preview(folder):
    sources=json.loads((folder/'sources.json').read_text())
    poses=[json.loads((folder/s['capture_directory']/'motion-check.json').read_text())['physics'] for s in sources]
    holds=np.array([p['upright_clear_hold_s'] for p in poses])
    with np.load(folder/'training.npz') as pack, np.load(folder/'camera-intervals.npz') as signals:
        names,rooms,cams,ids=[pack[k].tolist() for k in ('joint_names','rooms','cameras','subjects')]
        np.testing.assert_array_equal(ids,signals['subjects'])
        times=pack['time_s']
        np.testing.assert_array_equal(times[1:],signals['time_end_s'])
        loads=signals['shoe_mean_normal_force_N']
        span=(times>=holds[:,0].max())&(times<holds[:,1].min())
        if not span.any():
            raise ValueError('The source holds do not overlap')
        choices=[]
        for person,src in enumerate(sources):
            ankle={'right-stance':'left_ankle','left-stance':'right_ankle'}[Path(src['source']).parent.name]
            joint=names.index(ankle)
            for room in range(len(rooms)):
                labels=pack['first_surface_class'][room][:,:,person,joint]
                for c in range(len(cams)):
                    for d in range(len(cams)):
                        if c!=d:
                            both=span&(labels[:,c]==3)&(labels[:,d]==2)
                            choices.append((int(both.sum()),person,joint,room,c,d))
        count,person,joint,room,c,d=max(choices,key=lambda x:x[0])
        labels=pack['first_surface_class'][room][:,[c,d],person,joint]
        best_views=[cams[c],cams[d]]
    with np.load(folder/rooms[room]/'observations.npz') as obs:
        coords=obs['uv_px'][:,[c,d],person,joint]
    font=ImageFont.load_default(size=16)
    descriptions=['outside view','clear ray','same dancer first','other dancer first','room first']
    colors=['#aaa','#8bd6ce','#8bd6ce','#ff9a55','#d7bc82']
    video=folder/'opposite-balances.mp4'
    with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','768x382','-framerate','50',
                           '-i','-','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',video],
                          stdin=subprocess.PIPE) as encoder:
        for tick,now in enumerate(times):
            image=Image.new('RGB',(768,382),'#152024')
            draw=ImageDraw.Draw(image)
            draw.text((8,4),f"{ids[person]}   {names[joint].replace('_',' ')}   ·   {rooms[room]}   ·   {now:.2f} s",font=font)
            for view,name in enumerate(best_views):
                x=384*view
                with Image.open(folder/rooms[room]/'rgb'/name/f'{tick:04d}.png') as raw:
                    image.paste(raw,(x,29))
                label=labels[tick,view]
                if label:
                    u,v=coords[tick,view]+[x,29]
                    draw.ellipse((u-5,v-5,u+5,v+5),outline=colors[label],width=2)
                draw.text((x+8,322),f'{name}   ·   {descriptions[label]}',font=font)
            for i,subject in enumerate(ids):
                loads_label='initial pose' if tick==0 else '   '.join(f'{s} {v:.0f} N' for s,v in zip(('L','R'),loads[tick-1,i]))
                draw.text((384*i+8,354),f'{subject}   {loads_label}',font=font)
            encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Failed to encode group replay')
    record=dict(subject=ids[person],joint=names[joint],room=rooms[room],cameras=best_views,
                simultaneous_hold_s=[holds[:,0].max(),holds[:,1].min()],overlap_exposures=int(span.sum()),
                overlap_other_then_same_dancer_views=count,frames=len(times),media=video.name)
    (folder/'preview.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    preview(p.parse_args().folder)
