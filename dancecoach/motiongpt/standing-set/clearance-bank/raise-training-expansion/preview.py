"""Make a synchronized side-by-side replay at the retained 12.5 Hz capture rate."""
import json
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
for row in json.loads((here/'retracked.json').read_text()):
    if not row['qualified']:
        continue
    folder = here/f"raise-training-{row['seed']}-chest"
    output = folder/'two-views.mp4'
    command = ['ffmpeg','-nostdin','-loglevel','error','-y']
    for view in ('front','orbit'):
        command += ['-framerate','25/2','-i',str(folder/'capture'/view/'%04d.png')]
    subprocess.run(command+['-filter_complex','hstack','-c:v','libx264','-crf','18','-pix_fmt',
                            'yuv420p','-movflags','+faststart',str(output)],check=True)
    stream, = json.loads(subprocess.check_output(['ffprobe','-v','quiet','-show_streams','-of','json',output]))['streams']
    shots = json.loads((folder/'capture/scene.json').read_text())['shots']
    assert int(stream['nb_frames'])*2==len(shots) and stream['avg_frame_rate']=='25/2'
    print(output.name, row['seed'], stream['duration'])
