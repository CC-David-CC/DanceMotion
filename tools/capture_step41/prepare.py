"""Bind the declared 25-sample plan to verified input; render nothing."""
import argparse
from pathlib import Path
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    args=p.parse_args();root=Path(args.project).expanduser().resolve()
    sys.path.insert(0,str(root/'tools/capture_step40'))
    import capture_core as core
    relative='tools/capture_step41/schedule.json'
    request=core.strict_json(core.safe_path(root,relative).read_bytes())
    core.require(request['source_frames']==list(range(301,401,4)) and request['presentation_fps']==25,
                 'This bounded Step 41 run is exactly 25 samples at 25 fps')
    b=core.bind_inputs(root,'data/physics_step39_inspection_report.json',schedule_file=relative)
    m=core.dataset_header(b,'capture_step41')
    print('STEP41_SEQUENCE_PLAN_VERIFIED',flush=True)
    print('25 samples x 4 cameras = 100 images; 800 world joint positions; 3200 projections.',flush=True)
    print('Source frames: 301,305,...,397; nominal source instants 3.00..3.96 s.',flush=True)
    print('1.00 s presentation including the last 0.04 s frame hold; no interpolated state.',flush=True)
    core.require(m['capture_schedule']['image_count']==100,'Unexpected workload')
    # Compute labels now so selection/calibration errors stop before any rendering.
    for f in m['frames']:
        for cam in m['cameras'].values():
            for person in core.expected_image_people(f,cam):
                core.require(all(j['in_image'] and j['within_clip'] for j in person['joints'].values()),'Unframed joint')
    core.recheck_inputs(root,b['input_sha256'])
if __name__=='__main__':main()
