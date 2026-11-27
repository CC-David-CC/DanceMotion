#!/usr/bin/env python3
"""View the recorded Step 35 dynamics trace. Replay only; no mj_step or file saves."""
import argparse
import bisect
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
from bootstrap import load_bridge


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',default='.')
    parser.add_argument('--output-name',default='mujoco_step35')
    parser.add_argument('--speed',type=float,default=.25)
    args=parser.parse_args()
    root=Path(args.project).resolve()
    bridge,_=load_bridge(root)
    require=bridge.require
    require(math.isfinite(args.speed) and 0 < args.speed <= 2, 'Replay speed must be positive and at most 2')
    require(args.output_name and all(c.isalnum() or c in '_.-' for c in args.output_name) and
            args.output_name not in ('.','..'),'Unsafe output name')
    out=bridge.project_path(root,'data/'+args.output_name)
    report=bridge.strict_json((out/'report.json').read_bytes())
    require(report.get('status')=='MUJOCO_GROUND_PROBE_VERIFIED','No successful dynamics receipt')
    xml_path=bridge.project_path(root,str((out/'physics_model.xml').relative_to(root)))
    raw=xml_path.read_bytes()
    require(bridge.digest(raw)==report['model_sha256'],'Physical model changed since simulation')
    trial=next(x for x in report['unpowered_drops'] if x['label']=='drop_1000hz')
    require(trial['trace_file']=='drop_1000hz.jsonl','Unexpected trace filename')
    trace_path=bridge.project_path(root,str((out/trial['trace_file']).relative_to(root)))
    raw_trace=trace_path.read_bytes()
    require(bridge.digest(raw_trace)==trial['trace_sha256'],'Trace hash mismatch')
    records=[bridge.strict_json(line) for line in raw_trace.splitlines() if line.strip()]
    import mujoco
    import mujoco.viewer
    require(mujoco.__version__==bridge.MUJOCO_VERSION and mujoco.mj_versionString()==bridge.MUJOCO_VERSION,
            'Use the accepted MuJoCo version')
    model=mujoco.MjModel.from_xml_string(raw.decode())
    data=mujoco.MjData(model)
    times=[x['time_seconds'] for x in records]
    require(len(records)==trial['simulation_steps']+1 and times[0]==0 and
            all(a<b for a,b in zip(times,times[1:])),'Invalid replay clock/coverage')
    for record in records:
        require(len(record['qpos'])==model.nq and len(record['qvel'])==model.nv and
                all(math.isfinite(x) for x in record['qpos']+record['qvel']),'Invalid replay state')
    print('STEP35_REPLAY_READY: recorded unpowered drop, quarter speed by default; close window to finish.',flush=True)
    print('Mechanical collision proxy, not Blender appearance. Replay only, not a standing controller.',flush=True)
    with mujoco.viewer.launch_passive(model,data) as viewer:
        viewer.cam.lookat[:]=[0,0,.95]
        viewer.cam.distance=3.5
        viewer.cam.azimuth=135
        viewer.cam.elevation=-15
        start=time.monotonic()
        cycle=times[-1]/args.speed+1.
        while viewer.is_running():
            elapsed=(time.monotonic()-start)%cycle
            target=min(times[-1],max(0.,(elapsed-.5)*args.speed))
            index=max(0,bisect.bisect_right(times,target)-1)
            record=records[index]
            with viewer.lock():
                data.qpos[:]=record['qpos']
                data.qvel[:]=record['qvel']
                data.time=record['time_seconds']
                mujoco.mj_forward(model,data)
            viewer.sync()
            time.sleep(1/60)


if __name__=='__main__':
    main()
