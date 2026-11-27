"""Evaluate load-triggered swing on a free-root rig and mirrored size-scaled builds."""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

import mujoco as mj
import numpy as np

from authored_balance import author
from score import digest, here, replay, rig


def trial(case):
    stance, scale, folder, screen, center, trial_rig, hips, brake, level, pressure, pitch, landing, bilateral, early = case
    side = ('left', 'right')[stance]
    flags = ['--standing-controller', '--standing-target', str(folder/'motion.npz'),
             '--capture-hz','50','--arm-gravity','--track-weight-shift','--lateral-damping','450',
             '--load-gated-lift',side]
    if center:
        flags.append('--center-over-shoe')
    if hips:
        flags.append('--hip-transfer')
    if early:
        flags.append("--anticipate-landing")
    if bilateral:
        flags.append("--bilateral-landing")
    if landing:
        flags.append("--landing-transfer")
    if pitch:
        flags.append("--swing-pitch")
    if pressure:
        flags.append("--stance-pressure")
    if level:
        flags.append("--level-shoes")
    if brake:
        flags.append('--brake-transfer')
    if trial_rig:
        flags.extend(['--trial-rig',str(trial_rig)])
    if scale != 1:
        flags.extend(['--body-scale',str(scale),'--size-aware-gains'])
    with (folder/f'run-{scale:g}{"-center" if center else ""}{"-flat" if trial_rig else ""}{"-hips" if hips else ""}{"-brake" if brake else ""}{"-level" if level else ""}{"-pressure" if pressure else ""}{"-swing-pitch" if pitch else ""}{"-landing" if landing else ""}{"-bilateral" if bilateral else ""}{"-early" if early else ""}.log' ).open('w') as log:
        subprocess.run([sys.executable,str(here.parents[1]/'track_arms.py'),*flags],
                       stdout=log,stderr=log,check=True)
    build = f'*-body{scale}-*' if scale != 1 else '*-gravity-weight-shift-'
    report, = folder.glob(build + f'gated-{side}' + ('-center' if center else '') + ('-hips' if hips else '') + ('-brake' if brake else '') + ('-early' if early else '') + ('-bilateral' if bilateral else '') + ('-landing' if landing else '') + ('-swing-pitch' if pitch else '') + ('-pressure' if pressure else '') + ('-level' if level else '') + ('-'+trial_rig.stem if trial_rig else '') + '/report.json')
    meta = json.loads(report.read_text())
    assert meta['target_sha256'] == digest(folder/'motion.npz')
    gate = meta['lift_gate']
    xml = report.with_name('actuated_model.xml') if scale != 1 or trial_rig else rig
    model = mj.MjModel.from_xml_path(str(xml))
    knee = int(model.joint('joint_'+('right','left')[stance]+'_knee').qposadr[0])
    with np.load(report.with_name('motion.npz')) as d:
        t = d['time_s']
        loads = d['ground_normal_N_left_right_other']
        command = d['targets_qpos'][:,knee]
        share = loads[:,stance]/np.maximum(loads[:,:2].sum(1),1e-9)
        opened = gate['opened_s']
        if center and opened is None:
            assert np.all(command == 0)
            samples = json.loads(report.with_name('center.json').read_text())
            margins = [r['margin_m'] for r in samples if r['margin_m'] is not None]
            return dict(stance=side,scale=scale,gate=gate,peak_lateral_margin_m=max(margins),
                        ready_samples=sum(r['ready'] for r in samples),physics=replay(report.parent))
        assert opened is not None
        prior = (t>=opened-.49) & (t<opened)
        assert prior.sum()>=24 and min(share[prior])>=.65 and np.all(loads[prior,:2]>0)
        assert np.all(loads[prior,2]==0) and np.max(command[t<opened]) < .01
        assert np.max(command[t>opened]) > .5
        first_impact = t[loads[:,2]>0]
    return dict(stance=side,scale=scale,gate=gate,minimum_preceding_load_share=float(min(share[prior])),
                source_screen=screen, first_nonsole_load_s=float(first_impact[0]) if len(first_impact) else None,
                physics=replay(report.parent))


if __name__ == '__main__':
    early = "--early" in sys.argv
    bilateral = early or "--bilateral" in sys.argv
    landing = bilateral or "--landing" in sys.argv
    pitch = landing or "--swing-pitch" in sys.argv
    pressure = pitch or "--pressure" in sys.argv
    level = pressure or "--level" in sys.argv
    brake = level or "--brake" in sys.argv
    hips = brake or "--hips" in sys.argv
    center = hips or "--center" in sys.argv
    trial_rig = None
    if level or "--flat" in sys.argv:
        from flat_sole_control import build
        trial_rig = build(roll_ankles=level)
        center = True
    cases = []
    for stance in (0,1):
        folder, screen = author(stance, gated=True)
        assert screen['candidate']
        cases.extend((stance, scale, folder, screen, center, trial_rig, hips, brake, level, pressure, pitch, landing, bilateral, early) for scale in (.85,1.,1.15))
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(trial,cases))
    name = ('early-' if early else '') + ('bilateral-' if bilateral else '') + ('landing-' if landing else '') + ('swing-pitch-' if pitch else '') + ('pressure-' if pressure else '') + ('level-' if level else '') + ('flat-' if trial_rig else '') + ('hips-' if hips else '') + ('brake-' if brake else '') + ('center' if center else 'load')
    (here/(name+'-gated-results.json')).write_text(json.dumps(results,indent=2)+'\n')
