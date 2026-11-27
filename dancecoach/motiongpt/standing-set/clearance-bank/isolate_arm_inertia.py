"""Cross arm geometry and local inertial properties with fixed controller gains."""
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from raise_labels import BANK, contact_events

base = 'standing-controller-50hz-d450-world-arms2x'
raises = BANK.parent/'held-out-raises'
paths = {'standard': BANK.parents[3]/'data/mujoco_step66/actuated_model.xml',
         'long': raises/'raise-left'/(base+'-body1.0-arm1.05-radius1.0')/'actuated_model.xml'}
models = {key:mujoco.MjModel.from_xml_path(str(path)) for key,path in paths.items()}
dest = BANK/'arm-inertia'
dest.mkdir(exist_ok=True)


def vector(x):
    return ' '.join(str(float(v)) for v in x)


def write_rig(geometry, inertia):
    tree = ET.parse(paths[geometry])
    compiler = tree.find('compiler')
    compiler.attrib.pop('settotalmass',None)
    compiler.set('inertiafromgeom','false')
    donor = models[inertia]
    for body in tree.iter('body'):
        link = donor.body(body.get('name'))
        mass = link.mass.item()
        if mass:
            ET.SubElement(body,'inertial',mass=str(mass),pos=vector(link.ipos),
                          quat=vector(link.iquat),diaginertia=vector(link.inertia))
    path = dest/f'{geometry}-geometry-{inertia}-inertia.xml'
    tree.write(path,encoding='utf-8')
    actual = mujoco.MjModel.from_xml_path(str(path))
    for field in ('body_mass','body_inertia','body_ipos','body_iquat'):
        mask = donor.body_mass>0 if field in ('body_ipos','body_iquat') else slice(None)
        np.testing.assert_allclose(getattr(actual,field)[mask],getattr(donor,field)[mask],atol=1e-12)
    for field in ('body_pos','geom_pos','geom_size','actuator_forcerange','actuator_biasprm'):
        np.testing.assert_allclose(getattr(actual,field),getattr(models[geometry],field),atol=1e-12)
    return path


rigs = {pair:write_rig(*pair) for pair in itertools.product(paths,repeat=2)}
def run(case):
    side,(geometry,inertia) = case
    source = raises/f'raise-{side}'/'motion.npz'
    xml = rigs[geometry,inertia]
    out = source.parent/(base+'-'+xml.stem)
    out.mkdir(exist_ok=True)
    with (out/'run.log').open('w') as log:
        subprocess.run([sys.executable,BANK.parents[1]/'track_arms.py','--standing-controller',
                        '--standing-skill',f'raise-{side}','--standing-target',source,
                        '--world-arm-targets','--stiffer-arms','--capture-hz','50',
                        '--lateral-damping','450','--trial-rig',xml],stdout=log,stderr=subprocess.STDOUT,check=True)
    report = json.loads((out/'report.json').read_text())
    with np.load(out/'motion.npz') as data:
        contact = contact_events(data)
    return dict(side=side,geometry=geometry,inertia=inertia,**contact,
                max_toe_excursion_m=report['peak_toe_horizontal_displacement_from_first_sample_m'],
                min_root_height_m=report['root_height_min_m'],trajectory=str((out/'motion.npz').relative_to(raises)))

with ThreadPoolExecutor(3) as pool:
    rows=list(pool.map(run,itertools.product(('left','right'),rigs)))
(dest/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
for row in rows:
    print(row['side'],row['geometry'],row['inertia'],row['first_nonsole_load_above_1_N'],row['max_toe_excursion_m'])
