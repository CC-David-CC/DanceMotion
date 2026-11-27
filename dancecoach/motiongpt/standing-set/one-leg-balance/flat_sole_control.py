"""Make an engineering shoe control with flat contact patches at the original sole height."""
import xml.etree.ElementTree as ET

import numpy as np

from score import here, rig


def build(roll_ankles=False):
    tree = ET.parse(rig)
    for mesh in tree.findall('asset/mesh'):
        if not mesh.get('name').startswith('sole_'):
            continue
        vertices = np.fromstring(mesh.get('vertex'), sep=' ').reshape(-1,3)
        bottom = vertices[:,2].min()
        vertices[vertices[:,2] <= bottom+.010,2] = bottom
        mesh.set('vertex',' '.join(map(str,vertices.ravel())))
    out = here/'flat-sole-control.xml'
    if roll_ankles:
        # Engineering limits for a controlled rig comparison.
        for side in ('left','right'):
            ankle = tree.find(f".//body[@name='body_{side}_ankle']")
            pitch = ankle.find('joint')
            roll = ET.Element('joint', dict(pitch.attrib))
            roll.set('name',f'joint_{side}_roll_ankle')
            roll.set('axis','0 1 0')
            roll.set('range','-.35 .35')
            ankle.insert(list(ankle).index(pitch)+1,roll)
            motors = tree.find('actuator')
            motor = ET.SubElement(motors,'general',dict(motors.find(f"general[@name='torque_{side}_ankle_0']").attrib))
            motor.set('name',f'torque_{side}_roll_ankle_0')
            motor.set('joint',roll.get('name'))
            motor.set('forcerange','-45 45')
        out = here/'flat-roll-ankles.xml'
    tree.write(out)
    return out


if __name__ == '__main__':
    build()
