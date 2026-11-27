"""Package CPU inference with one reproducible RGB input and expected pixel results."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[2]
trial=next((root/'motiongpt/standing-set/overhead-transfer/head-relative-0.9').glob('standing-controller-*'))
index=154
source=trial/'blender-views/front'/f'frame-{index+1:04}.png'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--elbow',action='store_true')
elbow=parser.parse_args().elbow
model='elbow-rotated' if elbow else 'local-patches'
archive=root/'site/6'/('overhead-elbow-model.zip' if elbow else 'overhead-local-model.zip')
reports=['overhead-local-patches.json','overhead-local-patches-larger.json']
if elbow:
    reports=['overhead-elbow-detector'+suffix+'.json' for suffix in ('','-larger','-bank-one')]
instructions="""# Head and left wrist on the Blender mannequin

Use Python 3 with NumPy and Pillow. From the extracted directory run

    python localize.py local-patches.npz sample > prediction.npy
    python -c "import numpy as np; np.testing.assert_array_equal(np.load('prediction.npy'), np.load('expected.npy')); print(np.load('prediction.npy'))"

Provide a directory of 320×320 RGB PNGs with sortable frame names. Output is an array of pixel coordinates shaped (frames, 2, 2). Joint order is head joint then anatomical left wrist. Coordinate order is horizontal then vertical from the top left. Each center lies on a 2-pixel sampling grid. This observer assumes a single rendered figure on a black background. It emits its highest-scoring foreground location for each joint. It has no trained abstention or identity tracking. RGB inference uses only local image patches. Stereo height evaluation separately requires synchronized cameras and calibration.

The model metadata identifies the training sources, weights digest and patch sampling. The two evaluation files describe the same overhead source on two simulated builds. Check false negatives and false positives before interpreting a wrist-height estimate.
"""
if elbow:
    instructions=instructions.replace('local-patches.npz',model+'.npz').replace('The two evaluation files describe the same overhead source on two simulated builds.', 'The three evaluations cover an overhead source on two simulated builds and a different archived left raise on the smaller build.')
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp)
    expected=np.load(here/(model+'-front.npy'))[index:index+1]
    np.save(tmp/'expected.npy',expected)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in ('localize.py',model+'.npz',model+'-model.json' if elbow else 'local-model.json'):
            z.write(here/name,name)
        for name in reports:
            z.write(root/'site/6'/name,name)
        z.write(source,'sample/frame-0155.png')
        z.write(tmp/'expected.npy','expected.npy')
        z.writestr('README.md',instructions)
    with zipfile.ZipFile(archive) as z:
        z.extractall(tmp)
    with (tmp/'prediction.npy').open('wb') as f:
        subprocess.run([sys.executable,'localize.py',model+'.npz','sample'],cwd=tmp,stdout=f,check=True)
    np.testing.assert_array_equal(np.load(tmp/'prediction.npy'),expected)
