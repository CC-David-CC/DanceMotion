"""Assemble the paired arm-path inference example and check the archived sample."""
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[2]
site=root/'site/6'
trial=next((root/'motiongpt/standing-set/overhead-transfer/head-relative-0.9').glob('standing-controller-*'))
archive=site/'overhead-arm-path-model.zip'
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp)
    expected=np.load(here/'arm-chain-front.npy')[154:155]
    np.save(tmp/'expected.npy',expected)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('arm-chain.npz','arm_chain.py','localize.py','arm-chain-model.json'):
            z.write(here/name,name)
        for name in ('','-larger','-bank-one','-right-control'):
            report=site/('overhead-arm-path'+name+'.json')
            z.write(report,report.name)
        z.write(tmp/'expected.npy','expected.npy')
        z.write(trial/'blender-views/front/frame-0155.png','sample/frame-0155.png')
        z.writestr('README.md',"""# Arm path observer for a rendered mannequin

Install NumPy and Pillow in Python 3. Extract the archive and run

    python arm_chain.py arm-chain.npz sample > predictions.npy
    python -c "import numpy as np; np.testing.assert_array_equal(np.load('expected.npy'),np.load('predictions.npy'))"

Supply one directory of 320×320 RGB PNGs with sortable frame names per camera. Output axes are frame, detector (independent then connected), joint (head, anatomical left wrist, elbow, shoulder), and top-left-origin pixel coordinate (x, y). Both detectors share a 24-tree regression forest. The connected detector scores candidate arm paths using colors learned from synthetic upper-arm and forearm segments. Training and evaluation use a single colored mannequin on a dark background. The per-camera model always selects a path on a populated foreground. Physical wrist clearance in the accompanying reports also requires synchronized views and calibration.
""")
    with zipfile.ZipFile(archive) as z: z.extractall(tmp)
    with (tmp/'predictions.npy').open('wb') as f:
        subprocess.run([sys.executable,'arm_chain.py','arm-chain.npz','sample'],cwd=tmp,stdout=f,check=True)
    np.testing.assert_array_equal(np.load(tmp/'predictions.npy'),expected)
