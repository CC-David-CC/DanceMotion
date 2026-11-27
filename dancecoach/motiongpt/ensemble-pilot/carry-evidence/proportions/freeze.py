"""Project the permitted inputs to a temporary read-only sandbox for each inference."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

here=Path(__file__).resolve().parent
root=here.parents[1]
for case,shots,tracks in [('travel','travel/inputs.json','travel/fixed.json'),
                          ('orbit','crossing/dense-inputs.json','crossing/fixed-view/dense-decisions.json')]:
    views=[dict(tick=r['tick'],poses=r['poses']) for r in json.loads((root/shots).read_text()) if r['view']=='front']
    anchors={}
    for r in sorted(json.loads((root/tracks).read_text()),key=lambda r:r['tick']):
        if r['state']=='stereo':
            anchors.setdefault(r['track'],{k:r[k] for k in ('tick','front','track')})
    with TemporaryDirectory() as work:
        folder=Path(work)
        for key,value in [('views',views),('anchors',list(anchors.values()))]:
            (folder/key).write_text(json.dumps(value))
        cmd=['bwrap','--unshare-all','--die-with-parent','--clearenv','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib',
             '--symlink','usr/lib64','/lib64','--dev','/dev','--proc','/proc','--ro-bind',work,'/inputs',
             '--ro-bind',str(here/'observe.py'),'/observe.py','--ro-bind',str(here/'protocol.json'),'/rule.json',
             '/usr/bin/python3','/observe.py','/inputs/views','/inputs/anchors','/rule.json']
        output=subprocess.check_output(cmd)
    (here/(case+'-predictions.json')).write_bytes(output)
