from pathlib import Path
import hashlib,json,sys
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from pair import torsos,root,associate

def read(path):
    return json.loads(path.read_text())

def streams():
    variants={}
    for name,folder in [('previous',here.parent),('detector_vitpose',here),('reference_box_diagnostic',here/'reference-box')]:
        result=read(folder/'predictions.json')
        assert result['manifest_sha256']==hashlib.sha256((folder/'boxes.json').read_bytes()).hexdigest()
        if name=='previous':
            weights=result['model_hashes']
        else:
            assert weights==result['model_hashes']
        variants[name]={(r['case'],r['tick'],r['view']):torsos(r) for r in result['rows']}
    variants['native']={(r['case'],r['tick'],r['view']):torsos(dict(poses=[p for p in r['people'] if p['score']>=.8]))
                        for r in read(here/'native.json')['rows']}
    return variants

if __name__=='__main__':
    proposals=streams()
    out=[]
    for case,source in [('travel','travel/inputs.json'),('orbit','crossing/dense-inputs.json')]:
        shots={(r['tick'],r['view']):r for r in read(root/source)}
        for tick in range(101):
            names=['front','orbit']
            cams=[np.array(shots[tick,v]['K'])@np.array(shots[tick,v]['extrinsic'])[:3] for v in names]
            row=dict(case=case,tick=tick)
            for method,poses in proposals.items():
                row[method]=associate(*(poses[case,tick,v] for v in names),cams)
            out.append(row)
    (here/'pairs.json').write_text(json.dumps(out)+'\n')
