"""Build both evidence views directly from the checked captures and score files."""
import json
import shutil
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
scene=root/'transfer-scenes/physical-six'
site=root.parents[1]/'site/6/ensemble-views/transfer'
summary=[]
for rig,folder in [('Changed','blender-shared'),('Earlier layout','blender-original')]:
    out=site if rig=='Changed' else site/'original'
    report=json.loads((scene/folder/'report.json').read_text())
    samples=[]
    for shot in report['shots']:
        key=shot['view']
        with np.load(scene/folder/f'{key}.npz') as labels:
            i,=np.flatnonzero(labels['ticks']==shot['tick'])
            wrists=labels['uv_px'][i,:,20:22].tolist()
        dest=out/'physical-six'/shot['path']
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(scene/folder/shot['path'],dest)
        samples.append(dict(view=key,tick=shot['tick'],time=shot['time_s'],path=shot['path'],wrists=wrists))
    (out/'samples.json').write_text(json.dumps(samples,separators=(',',':'))+'\n')
    for name,part in [('Frozen observer',''),('Swap wrists','swap-'),('Arm-sweep weights','arm-fit-'),('Small-step weights','step-fit-'),('RGB wrist model','rgb-heatmap-'),('Shuffled crops','shuffled-heatmap-'),('Actuated training','physical-rgb-heatmap-'),('Actuated training, shuffled','physical-shuffled-heatmap-')]:
        path=out/f'shared-{part}rgb-grid-pose-scores.json'
        data=json.loads(path.read_text())
        result=data['wrist_fusion']
        summary.append(dict(rig=rig,model=name,accurate=data['by_size']['6'].get('localized_wrists',0),
                            reconstructed=result['finite_positive_depth'],median_cm=round(100*result['median_error_m'],1),
                            url=str(path.relative_to(site))))
(site/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
