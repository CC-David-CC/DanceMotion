"""Attach solver contact evidence to the chest-relative open-arms movie interval."""
import json
import math
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent


def add_clearance(catalog):
    phrase = next(e for e in catalog['events'] if e['id']=='arm-reference-basics-open-arms')
    trials = json.loads((root/'standing-set/open-arms-sole-clearance.json').read_text())
    for trial in trials:
        if trial['damping'] != 675:
            continue
        small = trial['build']=='longer thighs'
        dancer, panel = ('smaller','top left') if small else ('taller','top right')
        gaps = trial['intervals']
        with np.load(root/trial['history']) as archive:
            load = archive['floor_normal_N'][:,:2]
            distance_mm = archive['sole_floor_distance_m']*1000
            per_foot = {side:dict(zero_load_steps=int((load[:,i]==0).sum()),
                                  max_signed_floor_gap_mm=float(distance_mm[:,i].max()))
                        for i,side in enumerate(('left','right'))}
        event_id = 'chest-open-arms-sole-'+dancer
        catalog['events'] = [e for e in catalog['events'] if e['id'] != event_id]
        # Movie frame zero displays the first integrated sample at 0.020 s.
        first = max(0, math.floor(gaps[0]['start_s']*50)-1) if gaps else 0
        catalog['events'].append(dict(id=event_id,session=f'Open arms · {dancer} dancer · sole contact and shoe clearance',
            label=f'{dancer.capitalize()} dancer opening both arms · shoe contact in the {panel} panel',
            video=phrase['video'],start_s=round(phrase['start_s']+first/50,2),end_s=phrase['end_s'],
            dancer=dancer, panel=panel,**({} if small else {'per_foot_entire_phrase':per_foot}),controller='chest-relative, lateral damping 675',
            evidence='MuJoCo sole meshes and floor loads at 1 ms. Replay shows surrounding poses at 50 Hz.',
            open_arms_clock='Seconds since start of open arms',
            unloaded_intervals_s=[[g['start_s'],g['end_s']] for g in gaps],
            both_soles_geometrically_clear_steps=sum(g['positive_clearance_both_feet_steps'] for g in gaps),
            unloaded_step_count=sum(round((g['end_s']-g['start_s'])*1000) for g in gaps),
            max_closer_shoe_gap_during_unloaded_steps_mm=max((g['max_closer_sole_clearance_mm'] for g in gaps), default=None),
            interpretation=('Both collision soles physically cleared the floor on four separate 1 ms simulation steps. This tiny separation is below the resolution of the replay.'
                            if small else 'The right shoe supported the dancer throughout. The left shoe cleared the floor briefly for one unloaded step. Both feet were never unloaded together.')))


if __name__=='__main__':
    path=root.parent/'site/6/events.json'
    catalog=json.loads(path.read_text())
    add_clearance(catalog)
    path.write_text(json.dumps(catalog,indent=2)+'\n')
