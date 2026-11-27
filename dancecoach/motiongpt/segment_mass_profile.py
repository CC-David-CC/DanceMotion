"""Construct a reference adult mass-distribution variant of the Step 66 rig."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "data/mujoco_step66/actuated_model.xml"
OUT = HERE / "standing-set/body-reference"
# MRI study of young adult men; segment masses only, not measured individual inertias.
REFERENCE = "https://pubmed.ncbi.nlm.nih.gov/23514700/"
GROUPS = {"head_neck": ["head","neck"], "trunk": ["pelvis","lumbar","thoracic","chest"]}
for side in ("left","right"):
    for name, parts in (("upper_arm",["shoulder"]), ("forearm",["elbow"]),
                        ("hand",["wrist","palm","fingertip"]), ("thigh",["hip"]),
                        ("shank",["knee"]), ("foot",["ankle","hindfoot","midfoot","forefoot","mtp","toe"])):
        GROUPS[side+"_"+name] = [side+"_"+part for part in parts]


PROFILES = {
    "adult-mri": (REFERENCE,"Young Chinese men, MRI", [8.21,42.28,3.25,1.36,.54,13.50,4.63,1.47]),
    "gymnast": ("https://media.isbweb.org/images/conferences/isb-congresses/2013/poster/ps2-20b.pdf",
                "Five Japanese male gymnasts, ISB 2013 Table 1", [8.50,44.69,3.20,2.02,.70,11.77,4.46,1.25])
}
SEGMENTS = ("head_neck","trunk","upper_arm","forearm","hand","thigh","shank","foot")


def apply_profile(tree, profile, total, *, seed=None, mass_scale=1.):
    link = tree.find("compiler")
    link.attrib.pop("settotalmass", None)
    raw = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding="unicode"))
    url, cohort, values = PROFILES[profile]
    fractions = dict(zip(SEGMENTS, values, strict=True))
    target = {g:fractions[g.removeprefix("left_").removeprefix("right_")] for g in GROUPS}
    pct_sum = sum(target.values())
    base_total = float(total)
    total *= mass_scale
    group_fraction = {g:p/pct_sum for g,p in target.items()}
    if seed is not None:
        # Both sides share a draw. Project perturbations to zero mass change
        # and bound every relative segment-share change by ten percent.
        rng = np.random.default_rng(seed)
        draw = dict(zip(SEGMENTS,rng.uniform(-.1,.1,len(SEGMENTS)),strict=True))
        delta = np.array([draw[g.removeprefix("left_").removeprefix("right_")] for g in target])
        shares = np.array(list(group_fraction.values()))
        delta -= shares @ delta
        delta *= min(1., .1 / max(1e-12,np.abs(delta).max()))
        group_fraction = dict(zip(target,shares*(1+delta),strict=True))
    assigned = set()
    expected = {}
    for group,parts in GROUPS.items():
        ids = [raw.body("body_"+p).id for p in parts]
        assert not assigned.intersection(ids)
        assigned.update(ids)
        desired = total*group_fraction[group]
        ratio = desired/raw.body_mass[ids].sum()
        for part in parts:
            body = tree.find(f".//body[@name='body_{part}']")
            for geom in body.findall("geom"):
                assert "mass" not in geom.attrib
                density = float(geom.get("density",tree.find("default/geom").get("density")))
                geom.set("density",str(density*ratio))
        expected[group] = desired
    assert assigned == set(range(1,raw.nbody))
    compiled = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding="unicode"))
    observed = {g:float(sum(compiled.body("body_"+p).mass.item() for p in parts)) for g,parts in GROUPS.items()}
    np.testing.assert_allclose(list(observed.values()),list(expected.values()),atol=1e-8,rtol=0)
    return dict(profile=profile,source=url,cohort=cohort,total_kg=float(total),
                published_percent=fractions, group_mass_kg=observed, nominal_total_kg=base_total,
                mass_scale=mass_scale, variation_seed=seed, max_relative_share_change=.1 if seed is not None else 0.,
                method="Group density fit after sizing; inertia and within-group COM follow the rig solids.")


def main():
    tree = ET.parse(SOURCE)
    total = float(tree.find("compiler").get("settotalmass"))
    record = apply_profile(tree,"adult-mri",total)
    tree.find("compiler").set("settotalmass",str(total))
    tree.write(OUT/"adult-segment-masses.xml",encoding="utf-8")
    (OUT/"adult-segment-masses.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    main()
