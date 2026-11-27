#!/usr/bin/env python3
"""Export and replay a checked, kinematic MuJoCo motion reference.

The skeletal model has free roots and ball joints. Its positive inertias are
illustrative placeholders, collisions are disabled, and it has no actuators.
Nothing in this export asserts dynamic feasibility or measured foot contact.

All inputs use meters, seconds, a Z-up world, and parent-relative rotations.
neutral_joints describes global rest positions with identity rest joint axes.
Every exported frame is checked with MuJoCo forward kinematics before saving.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


POSITION_TOLERANCE_M = 1e-5
PLACEHOLDER_MASS_KG = 0.01
PLACEHOLDER_INERTIA_KG_M2 = 0.0001


def _numbers(values) -> str:
    return " ".join(format(float(x), ".17g") for x in np.asarray(values).reshape(-1))


def _array(value, shape, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != tuple(shape) or not np.isfinite(result).all():
        raise ValueError(f"{name}: expected finite array {tuple(shape)}, got {result.shape}")
    return result


def _inputs(scene, skeleton, motion):
    names = list(skeleton["names"])
    if not names or any(not isinstance(x, str) or not x for x in names):
        raise ValueError("Skeleton joint names must be nonempty strings")
    if len(set(names)) != len(names):
        raise ValueError("Skeleton joint names must be unique")
    count = len(names)
    root = int(skeleton["root_idx"])
    if not 0 <= root < count:
        raise ValueError("Invalid skeleton root_idx")
    raw_parents = list(skeleton["parents"])
    if len(raw_parents) != count:
        raise ValueError("parents and names have different lengths")
    parents = [-1 if p is None else int(p) for p in raw_parents]
    if parents[root] not in (-1, root):
        raise ValueError("Declared root must have parent -1, None, or itself")
    parents[root] = -1
    children = [[] for _ in names]
    for joint, parent in enumerate(parents):
        if joint == root:
            continue
        if parent < 0 or parent >= count or parent == joint:
            raise ValueError(f"Invalid parent for joint {names[joint]}")
        children[parent].append(joint)
    order = []
    visiting = set()

    def visit(joint):
        if joint in visiting:
            raise ValueError("Skeleton has a cycle")
        visiting.add(joint)
        order.append(joint)
        for child in children[joint]:
            visit(child)

    visit(root)
    if len(order) != count:
        raise ValueError("Skeleton is disconnected or contains a non-root cycle")

    instances = list(scene["instances"])
    if not instances:
        raise ValueError("Scene must contain at least one instance")
    person_ids = [x["person_id"] for x in instances]
    if any(not isinstance(x, str) or not x for x in person_ids):
        raise ValueError("person_id values must be nonempty strings")
    if len(set(person_ids)) != len(person_ids):
        raise ValueError("person_id values must be unique within a scene")
    stamps = np.asarray(motion["timestamps_s"], dtype=np.float64)
    if stamps.ndim != 1 or len(stamps) == 0 or not np.isfinite(stamps).all():
        raise ValueError("timestamps_s must be a nonempty finite vector")
    if len(stamps) > 1 and not np.all(np.diff(stamps) > 0):
        raise ValueError("timestamps_s must be strictly increasing")
    fps = float(scene["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("scene.fps must be positive and finite")

    frames, people = len(stamps), len(instances)
    neutral = _array(skeleton["neutral_joints"], (count, 3), "neutral_joints")
    positions = _array(motion["joint_positions_world"], (frames, people, count, 3),
                       "joint_positions_world")
    rotations = _array(motion["local_rot_mats"], (frames, people, count, 3, 3),
                       "local_rot_mats")
    roots = _array(motion["root_positions"], (frames, people, 3), "root_positions")
    root_error = np.linalg.norm(positions[:, :, root] - roots, axis=-1).max()
    if root_error > POSITION_TOLERANCE_M:
        raise ValueError(f"root_positions disagree with root joint positions: {root_error:.9g} m")
    gram = np.swapaxes(rotations, -1, -2) @ rotations
    if np.max(np.abs(gram - np.eye(3))) > 2e-4 or np.min(np.linalg.det(rotations)) < 0.9998:
        raise ValueError("local_rot_mats must contain proper orthonormal rotation matrices")
    contacts = np.asarray(motion.get("foot_contacts", np.empty((frames, people, 0))))
    if (contacts.ndim != 3 or contacts.shape[:2] != (frames, people)
            or not np.issubdtype(contacts.dtype, np.number)
            and not np.issubdtype(contacts.dtype, np.bool_)):
        raise ValueError("foot_contacts must have numeric shape [T, N, F]")
    if not np.isfinite(contacts).all():
        raise ValueError("foot_contacts must be finite")
    contact_names = scene.get("foot_contact_names", [])
    if (not isinstance(contact_names, (list, tuple))
            or any(not isinstance(name, str) or not name for name in contact_names)
            or len(set(contact_names)) != len(contact_names)):
        raise ValueError("scene.foot_contact_names must contain distinct nonempty channel names")
    if len(contact_names) != contacts.shape[-1]:
        raise ValueError(
            f"scene.foot_contact_names has {len(contact_names)} names for "
            f"{contacts.shape[-1]} foot_contacts channels; explicit source channel names are required")
    return names, parents, root, children, instances, stamps, neutral, positions, rotations, roots, contacts


def _model_xml(scene, skeleton, validated):
    names, parents, root, children, instances, _, neutral, positions, _, roots, _ = validated
    model = ET.Element("mujoco", model="DanceMotion_kinematic_reference")
    model.append(ET.Comment(
        " KINEMATIC REFERENCE ONLY: inertias are placeholders, collisions are disabled, "
        "and no physical feasibility or support-force result is implied. "))
    ET.SubElement(model, "compiler", angle="radian", autolimits="true")
    ET.SubElement(model, "option", gravity="0 0 0", timestep="0.002")
    custom = ET.SubElement(model, "custom")
    ET.SubElement(custom, "text", name="reference_kind", data="kinematic_only_no_dynamics_validation")
    ET.SubElement(custom, "text", name="inertias", data="positive_illustrative_placeholders")
    ET.SubElement(custom, "numeric", name="source_fps", data=_numbers([scene["fps"]]))
    lo = positions.reshape(-1, 3).min(axis=0)
    hi = positions.reshape(-1, 3).max(axis=0)
    ET.SubElement(model, "statistic", center=_numbers((lo + hi) / 2),
                  extent=_numbers([max(float(np.linalg.norm(hi - lo)) / 2, 1.0)]))
    world = ET.SubElement(model, "worldbody")
    geometry_by_body = [[] for _ in names]
    for geom in skeleton.get("geometry", []):
        body = int(geom["body_index"])
        if not 0 <= body < len(names):
            raise ValueError(f"Geometry has invalid body_index: {body}")
        geometry_by_body[body].append(geom)

    for person, instance in enumerate(instances):
        rgba = np.asarray(instance.get("color", [0.35, 0.6, 0.9, 1.0]), dtype=np.float64)
        if rgba.shape == (3,):
            rgba = np.r_[rgba, 1.0]
        if rgba.shape != (4,) or not np.isfinite(rgba).all() or (rgba < 0).any() or (rgba > 1).any():
            raise ValueError(f"Invalid color for {instance['person_id']}")

        def add_body(joint, parent_element):
            offset = roots[0, person] if joint == root else neutral[joint] - neutral[parents[joint]]
            body = ET.SubElement(parent_element, "body", name=f"p{person:04d}_b{joint:04d}",
                                 pos=_numbers(offset))
            ET.SubElement(body, "inertial", pos="0 0 0", mass=str(PLACEHOLDER_MASS_KG),
                          diaginertia=_numbers([PLACEHOLDER_INERTIA_KG_M2] * 3))
            tag = "freejoint" if joint == root else "joint"
            attributes = {"name": f"p{person:04d}_j{joint:04d}"}
            if tag == "joint":
                attributes.update(type="ball", limited="false", damping="0", armature="0")
            ET.SubElement(body, tag, **attributes)
            ET.SubElement(body, "site", name=f"p{person:04d}_s{joint:04d}",
                          pos="0 0 0", size="0.001", rgba="0 0 0 0", group="5")
            for index, geom in enumerate(geometry_by_body[joint]):
                kind = geom["type"]
                if kind not in ("capsule", "sphere"):
                    raise ValueError(f"Unsupported shared proxy geometry type: {kind}")
                size = np.asarray(geom["size"], dtype=np.float64).reshape(-1)
                if len(size) == 0 or not np.isfinite(size).all() or (size <= 0).any():
                    raise ValueError("Proxy geometry size must be positive and finite")
                attr = dict(name=f"p{person:04d}_g{joint:04d}_{index:04d}", type=kind,
                            size=_numbers(size), rgba=_numbers(rgba), contype="0", conaffinity="0")
                if "fromto" in geom:
                    if kind != "capsule":
                        raise ValueError("fromto is supported only for capsule proxies")
                    ends = _array(geom["fromto"], (6,), "geometry.fromto")
                    if np.linalg.norm(ends[3:] - ends[:3]) <= 1e-12:
                        raise ValueError("Capsule fromto endpoints must be distinct")
                    attr["fromto"] = _numbers(ends)
                else:
                    if kind == "capsule" and len(size) < 2:
                        raise ValueError("Capsule without fromto requires radius and half-length")
                    attr["pos"] = _numbers(_array(geom.get("pos", [0, 0, 0]), (3,), "geometry.pos"))
                ET.SubElement(body, "geom", **attr)
            for child in children[joint]:
                add_body(child, body)

        add_body(root, world)
    ET.indent(model, space="  ")
    return ET.tostring(model, encoding="unicode") + "\n"


def _mapping(model, names, root, instances):
    groups = []
    site_ids = np.empty((len(instances), len(names)), dtype=np.int32)
    for person, instance in enumerate(instances):
        joints = []
        for joint, name in enumerate(names):
            joint_name = f"p{person:04d}_j{joint:04d}"
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"p{person:04d}_b{joint:04d}")
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"p{person:04d}_s{joint:04d}")
            if min(jid, bid, sid) < 0:
                raise RuntimeError("Compiled MuJoCo model lost an expected joint/body/site")
            site_ids[person, joint] = sid
            is_root = joint == root
            joints.append(dict(index=joint, name=name, mujoco_joint_name=joint_name,
                               body_id=bid, joint_id=jid, site_id=sid,
                               joint_type="free" if is_root else "ball",
                               qpos_address=int(model.jnt_qposadr[jid]), qpos_width=7 if is_root else 4,
                               dof_address=int(model.jnt_dofadr[jid]), dof_width=6 if is_root else 3))
        groups.append(dict(person_id=instance["person_id"], instance_index=person, joints=joints))
    return groups, site_ids


def _references(model, rotations, roots, stamps, groups):
    frames = len(stamps)
    qpos = np.zeros((frames, model.nq), dtype=np.float64)
    for group in groups:
        person = group["instance_index"]
        for joint in group["joints"]:
            index, address = joint["index"], joint["qpos_address"]
            if joint["joint_type"] == "free":
                qpos[:, address:address + 3] = roots[:, person]
                address += 3
            previous = None
            for frame in range(frames):
                quat = np.empty(4, dtype=np.float64)
                mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rotations[frame, person, index]).reshape(9))
                quat /= np.linalg.norm(quat)
                if previous is not None and np.dot(previous, quat) < 0:
                    quat *= -1
                qpos[frame, address:address + 4] = quat
                previous = quat
    qvel = np.zeros((frames, model.nv), dtype=np.float64)
    for frame in range(frames - 1):
        mujoco.mj_differentiatePos(model, qvel[frame], float(stamps[frame + 1] - stamps[frame]),
                                 qpos[frame], qpos[frame + 1])
    if frames > 1:
        qvel[-1] = qvel[-2]
    return qpos, qvel


def check_reference_velocity(model, qpos, qvel, stamps):
    """Integrate each saved velocity over its actual interval and compare on the joint manifold."""
    if stamps.ndim != 1 or not len(stamps) or qpos.shape != (len(stamps), model.nq) or qvel.shape != (len(stamps), model.nv):
        raise ValueError("Invalid reference state dimensions")
    if not all(np.isfinite(x).all() for x in (stamps, qpos, qvel)) or np.any(np.diff(stamps) <= 0):
        raise ValueError("Reference contains invalid state values or sample times")
    endpoint = qvel[-2] if len(stamps)>1 else np.zeros(model.nv)
    if not np.array_equal(qvel[-1], endpoint):
        raise ValueError("Reference velocity violates its final-sample convention")
    maximum = 0.
    residual = np.empty(model.nv)
    for i, dt in enumerate(np.diff(stamps)):
        predicted = qpos[i].copy()
        mujoco.mj_integratePos(model, predicted, qvel[i], dt)
        # A unit time step returns the translation / rotation displacement.
        mujoco.mj_differentiatePos(model, residual, 1., predicted, qpos[i+1])
        error = float(np.max(np.abs(residual)))
        if not np.isfinite(error) or error > 1e-8:
            raise ValueError(f"Integrated reference velocity misses state {i+1}: {error}")
        maximum = max(maximum, error)
    return dict(intervals_checked=len(stamps)-1, max_abs_dof_displacement=maximum,
                tolerance=1e-8, units="meters for root translation, radians for rotation",
                endpoint_checked=True)


def _check_fk(model, qpos, stamps, expected, site_ids):
    data = mujoco.MjData(model)
    maximum = 0.0
    worst = None
    for frame in range(len(stamps)):
        data.qpos[:] = qpos[frame]
        data.qvel[:] = 0
        data.time = float(stamps[frame])
        mujoco.mj_forward(model, data)
        errors = np.linalg.norm(data.site_xpos[site_ids] - expected[frame], axis=-1)
        if not np.isfinite(errors).all():
            raise RuntimeError(f"Nonfinite MuJoCo forward-kinematics result at frame {frame}")
        person, joint = np.unravel_index(np.argmax(errors), errors.shape)
        error = float(errors[person, joint])
        if error > maximum:
            maximum = error
            worst = dict(frame=frame, timestamp_s=float(stamps[frame]),
                         instance_index=int(person), joint_index=int(joint))
        if error > POSITION_TOLERANCE_M:
            raise ValueError(f"MuJoCo FK mismatch at frame={frame}, person={person}, joint={joint}: "
                             f"{error:.9g} m exceeds {POSITION_TOLERANCE_M:g} m. "
                             "Check rest offsets, coordinate conversion, and local rotation semantics.")
    return dict(passed=True, frames_checked=len(stamps), joint_samples_checked=int(np.prod(expected.shape[:-1])),
                max_position_error_m=maximum, tolerance_m=POSITION_TOLERANCE_M, worst_sample=worst)


def export_scene(scene: dict, skeleton: dict, motion: dict, outdir: Path) -> dict:
    """Save model.xml and reference.npz only after every frame passes native FK."""
    valid = _inputs(scene, skeleton, motion)
    names, parents, root, _, instances, stamps, neutral, positions, rotations, roots, contacts = valid
    xml = _model_xml(scene, skeleton, valid)
    model = mujoco.MjModel.from_xml_string(xml)
    groups, site_ids = _mapping(model, names, root, instances)
    qpos, qvel = _references(model, rotations, roots, stamps, groups)
    velocity_check = check_reference_velocity(model, qpos, qvel, stamps)
    check = _check_fk(model, qpos, stamps, positions, site_ids)
    metadata = dict(
        schema="dancemotion.mujoco_kinematic_reference.v1", mujoco_version=mujoco.__version__,
        kind="kinematic_reference", dynamics_validated=False, collisions_enabled=False,
        inertias="illustrative_placeholders", placeholder_mass_kg=PLACEHOLDER_MASS_KG,
        placeholder_diagonal_inertia_kg_m2=[PLACEHOLDER_INERTIA_KG_M2] * 3,
        frame="Z-up, +X-forward; meters; seconds", quaternion_order="wxyz",
        rest_joint_axes="identity; child offsets are differences of global neutral joint positions",
        fps=float(scene["fps"]), timestamps="authoritative sample times; source_fps is descriptive",
        qvel_method=("mj_differentiatePos forward interval at each sample; last sample repeats "
                     "the final interval as a backward endpoint estimate; a singleton clip has zero qvel"),
        foot_contacts="copied source annotations; not MuJoCo contact detections or support forces",
        source_lineage="See the containing scene.json and source motion records",
        joint_names=names, parents=parents, root_idx=root,
        foot_joint_names=[str(x) for x in skeleton.get("foot_joint_names", [])],
        foot_contact_names=list(scene.get("foot_contact_names", [])),
        groups=groups, forward_kinematics_check=check, velocity_check=velocity_check,
    )
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    temporary = []
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=outdir,
                                         suffix=".xml.tmp", delete=False) as handle:
            xml_temp = Path(handle.name)
            temporary.append(xml_temp)
            handle.write(xml)
        with tempfile.NamedTemporaryFile(mode="wb", dir=outdir, suffix=".npz.tmp", delete=False) as handle:
            npz_temp = Path(handle.name)
            temporary.append(npz_temp)
            np.savez_compressed(handle, timestamps_s=stamps, qpos=qpos, qvel=qvel,
                                joint_positions_world=positions, site_ids=site_ids,
                                neutral_joints=neutral, foot_contacts=contacts,
                                metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)))
        os.replace(xml_temp, outdir / "model.xml")
        os.replace(npz_temp, outdir / "reference.npz")
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
    return dict(kind="kinematic_reference", dynamics_validated=False,
                model_file=str(outdir / "model.xml"), reference_file=str(outdir / "reference.npz"),
                frames=len(stamps), people=len(instances), joints_per_person=len(names),
                nq=int(model.nq), nv=int(model.nv), forward_kinematics_check=check, velocity_check=velocity_check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path,
                        help="Directory containing model.xml and reference.npz")
    parser.add_argument("--gui", action="store_true", help="Replay using the local MuJoCo viewer")
    parser.add_argument("--loop", action="store_true", help="Repeat GUI playback until the viewer closes")
    parser.add_argument("--speed", type=float, default=1.0, help="GUI playback speed multiplier")
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be positive and finite")
    model = mujoco.MjModel.from_xml_path(str(args.scene / "model.xml"))
    with np.load(args.scene / "reference.npz", allow_pickle=False) as archive:
        qpos = archive["qpos"]
        qvel = archive["qvel"]
        stamps = archive["timestamps_s"]
        expected = archive["joint_positions_world"]
        site_ids = archive["site_ids"]
        metadata = json.loads(str(archive["metadata_json"]))
    check = _check_fk(model, qpos, stamps, expected, site_ids)
    print(json.dumps(dict(kind=metadata["kind"], dynamics_validated=False,
                          forward_kinematics_check=check, velocity_check=check_reference_velocity(model, qpos, qvel, stamps)), indent=2))
    if not args.gui:
        return
    from mujoco import viewer as mj_viewer
    data = mujoco.MjData(model)
    data.qpos[:] = qpos[0]
    mujoco.mj_forward(model, data)
    with mj_viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            started = time.monotonic()
            for frame in range(len(stamps)):
                if not viewer.is_running():
                    return
                target = started + float(stamps[frame] - stamps[0]) / args.speed
                delay = target - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                with viewer.lock():
                    data.qpos[:] = qpos[frame]
                    data.qvel[:] = qvel[frame]
                    data.time = float(stamps[frame])
                    mujoco.mj_forward(model, data)
                viewer.sync()
            if not args.loop:
                break


if __name__ == "__main__":
    main()
