#!/usr/bin/env python3
"""Step 34: canonical DanceMotion <-> MuJoCo pose mapping, NOT dynamics.

Reads the existing source and its successful inspection report. The MJCF tree is
compiled directly from make_dancer(); it is not a manually redrawn humanoid.
No mj_step, physics contacts, forces, controller, GUI, or Blender operations.
The compiler-only inertials are explicitly synthetic and MUST NOT be reused as
human mass/inertia values. Only mj_kinematics is called for the dancer.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
MUJOCO_VERSION = "3.14.0"
POSITION_TOLERANCE_M = 1e-9
ORIENTATION_COMPONENT_TOLERANCE = 1e-10
IDENTITY = (1.0, 0.0, 0.0, 0.0)
EXPECTED_MODULES = {
    "kinematics.py": "79be92e3f0080e7178fafc04d4e8864f99c0117138dbb3ac25090f93466551ec",
    "shoe_geometry.py": "7bdb35f0b74764fc93c92417538c129f668827ea810d98977373a7ecf84eb20f",
    "body_geometry.py": "e6daed22fdc1c696c3cf8b3c4c7ce9853815d38ed18f7667e34f5a34ba34b8a4",
    "surface_geometry.py": "bbebd57c0d2096125cf89f333459ab877c63ced130c97490686740c1e96378be",
    "scene_contract.py": "64340aad14c1c202198ec0832fb30c40ffbe6d48b302e6eaa4baf9a81bea3bcd",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    def invalid(token):
        raise ValueError(f"Nonfinite JSON constant: {token}")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def project_path(root, relative):
    """Only ordinary paths inside the project; never follow a descendant symlink."""
    relative = Path(relative)
    require(not relative.is_absolute() and relative.parts and
            all(part not in ("..", ".") for part in relative.parts),
            f"Expected a project-relative path: {relative}")
    current = root
    for part in relative.parts:
        current = current / part
        require(not current.is_symlink(), f"Refusing symlink: {current}")
    current.resolve().relative_to(root.resolve())
    return current


def bind_project(root):
    """Hash-check the five read-only dependencies before importing any of them."""
    root = Path(root).resolve()
    require((root / "src").is_dir(), f"Missing src directory in {root}")
    sources = {}
    for name, expected in EXPECTED_MODULES.items():
        path = project_path(root, "src/" + name)
        raw = path.read_bytes()
        require(digest(raw) == expected, f"Source changed: src/{name}; do not bypass this check")
        sources[str(path)] = raw
    sys.path.insert(0, str(root / "src"))
    for name in EXPECTED_MODULES:
        module = sys.modules.get(name[:-3])
        require(module is None or Path(module.__file__).resolve() == root / "src" / name,
                f"Another {name} is already imported from outside this project")
    rig_module = importlib.import_module("kinematics")
    shoe_module = importlib.import_module("shoe_geometry")
    contract = importlib.import_module("scene_contract")
    return rig_module.make_dancer(), shoe_module.shoe_mesh, contract.validate_scene, sources


def vector(value, size, context):
    require(isinstance(value, (list, tuple)) and len(value) == size,
            f"{context}: expected {size} components")
    require(all(isinstance(x, (int, float)) and not isinstance(x, bool)
                and math.isfinite(x) for x in value), f"{context}: nonfinite/nonnumeric component")
    return tuple(float(x) for x in value)


def quaternion(value, context):
    q = vector(value, 4, context)
    norm = math.hypot(*q)
    require(math.isfinite(norm) and norm >= 1e-12, f"{context}: invalid quaternion norm")
    return tuple(x / norm for x in q)


def validate_person(rig, person):
    require(isinstance(person, dict), "Person must be an object")
    pos = vector(person.get("root_position"), 3, "root_position")
    rotations = person.get("local_rotations")
    require(isinstance(rotations, dict), "local_rotations must be an object")
    require(not (set(rotations) - set(rig.joints)), "Unknown local joint rotation")
    return pos, {name: quaternion(rotations.get(name, IDENTITY), name) for name in rig.order}


def format_vector(v):
    return " ".join(format(float(x), ".17g") for x in v)


def make_xml(rig):
    """Compile the canonical parent-relative frame tree; no surfaces or contacts."""
    root = ET.Element("mujoco", model="DanceMotion_pose_parity_ONLY")
    ET.SubElement(root, "compiler", angle="radian", inertiafromgeom="false", alignfree="false")
    option = ET.SubElement(root, "option", gravity="0 0 0")
    ET.SubElement(option, "flag", contact="disable")
    custom = ET.SubElement(root, "custom")
    ET.SubElement(custom, "text", name="scope",
                  data="KINEMATIC PARITY ONLY. Dummy inertials, no physical body or collision model.")
    world = ET.SubElement(root, "worldbody")
    bodies = {}
    for name in rig.order:
        joint = rig.joints[name]
        require(name == joint.name, "Inconsistent rig joint name")
        if joint.parent is None:
            require(name == rig.root and not bodies, "Invalid rig root/order")
            parent = world
            # Rig.forward defines its root by root_position, not by Joint.offset.
            offset = (0.0, 0.0, 0.0)
        else:
            require(joint.parent in bodies, "Rig must be parent-before-child")
            parent = bodies[joint.parent]
            offset = vector(joint.offset, 3, name + ".offset")
        body = ET.SubElement(parent, "body", name="body_" + name, pos=format_vector(offset),
                             quat="1 0 0 0")
        # Required positive compiler inertials only: explicitly NOT anatomical data.
        ET.SubElement(body, "inertial", pos="0 0 0", mass="1", diaginertia="0.01 0.01 0.01")
        if joint.parent is None:
            ET.SubElement(body, "freejoint", name="joint_" + name, align="false")
        else:
            ET.SubElement(body, "joint", name="joint_" + name, type="ball", pos="0 0 0",
                          limited="false", damping="0", stiffness="0", armature="0")
        bodies[name] = body
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def bind_model(mj, model, rig):
    require(model.nbody == len(rig.order) + 1, "Unexpected compiled body count")
    require(model.njnt == len(rig.order), "Unexpected compiled joint count")
    require(model.nq == 7 + 4 * (len(rig.order) - 1), "Unexpected compiled qpos size")
    require(model.nv == 6 + 3 * (len(rig.order) - 1), "Unexpected compiled velocity size")
    require(model.ngeom == 0 and model.nu == 0, "Pose probe must have no collision geoms or actuators")
    mapping, slots = {}, set()
    for name in rig.order:
        bid = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "body_" + name))
        jid = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "joint_" + name))
        require(bid > 0 and jid >= 0, f"Missing compiled name: {name}")
        kind = mj.mjtJoint.mjJNT_FREE if name == rig.root else mj.mjtJoint.mjJNT_BALL
        require(int(model.jnt_type[jid]) == int(kind), f"Wrong joint type: {name}")
        require(int(model.jnt_bodyid[jid]) == bid, f"Wrong joint ownership: {name}")
        parent = rig.joints[name].parent
        expected_parent = 0 if parent is None else mapping[parent]["body_id"]
        require(int(model.body_parentid[bid]) == expected_parent, f"Wrong body parent: {name}")
        address = int(model.jnt_qposadr[jid])
        width = 7 if name == rig.root else 4
        new_slots = set(range(address, address + width))
        require(not slots.intersection(new_slots), "Overlapping qpos addresses")
        slots |= new_slots
        mapping[name] = {"body_id": bid, "joint_id": jid, "qpos_address": address, "qpos_width": width}
    require(slots == set(range(model.nq)), "Incomplete qpos coverage")
    return mapping


def to_qpos(rig, person, mapping, nq):
    pos, rotations = validate_person(rig, person)
    qpos = [0.0] * nq
    for name in rig.order:
        address = mapping[name]["qpos_address"]
        values = (*pos, *rotations[name]) if name == rig.root else rotations[name]
        qpos[address:address + len(values)] = values
    return qpos


def from_qpos(rig, qpos, mapping, person_id):
    rotations = {}
    for name in rig.order:
        address = mapping[name]["qpos_address"]
        start = address + 3 if name == rig.root else address
        rotations[name] = list(quaternion(tuple(float(x) for x in qpos[start:start + 4]), name))
    address = mapping[rig.root]["qpos_address"]
    return {"id": person_id, "root_position": [float(x) for x in qpos[address:address + 3]],
            "local_rotations": rotations}


def read_world(data, mapping):
    positions, orientations = {}, {}
    for name, entry in mapping.items():
        bid = entry["body_id"]
        positions[name] = tuple(float(x) for x in data.xpos[bid])
        orientations[name] = tuple(float(x) for x in data.xquat[bid])
    return positions, orientations


def compare_world(expected, actual, context):
    ep, eq = expected
    ap, aq = actual
    require(set(ep) == set(ap) == set(eq) == set(aq), context + ": joint coverage mismatch")
    max_position, max_orientation = 0.0, 0.0
    for name in ep:
        a = vector(tuple(ap[name]), 3, context + "/" + name)
        b = vector(tuple(aq[name]), 4, context + "/" + name)
        require(abs(math.hypot(*b) - 1.0) <= 1e-10, context + ": nonunit world orientation")
        pe = math.dist(ep[name], a)
        qe = min(math.dist(eq[name], b), math.dist(eq[name], tuple(-x for x in b)))
        require(pe <= POSITION_TOLERANCE_M,
                f"{context}/{name}: position error {pe:.12g} m > {POSITION_TOLERANCE_M:g}")
        require(qe <= ORIENTATION_COMPONENT_TOLERANCE,
                f"{context}/{name}: quaternion-component error {qe:.12g}")
        max_position = max(max_position, pe)
        max_orientation = max(max_orientation, qe)
    return max_position, max_orientation


def check_state(mj, model, data, rig, mapping, shoe_mesh, person, timestamp, context):
    q = to_qpos(rig, person, mapping, model.nq)
    data.qpos[:] = q
    data.qvel[:] = 0.0
    data.time = timestamp
    mj.mj_kinematics(model, data)
    require(float(data.time) == timestamp, "Kinematics unexpectedly advanced the clock")
    canonical = rig.forward(person["local_rotations"], person["root_position"])
    native = read_world(data, mapping)
    pe, qe = compare_world(canonical, native, context)
    roundtrip = from_qpos(rig, data.qpos, mapping, person.get("id", "probe"))
    rp, rq = compare_world(canonical, rig.forward(roundtrip["local_rotations"], roundtrip["root_position"]),
                          context + "/roundtrip")
    vertex_count, vertex_error = 0, 0.0
    for side in ("left", "right"):
        expected_vertices, expected_faces = shoe_mesh(*canonical, side)
        native_vertices, native_faces = shoe_mesh(*native, side)
        require(expected_faces == native_faces and len(expected_vertices) == len(native_vertices),
                context + ": shoe topology changed")
        error = max(math.dist(a, b) for a, b in zip(expected_vertices, native_vertices))
        require(error <= POSITION_TOLERANCE_M, f"{context}/{side}: derived shoe error {error:.12g} m")
        vertex_count += len(expected_vertices)
        vertex_error = max(vertex_error, error)
    return {"joint_position_max_m": pe, "world_quaternion_component_max": qe,
            "roundtrip_joint_position_max_m": rp, "roundtrip_quaternion_component_max": rq,
            "derived_shoe_vertex_max_m": vertex_error, "derived_shoe_vertices_checked": vertex_count}


def axis_angle(axis, angle):
    length = math.hypot(*axis)
    require(length > 0, "Empty axis")
    s = math.sin(angle / 2) / length
    return (math.cos(angle / 2), *(x * s for x in axis))


def control_states(rig):
    cases = [("neutral", {"id": "probe", "root_position": [0, 0, 1], "local_rotations": {}})]
    for i, axis in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
        for angle in (math.pi / 2, math.pi):
            cases.append((f"root_axis{i}_{angle:.3f}", {
                "id": "probe", "root_position": [0.25, -0.75, 1.5],
                "local_rotations": {rig.root: axis_angle(axis, angle)}}))
    rng = random.Random(34001)
    for i in range(8):
        rotations = {name: axis_angle([rng.uniform(-1, 1) for _ in range(3)], rng.uniform(-2.7, 2.7))
                     for name in rig.order}
        state = {"id": "probe", "root_position": [rng.uniform(-4, 4), rng.uniform(-2, 2), 1.3],
                 "local_rotations": rotations}
        cases.append((f"all_joint_rotations_{i}", state))
    state = cases[-1][1]
    cases.append(("opposite_quaternion_signs", {**state, "local_rotations": {
        name: tuple(-x for x in q) for name, q in state["local_rotations"].items()}}))
    cases.append(("sparse_reset_after_all_rotations", cases[0][1]))
    return cases


def validate_evidence(root, source_relative, report_relative, validate_scene):
    source = project_path(root, source_relative)
    report_path = project_path(root, report_relative)
    source_raw, report_raw = source.read_bytes(), report_path.read_bytes()
    clip, report = strict_json(source_raw), strict_json(report_raw)
    validate_scene(clip)
    require(report.get("status") == "INSPECTION_SCENE_VERIFIED", "Inspection report is not successful")
    require(project_path(root, report.get("source_manifest", "")) == source,
            "Inspection report belongs to another source")
    require(report.get("source_sha256") == digest(source_raw), "Source digest does not match accepted report")
    states = sum(len(f["people"]) for f in clip["frames"])
    require(report.get("source_samples") == len(clip["frames"]), "Report sample count mismatch")
    require(report.get("person_states_checked") == states, "Report person-state count mismatch")
    require(report.get("fps") == clip["fps"], "Report frame rate mismatch")
    require(clip["frames"][0]["frame"] == 1 and
            [f["frame"] for f in clip["frames"]] == list(range(1, len(clip["frames"]) + 1)),
            "This checkpoint requires complete consecutive source samples")
    ids = {p["id"] for f in clip["frames"] for p in f["people"]}
    require(1 <= len(ids) <= 10 and len(ids) == report.get("person_count"), "Person count mismatch")
    require(all({p["id"] for p in f["people"]} == ids for f in clip["frames"]),
            "This checkpoint requires the same actor set at every sample")
    return clip, {str(source): source_raw, str(report_path): report_raw}, sorted(ids)


def ensure_unchanged(snapshots):
    for path, raw in snapshots.items():
        require(Path(path).read_bytes() == raw, f"Input changed during run: {path}")


def write_new(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def save_json_new(path, value):
    write_new(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def run(args):
    started = time.monotonic()
    root = Path(args.project).resolve()
    print("MUJOCO_POSE_BRIDGE_INPUT_CHECK", flush=True)
    rig, shoe_mesh, validate_scene, snapshots = bind_project(root)
    clip, evidence, ids = validate_evidence(root, args.source, args.report, validate_scene)
    snapshots.update(evidence)
    snapshots[str(Path(__file__).resolve())] = Path(__file__).read_bytes()
    # An explicit output folder is create-only; a failed run remains identifiable.
    require(args.output_name and all(c.isalnum() or c in "_.-" for c in args.output_name)
            and args.output_name not in (".", ".."), "Unsafe output name")
    output = project_path(root, "data/" + args.output_name)
    require(not output.exists(), f"Output already exists: {output}; preserve it and use a fresh --output-name")
    try:
        mj = importlib.import_module("mujoco")
    except ImportError as error:
        raise RuntimeError("Run inside the isolated MuJoCo environment; no automatic install is performed") from error
    version = str(mj.mj_versionString())
    require(version == MUJOCO_VERSION and str(mj.__version__) == MUJOCO_VERSION,
            f"Expected MuJoCo {MUJOCO_VERSION}, found engine {version} / binding {mj.__version__}")
    output.mkdir(parents=True, exist_ok=False)
    try:
        xml = make_xml(rig)
        xml_path = output / "pose_model_NOT_PHYSICS.xml"
        write_new(xml_path, xml.encode())
        snapshots[str(xml_path)] = xml.encode()
        model = mj.MjModel.from_xml_path(str(xml_path))
        data = mj.MjData(model)
        mapping = bind_model(mj, model, rig)
        save_json_new(output / "joint_mapping.json", mapping)
        print(f"MUJOCO_MODEL_COMPILED engine={version} joints={len(mapping)} nq={model.nq} nv={model.nv}", flush=True)
        controls = control_states(rig)
        for label, state in controls:
            check_state(mj, model, data, rig, mapping, shoe_mesh, state, 0.0, "control/" + label)
        # Prove this audit rejects a genuine MuJoCo state corruption.
        state = controls[0][1]
        check_state(mj, model, data, rig, mapping, shoe_mesh, state, 0.0, "control/before_corruption")
        data.qpos[mapping[rig.root]["qpos_address"]] += .001
        mj.mj_kinematics(model, data)
        rejected = False
        try:
            compare_world(rig.forward(state["local_rotations"], state["root_position"]),
                          read_world(data, mapping), "control/injected_1mm")
        except ValueError as error:
            require("position error" in str(error), "Unexpected corruption-test error")
            rejected = True
        require(rejected, "Injected 1 mm native-state error was not rejected")
        check_state(mj, model, data, rig, mapping, shoe_mesh, state, 0.0, "control/after_restore")
        print(f"MUJOCO_MAPPING_CONTROLS_PASS cases={len(controls)} injected_1mm_rejected=True", flush=True)
        maxima = {k: 0.0 for k in ("joint_position_max_m", "world_quaternion_component_max",
                                 "roundtrip_joint_position_max_m", "roundtrip_quaternion_component_max",
                                 "derived_shoe_vertex_max_m")}
        worst = {}
        states = vertices = 0
        for ordinal, frame in enumerate(clip["frames"], 1):
            for person in frame["people"]:
                context = f"frame={frame['frame']} person={person['id']}"
                result = check_state(mj, model, data, rig, mapping, shoe_mesh, person,
                                     (frame["frame"] - 1) / clip["fps"], context)
                states += 1
                vertices += result["derived_shoe_vertices_checked"]
                for key in maxima:
                    if result[key] > maxima[key]:
                        maxima[key], worst[key] = result[key], context
            if ordinal == 1 or ordinal % 16 == 0 or ordinal == len(clip["frames"]):
                print(f"MUJOCO_POSE_CHECK {ordinal}/{len(clip['frames'])} states={states}", flush=True)
        # Revisit earlier samples after the end, checking random access and resets.
        for frame in (clip["frames"][-1], clip["frames"][len(clip["frames"]) // 2], clip["frames"][0]):
            person = next(p for p in frame["people"] if p["id"] == ids[0])
            check_state(mj, model, data, rig, mapping, shoe_mesh, person,
                        (frame["frame"] - 1) / clip["fps"], "random_access")
        ensure_unchanged(snapshots)
        packages = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
                    if dist.metadata.get("Name")}
        result = {
            "schema": "dancemotion.mujoco_pose_bridge.v1", "status": "MUJOCO_POSE_BRIDGE_VERIFIED",
            "source_manifest": args.source, "source_sha256": digest(evidence[str(project_path(root, args.source))]),
            "accepted_inspection_report": args.report,
            "accepted_inspection_report_sha256": digest(evidence[str(project_path(root, args.report))]),
            "mujoco_version": version, "python_version": platform.python_version(),
            "platform": platform.platform(), "installed_distributions": packages,
            "frame_count": len(clip["frames"]), "fps": clip["fps"], "person_ids": ids,
            "person_states_checked": states, "joint_positions_checked": states * len(rig.order),
            "joint_orientations_checked": states * len(rig.order),
            "canonical_roundtrip_states_checked": states, "derived_shoe_vertices_checked": vertices,
            "max_errors": maxima, "worst_case_context": worst,
            "position_tolerance_m": POSITION_TOLERANCE_M,
            "quaternion_sign_invariant_component_tolerance": ORIENTATION_COMPONENT_TOLERANCE,
            "synthetic_mapping_control_cases": len(controls), "out_of_order_rechecks": 3,
            "injected_1mm_native_root_error_rejected": rejected,
            "nq": int(model.nq), "nv": int(model.nv),
            "model_sha256": digest(xml.encode()), "adapter_sha256": digest(Path(__file__).read_bytes()),
            "project_dependency_sha256": EXPECTED_MODULES,
            "inputs_unchanged": True, "simulation_steps": 0,
            "native_function": "mj_kinematics", "elapsed_seconds": time.monotonic() - started,
            "limitations": [
                "Kinematic coordinate mapping only; not a dynamically simulated dancer.",
                "One generated rig model reused for each actor state; no simultaneous multi-person physics.",
                "Every nonroot joint is a ball joint to preserve the current canonical quaternion domain, not an anatomical joint-limit model.",
                "Compiler-only inertials: 1 kg and diagonal inertia 0.01 kg m^2 per joint body. Not human mass properties; no force or balance claims.",
                "No collision geoms, contacts, actuators, controller, gravity stepping or muscle model.",
                "Shoe vertices are derived by the existing shoe function from MuJoCo world transforms; the deforming shoe is NOT a MuJoCo collision mesh.",
                "No images, Blender files, scene cameras, or training data are generated or modified.",
                "The supplied inspection report is a provenance receipt, not a new verification of the Blender file."
            ]
        }
        save_json_new(output / "report.json", result)
        print("MUJOCO_POSE_BRIDGE_VERIFIED", flush=True)
        print(f"States: {states} | Joints: {states*len(rig.order)} | Derived shoe vertices: {vertices}", flush=True)
        print("Maximum errors:", maxima, flush=True)
        print("Report:", output / "report.json", flush=True)
        print("NO DYNAMICS: no contacts, forces, balance, or motor-controlled motion established.", flush=True)
        return result
    except BaseException as error:
        failure = {"status": "MUJOCO_POSE_BRIDGE_FAILED", "error_type": type(error).__name__,
                   "error": str(error), "success_report_not_written": not (output / "report.json").exists()}
        try:
            save_json_new(output / "failure.json", failure)
        except Exception:
            pass
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=".")
    parser.add_argument("--source", default="data/phrase_step33.json")
    parser.add_argument("--report", default="data/phrase_step33_inspection_rechecked_report.json")
    parser.add_argument("--output-name", default="mujoco_step34")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print(f"MUJOCO_POSE_BRIDGE_STOP: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
