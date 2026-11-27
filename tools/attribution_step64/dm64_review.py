"""Locked Step64 witnesses and a read-only review of measured exposure.

No rays are classified here.  Native measurements come from the established
Step54/59 implementation; this module checks the experiment's frozen claims and
displays those records.  Camera selection in the page is a UI projection of
stored exposure states.  The separate Supervisor catalog audit is authoritative.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
from collections import Counter
from pathlib import PurePosixPath


STATES = frozenset(("exposed_sample", "occluded_same_part", "occluded_same_dancer",
                    "occluded_other_dancer", "occluded_environment",
                    "outside_camera_domain", "boundary_unresolved"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _digest(value):
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=True, allow_nan=False).encode()
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Review inputs must contain finite JSON values") from error
    return hashlib.sha256(encoded).hexdigest()


def _views(measurement, camera_order):
    rows = measurement.get("views")
    _require(isinstance(rows, dict) and len(rows) == len(camera_order), "Wrong view count")
    by_camera = {}
    for view_id, row in rows.items():
        _require(isinstance(view_id, str) and bool(view_id) and isinstance(row, dict), "Invalid view record")
        camera = row.get("camera_id")
        _require(camera in camera_order and camera not in by_camera, "Unknown or repeated camera")
        observation = row.get("observation_id")
        _require(isinstance(observation, str) and bool(observation), "Missing observation identity")
        by_camera[camera] = (view_id, row)
    _require(set(by_camera) == set(camera_order), "Camera inventory differs from the design")
    return by_camera


def validate_witnesses(design, surface_plan, measurements):
    """Return ``LOCKED_WITNESSES_VERIFIED`` or raise on any frozen-claim mismatch.

    ``measurements`` maps integer original source frames to unchanged
    ``dm59_measure.measure_frame`` results.  Address fields present in each
    frozen material address must match exactly; additional plan metadata is
    allowed.  Every view must retain the complete three-person joint and material
    inventories.  This check does not independently validate ray geometry.
    """
    _require(isinstance(design, dict) and design.get("schema") ==
             "dancemotion.step64.three_person_experiment_design.v1", "Wrong Step64 design schema")
    frames = design.get("source_frames")
    cameras = design.get("fixed_camera_order")
    _require(isinstance(frames, list) and len(frames) == 3 and
             all(type(frame) is int and frame > 0 for frame in frames) and
             frames == sorted(set(frames)), "Expected three ordered original source frames")
    _require(isinstance(cameras, list) and len(cameras) == 4 and
             len(set(cameras)) == 4 and all(isinstance(camera, str) and camera for camera in cameras),
             "Expected four distinct fixed cameras")
    entries = design.get("instances", {}).get("instances")
    _require(isinstance(entries, list) and len(entries) == 3, "Expected exactly three actor instances")
    actor_ids = [entry.get("id") for entry in entries]
    _require(all(isinstance(actor, str) and actor for actor in actor_ids) and len(set(actor_ids)) == 3,
             "Expected three distinct actor identities")
    actor_set = set(actor_ids)
    counts = design.get("expected_counts")
    _require(isinstance(counts, dict), "Missing experiment counts")
    surface_count = counts.get("persistent_surface_samples")
    _require(type(surface_count) is int and surface_count > 0 and surface_count % 3 == 0,
             "Invalid per-actor material inventory")
    _require(counts.get("joint_targets_per_world_timestamp") == 96 and
             counts.get("joint_projections_and_queries") == 96 * len(frames) * len(cameras) and
             counts.get("surface_queries") == surface_count * len(frames) * len(cameras) and
             counts.get("new_native_rgb_images") == len(frames) * len(cameras) and
             counts.get("native_mesh_snapshots") == len(frames), "Design counts are inconsistent")
    _require(isinstance(surface_plan, dict) and surface_plan.get("schema") ==
             "dancemotion.material_surface_probe_plan.v1", "Wrong material-plan schema")
    _require(surface_plan.get("surface_endpoint_tolerance_m") == 1e-7,
             "Material endpoint tolerance changed")
    samples = surface_plan.get("samples")
    _require(isinstance(samples, dict) and len(samples) == surface_count, "Wrong persistent material sample count")
    _require(all(isinstance(sid, str) and sid and isinstance(sample, dict)
                 for sid, sample in samples.items()), "Invalid material sample inventory")
    owner_counts = Counter(sample.get("owner_id") for sample in samples.values())
    _require(owner_counts == Counter({actor: surface_count // 3 for actor in actor_ids}),
             "Material inventory does not cover all three actors equally")
    locks = design.get("witnesses")
    _require(isinstance(locks, list) and len(locks) == 2, "Expected two frozen material witnesses")
    locked_ids = [lock.get("sample_id") for lock in locks]
    labels = [lock.get("label") for lock in locks]
    _require(len(set(locked_ids)) == 2 and all(sid in samples for sid in locked_ids),
             "Missing or duplicated frozen material witness")
    _require(all(isinstance(label, str) and label for label in labels) and len(set(labels)) == 2,
             "Missing or duplicated witness label")
    for lock in locks:
        address = lock.get("material_address")
        _require(isinstance(address, dict) and address, "Missing frozen material address")
        _require(all(key in samples[lock["sample_id"]] and samples[lock["sample_id"]][key] == value
                     for key, value in address.items()), f"Frozen material address changed: {lock['label']}")
        requirements = lock.get("required_native_records")
        _require(isinstance(requirements, dict) and set(requirements) == {str(frame) for frame in frames},
                 "Frozen witness frame requirements changed")
        _require(all(isinstance(requirements[str(frame)], dict) and
                     set(requirements[str(frame)]) == set(cameras) for frame in frames),
                 "Frozen witness camera requirements changed")
    _require(isinstance(measurements, dict) and all(type(frame) is int for frame in measurements)
             and set(measurements) == set(frames), "Measured source-frame inventory differs")
    observation_ids = set()
    world_ids = set()
    joint_names = None
    previous_time = None
    frame_reports = []
    for frame in frames:
        measurement = measurements[frame]
        _require(isinstance(measurement, dict) and measurement.get("schema") ==
                 "dancemotion.oracle_view_evidence.v1" and measurement.get("source_frame") == frame,
                 "Wrong measured frame or schema")
        timestamp = measurement.get("time_seconds")
        _require(_finite(timestamp) and (previous_time is None or timestamp > previous_time),
                 "Invalid measured timestamp order")
        previous_time = timestamp
        world_id = measurement.get("world_sample_id")
        _require(isinstance(world_id, str) and world_id and world_id not in world_ids,
                 "Missing or repeated world-sample identity")
        world_ids.add(world_id)
        by_camera = _views(measurement, cameras)
        for camera in cameras:
            _, view = by_camera[camera]
            observation_id = view["observation_id"]
            _require(observation_id not in observation_ids, "Repeated observation identity")
            observation_ids.add(observation_id)
            material = view.get("surface_samples")
            _require(isinstance(material, dict) and set(material) == set(samples),
                     f"Incomplete material evidence: {frame} {camera}")
            _require(all(isinstance(record, dict) and record.get("state") in STATES
                         for record in material.values()), "Unknown material exposure state")
            joints = view.get("joint_queries")
            _require(isinstance(joints, list) and len(joints) == 96,
                     f"Incomplete joint targets: {frame} {camera}")
            by_actor = {actor: set() for actor in actor_ids}
            for query in joints:
                _require(isinstance(query, dict) and query.get("person_id") in actor_set,
                         "Joint query has an unknown actor")
                actor = query["person_id"]
                joint = query.get("joint")
                _require(isinstance(joint, str) and joint and joint not in by_actor[actor] and
                         query.get("source_frame") == frame, "Repeated joint or wrong joint source frame")
                by_actor[actor].add(joint)
            _require(all(len(names) == 32 for names in by_actor.values()), "Expected 32 joints per actor")
            for names in by_actor.values():
                if joint_names is None:
                    joint_names = names
                _require(names == joint_names, "Joint naming differs between actors or observations")
        lock_reports = []
        for lock in locks:
            sid = lock["sample_id"]
            records = []
            for camera in cameras:
                view_id, view = by_camera[camera]
                record = view["surface_samples"][sid]
                expected = lock["required_native_records"][str(frame)][camera]
                _require(set(expected) == {"state", "first_owner_id"}, "Unexpected frozen witness requirement")
                hit = record.get("hit")
                owner = hit.get("owner_id") if isinstance(hit, dict) else None
                _require(record.get("state") == expected["state"] and owner == expected["first_owner_id"],
                         f"Frozen witness mismatch: frame={frame} camera={camera} sample={lock['label']} "
                         f"expected={expected['state']}/{expected['first_owner_id']} "
                         f"actual={record.get('state')}/{owner}")
                projection = record.get("projection")
                xy = projection.get("pixel_xy") if isinstance(projection, dict) else None
                _require(record.get("domain_status") == "query" and isinstance(xy, list) and len(xy) == 2 and
                         all(_finite(value) for value in xy) and projection.get("in_image") is True and
                         projection.get("within_clip") is True, "Frozen witness projection is not a valid in-domain query")
                if record["state"] == "exposed_sample":
                    _require(owner == samples[sid]["owner_id"] and record.get("endpoint_competitor") is None,
                             "Exposed witness has a foreign or unresolved endpoint")
                records.append({"camera_id": camera, "view_id": view_id,
                                "observation_id": view["observation_id"], "state": record["state"],
                                "first_owner_id": owner, "pixel_xy": list(xy)})
            lock_reports.append({"label": lock["label"], "sample_id": sid, "records": records,
                                 "exposed_observation_ids": sorted(record["observation_id"] for record in records
                                                                   if record["state"] == "exposed_sample"),
                                 "exposed_camera_ids": [record["camera_id"] for record in records
                                                        if record["state"] == "exposed_sample"]})
        frame_reports.append({"source_frame": frame, "time_seconds": timestamp, "world_sample_id": world_id,
                              "complete_actor_ids": list(actor_ids), "complete_joint_target_count": 96,
                              "witnesses": lock_reports})
    return {
        "schema": "dancemotion.step64.locked_witness_report.v1",
        "status": "LOCKED_WITNESSES_VERIFIED",
        "frame_count": len(frames), "observation_count": len(observation_ids),
        "locked_material_sample_count": len(locks),
        "locked_observation_records": len(locks) * len(frames) * len(cameras),
        "locked_state_checks": len(locks) * len(frames) * len(cameras),
        "locked_first_owner_checks": len(locks) * len(frames) * len(cameras),
        "locked_scalar_checks": 2 * len(locks) * len(frames) * len(cameras),
        "persistent_surface_samples": surface_count,
        "material_samples_by_actor": dict(sorted(owner_counts.items())),
        "surface_query_count": surface_count * len(frames) * len(cameras),
        "joint_query_count": 96 * len(frames) * len(cameras),
        "frames": frame_reports,
        "bindings": {"design_sha256": _digest(design), "surface_plan_sha256": _digest(surface_plan),
                     "measurements_sha256": _digest(measurements)},
        "scope": "Exact frozen witness claims and complete inventories; ray geometry is measured by inherited Step54/59.",
        "learned_association_or_tracking": False,
    }


def _image_url(path):
    _require(isinstance(path, str) and path and "\\" not in path and "?" not in path and "#" not in path,
             "Invalid capture image path")
    parsed = PurePosixPath(path)
    _require(not parsed.is_absolute() and parsed.parts[0] == "renders" and
             all(part not in (".", "..") for part in parsed.parts) and parsed.suffix.lower() == ".png",
             "Capture image must have a project-relative renders/*.png path")
    return "../../" + path


def _friendly(state, owner):
    if state == "exposed_sample":
        return "Exposed sample"
    if state == "occluded_other_dancer":
        return "Blocked by " + str(owner)
    if state == "occluded_same_part":
        return "Self-obstructed · same part"
    if state == "occluded_same_dancer":
        return "Self-obstructed · same dancer"
    if state == "occluded_environment":
        return "Blocked by environment"
    if state == "outside_camera_domain":
        return "Outside camera domain"
    return "Numerically unresolved"


def review_html(annotations, measurements, surface_plan, design, witness_report, catalog_proof):
    """Build an offline HTML review from verified records, without image edits.

    Intended path: ``renders/attribution_step64/index.html``.  PNGs are referenced
    at their original paths; an SVG display layer marks projected material points
    even when a foreground actor or the same body obstructs them.
    """
    _require(witness_report.get("status") == "LOCKED_WITNESSES_VERIFIED", "Witness report is not verified")
    expected_bindings = {"design_sha256": _digest(design), "surface_plan_sha256": _digest(surface_plan),
                         "measurements_sha256": _digest(measurements)}
    _require(witness_report.get("bindings") == expected_bindings, "Witness report belongs to different evidence")
    _require(isinstance(catalog_proof, dict) and catalog_proof.get("status") ==
             "THREE_PERSON_CATALOG_COVERAGE_VERIFIED" and catalog_proof.get("frame_count") == 3 and
             catalog_proof.get("subset_count") == 48 and catalog_proof.get("observation_count") == 12,
             "Catalog coverage audit is incomplete")
    _require(annotations.get("status") == "CAPTURE_RENDER_COMPLETE", "Native capture is incomplete")
    frames = design["source_frames"]
    cameras = design["fixed_camera_order"]
    actors = [entry["id"] for entry in design["instances"]["instances"]]
    images = annotations.get("images")
    _require(isinstance(images, list) and len(images) == 12, "Expected twelve native RGB records")
    image_map = {}
    for image in images:
        key = (image.get("source_frame"), image.get("camera_id"))
        _require(key[0] in frames and key[1] in cameras and key not in image_map, "Unexpected or repeated RGB observation")
        _require({person.get("id") for person in image.get("people", [])} == set(actors) and
                 len(image["people"]) == 3, "RGB supervision lost a complete actor target")
        _require(image.get("time_seconds") == measurements[key[0]]["time_seconds"], "RGB and measurement times differ")
        file_info = image.get("file", {})
        _require(all(type(file_info.get(k)) is int and file_info[k] > 0 for k in ("width", "height")),
                 "Missing native image dimensions")
        image_map[key] = image
    truth = annotations.get("frames")
    _require(isinstance(truth, list) and len(truth) == 3 and
             {row.get("source_frame") for row in truth} == set(frames), "Complete world-target frames differ")
    for row in truth:
        people = row.get("people", [])
        _require(len(people) == 3 and {person.get("id") for person in people} == set(actors),
                 "Complete world truth lost an actor")
        _require(all(len(person.get("joints_world_m", {})) == 32 for person in people),
                 "Complete world truth lost joint targets")
    esc = lambda value: html.escape(str(value), quote=True)
    payload = {"frames": [], "witnesses": [{"label": lock["label"], "sample_id": lock["sample_id"]}
                                           for lock in design["witnesses"]]}
    sections = []
    for report_frame in witness_report["frames"]:
        frame = report_frame["source_frame"]
        by_camera = _views(measurements[frame], cameras)
        frame_payload = {"source_frame": frame, "camera_order": cameras, "views": {}}
        cards = []
        for camera in cameras:
            image = image_map[(frame, camera)]
            width, height = image["file"]["width"], image["file"]["height"]
            _, view = by_camera[camera]
            frame_payload["views"][camera] = {"observation_id": view["observation_id"], "samples": {}}
            marks = []
            card_notes = []
            for index, lock in enumerate(design["witnesses"]):
                record = view["surface_samples"][lock["sample_id"]]
                owner = record["hit"]["owner_id"] if record["hit"] is not None else None
                phrase = _friendly(record["state"], owner)
                frame_payload["views"][camera]["samples"][lock["sample_id"]] = record["state"]
                x, y = record["projection"]["pixel_xy"]
                marker = "L" if index == 0 else "T"
                tone = "exposed" if record["state"] == "exposed_sample" else "obstructed"
                marks.append(f'<g class="marker {tone}"><title>{esc(lock["label"])}: {esc(phrase)}</title>'
                             f'<circle cx="{x:.12g}" cy="{y:.12g}" r="10" />'
                             f'<text x="{x+16:.12g}" y="{y-13:.12g}">{marker}</text></g>')
                card_notes.append(f'<span class="{tone}"><b>{marker}</b> {esc(phrase)}</span>')
            cards.append(f'<figure class="camera-card" data-camera="{esc(camera)}">'
                         f'<figcaption><strong>{esc(camera)}</strong><span>frame {frame}</span></figcaption>'
                         f'<div class="image-wrap"><img src="{esc(_image_url(image["path"]))}" '
                         f'width="{width}" height="{height}" loading="lazy" '
                         f'alt="Native RGB from {esc(camera)} at original frame {frame}; projected target markers are a separate overlay.">'
                         f'<svg viewBox="0 0 {width} {height}" aria-label="Two projected material target markers">'
                         + ''.join(marks) + '</svg></div><div class="card-notes">' + ''.join(card_notes) + '</div></figure>')
        rows = []
        for lock_report in report_frame["witnesses"]:
            row_records = {record["camera_id"]: record for record in lock_report["records"]}
            cells = []
            for camera in cameras:
                record = row_records[camera]
                tone = "exposed" if record["state"] == "exposed_sample" else "obstructed"
                cells.append(f'<td class="{tone}">{esc(_friendly(record["state"],record["first_owner_id"]))}'
                             f'<small>first owner: {esc(record["first_owner_id"])}</small></td>')
            rows.append(f'<tr><th scope="row">{esc(lock_report["label"].replace("_"," "))}</th>'+''.join(cells)+'</tr>')
        checkboxes = ''.join(f'<label><input type="checkbox" data-camera="{esc(camera)}" checked> {esc(camera)}</label>'
                             for camera in cameras)
        sections.append(f'<section class="time-block" id="frame-{frame}" data-frame="{frame}">'
                        f'<div class="section-head"><div><p class="eyebrow">Original sample</p><h2>Frame {frame}'
                        f' <span>{report_frame["time_seconds"]:.6f} s</span></h2></div>'
                        '<p class="truth">Complete world truth remains <strong>3 people · 96 joints</strong></p></div>'
                        '<fieldset><legend>Use these cameras for the exposure-coverage display</legend>' + checkboxes +
                        '<div class="presets"><button type="button" data-preset="all">All four</button>'
                        '<button type="button" data-preset="east">East only</button>'
                        '<button type="button" data-preset="west">West only</button>'
                        '<button type="button" data-preset="none">None</button></div></fieldset>'
                        '<div class="selection-results" aria-live="polite"></div><div class="camera-grid">' + ''.join(cards) +
                        '</div><div class="table-wrap"><table><caption>Measured state and first surface owner</caption>'
                        '<thead><tr><th scope="col">Target sample</th>' + ''.join(f'<th scope="col">{esc(camera)}</th>' for camera in cameras) +
                        '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div></section>')
        payload["frames"].append(frame_payload)
    script_data = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    script_data = script_data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    style = r'''
:root{color-scheme:dark;--bg:#10151b;--panel:#18212b;--line:#344454;--text:#edf3f7;--muted:#b9c7d2;--green:#79e2b9;--amber:#ffc679;--accent:#a9d3ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.5 system-ui,sans-serif}main{max-width:1440px;margin:auto;padding:28px 24px 60px}a{color:var(--accent)}h1{font-size:clamp(28px,4vw,46px);line-height:1.12;margin:4px 0 16px}h2{margin:0;font-size:25px}h2 span{font-weight:400;color:var(--muted);font-size:17px;margin-left:12px}.eyebrow{text-transform:uppercase;font-size:12px;letter-spacing:.14em;color:var(--accent);margin:0 0 5px}.intro{max-width:1000px;color:var(--muted)}.stats{display:flex;flex-wrap:wrap;gap:10px;margin:20px 0}.stats span,.truth{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:9px 13px}.links{display:flex;flex-wrap:wrap;gap:18px}.explanation{border-left:3px solid var(--accent);padding:4px 0 4px 16px;margin:24px 0}.explanation p{margin:7px 0}.time-block{border-top:1px solid var(--line);margin-top:34px;padding-top:25px}.section-head{display:flex;align-items:center;justify-content:space-between;gap:18px}.truth{font-size:14px;color:var(--muted);margin:0}.truth strong{color:var(--text);display:block}fieldset{border:1px solid var(--line);border-radius:10px;margin:18px 0 12px;padding:12px 14px}legend{padding:0 6px;color:var(--muted)}fieldset label{display:inline-flex;align-items:center;margin:2px 18px 6px 0;gap:7px}input{accent-color:var(--green);width:17px;height:17px}.presets{display:inline-flex;gap:8px;flex-wrap:wrap}button{font:inherit;font-size:13px;background:#273746;border:1px solid #52687c;border-radius:6px;color:var(--text);padding:6px 10px;cursor:pointer}button:hover{background:#3b5163}button:focus-visible,a:focus-visible,input:focus-visible{outline:3px solid var(--accent);outline-offset:3px}.selection-results{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:16px}.coverage-result{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;min-width:0}.coverage-result h3{margin:0 0 4px;font-size:16px}.coverage-result p{margin:4px 0;font-size:14px}.coverage-result details{font-size:12px;margin-top:7px;color:var(--muted)}.coverage-result code{overflow-wrap:anywhere;display:block;font-size:11px}.coverage-result ul{padding-left:20px;margin:5px 0}.camera-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.camera-card{margin:0;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--panel)}.camera-card.selected{border-color:#538f80}.camera-card:not(.selected){border-style:dashed}figcaption{display:flex;justify-content:space-between;padding:9px 12px;font-size:14px}figcaption span{color:var(--muted)}.image-wrap{position:relative}.image-wrap img{display:block;width:100%;height:auto}.image-wrap svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:hidden}.marker circle{stroke-width:4;stroke:#ffb64f;fill:none;paint-order:stroke}.marker.exposed circle{fill:#64f4bb;stroke:#113d30}.marker text{font:bold 25px system-ui;fill:#fff;stroke:#10151b;stroke-width:4;paint-order:stroke}.card-notes{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;padding:9px 12px;font-size:13px}.exposed{color:var(--green)}.obstructed{color:var(--amber)}.table-wrap{overflow-x:auto;margin:16px 0}table{border-collapse:collapse;width:100%;font-size:14px}caption{text-align:left;font-weight:600;padding:6px 0}th,td{text-align:left;padding:10px;border:1px solid var(--line);vertical-align:top}thead th{background:var(--panel)}td small{display:block;color:var(--muted);font-size:11px;margin-top:5px}footer{margin-top:30px;color:var(--muted);font-size:14px}noscript{display:block;padding:14px;border:1px solid var(--amber)}
@media(max-width:760px){main{padding:20px 12px 40px}.camera-grid,.selection-results{grid-template-columns:1fr}.section-head{align-items:flex-start;flex-direction:column}fieldset label{margin-right:12px}.presets{display:flex;margin-top:8px}h2 span{display:block;margin:3px 0 0}.card-notes{font-size:12px}}
'''
    script = r'''
"use strict";
const data=JSON.parse(document.getElementById("review-data").textContent);
const readable=label=>label.replaceAll("_"," ");
for(const frame of data.frames){
 const section=document.getElementById("frame-"+frame.source_frame);
 const boxes=[...section.querySelectorAll("input[data-camera]")];
 const output=section.querySelector(".selection-results");
 function update(){
  const selected=boxes.filter(box=>box.checked).map(box=>box.dataset.camera);
  output.replaceChildren();
  for(const witness of data.witnesses){
   const contributors=selected.filter(camera=>frame.views[camera].samples[witness.sample_id]==="exposed_sample");
   const card=document.createElement("div");card.className="coverage-result";
   const title=document.createElement("h3");title.textContent=readable(witness.label);card.append(title);
   const state=document.createElement("p");state.className=contributors.length?"exposed":"obstructed";
   state.textContent=contributors.length?"Exposure supplied by "+contributors.join(", "):"No selected camera exposes this material sample.";card.append(state);
   const truth=document.createElement("p");truth.textContent="The complete simulator target remains available for supervision.";card.append(truth);
   const details=document.createElement("details");const summary=document.createElement("summary");summary.textContent="Contributing observation identities ("+contributors.length+")";details.append(summary);
   const list=document.createElement("ul");
   for(const camera of contributors){const item=document.createElement("li");item.textContent=camera;const code=document.createElement("code");code.textContent=frame.views[camera].observation_id;item.append(code);list.append(item);}
   details.append(list);card.append(details);output.append(card);
  }
  for(const card of section.querySelectorAll(".camera-card"))card.classList.toggle("selected",selected.includes(card.dataset.camera));
 }
 for(const box of boxes)box.addEventListener("change",update);
 for(const button of section.querySelectorAll("button[data-preset]"))button.addEventListener("click",()=>{
  const preset=button.dataset.preset;
  for(const box of boxes)box.checked=preset==="all"||(preset==="east"&&["room_NE","room_SE"].includes(box.dataset.camera))||(preset==="west"&&["room_NW","room_SW"].includes(box.dataset.camera));
  update();
 });
 update();
}
'''
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="color-scheme" content="dark"><title>DanceMotion · Step 64 · Three-person attribution</title><style>' + style +
            '</style></head><body><main><header><p class="eyebrow">DanceMotion · Step 64</p>'
            '<h1>One target. Two different blockers.</h1><p class="intro">Three actors replaying two retained performances in one room, viewed by four fixed cameras. '
            'The two named material samples belong to dancer_003. The eastern views are blocked by different people; the western views provide measured exposure.</p>'
            '<div class="stats"><span>3 people</span><span>4 fixed cameras</span><span>3 original timestamps</span><span>12 native RGB images</span>'
            '<span>48 locked state + owner checks</span></div><nav class="links" aria-label="Evidence files">'
            '<a href="../../renders/capture_step64_smoke/index.html">Capture preview</a>'
            '<a href="../../data/attribution_step64/report.json">Experiment report</a>'
            '<a href="../../data/attribution_step64/catalog_proof.json">Supervisor coverage audit</a></nav></header>'
            '<div class="explanation"><p><strong>Overlay key:</strong> L = right lower-leg sample; T = upper-torso sample. '
            'A filled green dot means measured exposure. An amber ring marks an obstructed target at its original projected position, even when another surface appears there in RGB.</p>'
            '<p><strong>Western support changes:</strong> the torso sample is exposed in room_NW at frames 701 and 749, then in room_SW at frame 797. '
            'The leg sample is exposed in both western views throughout.</p>'
            '<p>Camera controls display stored material-exposure records and their observation identities. The separate Supervisor audit checks all '
            '16 camera subsets at each timestamp. Selecting cameras changes this coverage display; the original image measurements and complete world targets remain intact.</p></div>'
            '<noscript>JavaScript is disabled. All twelve images, overlays, and measured attribution tables remain available. Camera-selection controls require JavaScript.</noscript>' +
            ''.join(sections) + '<footer>Exposure refers to two persistent sampled material points. It is not joint visibility, dense visible body area, '
            'pixel detectability, or a model prediction. The experiment introduces no learned identity association, tracking, fusion, or coupled dynamics. '
            'Three sampled times do not establish exact continuous transition times.</footer></main>'
            '<script id="review-data" type="application/json">' + script_data + '</script><script>' + script + '</script></body></html>')
