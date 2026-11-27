"""Constructed review-contract tests; no native scene evidence is fabricated."""

import copy
import json
import os
import re
import shutil
import subprocess
import unittest
from html.parser import HTMLParser

from dm64_review import review_html, validate_witnesses


FRAMES = [701, 749, 797]
CAMERAS = ["room_NE", "room_NW", "room_SW", "room_SE"]
ACTORS = ["dancer_001", "dancer_002", "dancer_003"]
JOINTS = ["joint_%02d" % index for index in range(32)]


def fixture():
    # A reduced material inventory keeps these schema tests small.  The real
    # frozen design supplies 1,242 samples; all tests retain 96 joints and the
    # full two-witness / three-time / four-camera claim matrix.
    samples = {f"surface_{actor}_{part}": {"owner_id": actor, "object_name": f"{actor}.part_{part}",
               "primitive": f"part_{part}", "object_part": "body", "local_triangle_index": part,
               "vertex_indices": [3 * part, 3 * part + 1, 3 * part + 2],
               "barycentric": [1/3, 1/3, 1/3], "selection_axes": [[1, 0, 0]]}
               for actor in ACTORS for part in range(2)}
    plan = {"schema": "dancemotion.material_surface_probe_plan.v1", "surface_endpoint_tolerance_m": 1e-7,
            "samples": samples}
    design = {"schema": "dancemotion.step64.three_person_experiment_design.v1", "source_frames": FRAMES[:],
              "fixed_camera_order": CAMERAS[:], "instances": {"instances": [{"id": actor} for actor in ACTORS]},
              "expected_counts": {"persistent_surface_samples": 6, "surface_queries": 72,
                 "joint_targets_per_world_timestamp": 96, "joint_projections_and_queries": 1152,
                 "new_native_rgb_images": 12, "native_mesh_snapshots": 3}, "witnesses": []}
    for index, label in enumerate(("right_lower_leg", "upper_torso")):
        sid = f"surface_dancer_003_{index}"
        expected = {}
        for frame in FRAMES:
            expected[str(frame)] = {}
            for camera in CAMERAS:
                if camera == "room_NE":
                    state, owner = "occluded_other_dancer", "dancer_002"
                elif camera == "room_SE":
                    state, owner = "occluded_other_dancer", "dancer_001"
                elif index == 1 and ((frame in (701, 749) and camera == "room_SW") or
                                     (frame == 797 and camera == "room_NW")):
                    state, owner = "occluded_same_part", "dancer_003"
                else:
                    state, owner = "exposed_sample", "dancer_003"
                expected[str(frame)][camera] = {"state": state, "first_owner_id": owner}
        design["witnesses"].append({"label": label, "sample_id": sid, "material_address": copy.deepcopy(samples[sid]),
                                    "required_native_records": expected})
    measurements = {}
    images = []
    truth = []
    for frame in FRAMES:
        timestamp = (frame - 1) / 100.0
        measurement = {"schema": "dancemotion.oracle_view_evidence.v1", "source_frame": frame,
                       "time_seconds": timestamp, "world_sample_id": f"world_{frame}", "views": {}}
        for camera in CAMERAS:
            material = {}
            for sid, sample in samples.items():
                state, owner = "exposed_sample", sample["owner_id"]
                for lock in design["witnesses"]:
                    if lock["sample_id"] == sid:
                        required = lock["required_native_records"][str(frame)][camera]
                        state, owner = required["state"], required["first_owner_id"]
                material[sid] = {"state": state, "hit": {"owner_id": owner}, "domain_status": "query",
                                 "endpoint_competitor": None,
                                 "projection": {"pixel_xy": [100.0, 200.0], "in_image": True, "within_clip": True}}
            measurement["views"][f"view_{frame}_{camera}"] = {
                "camera_id": camera, "observation_id": f"obs_{frame}_{camera}", "surface_samples": material,
                "joint_queries": [{"person_id": actor, "joint": joint, "source_frame": frame}
                                  for actor in ACTORS for joint in JOINTS]}
            images.append({"source_frame": frame, "camera_id": camera, "time_seconds": timestamp,
                           "path": f"renders/capture_step64_smoke/{camera}_{frame:06d}.png",
                           "file": {"width": 1280, "height": 720},
                           "people": [{"id": actor} for actor in ACTORS]})
        measurements[frame] = measurement
        truth.append({"source_frame": frame, "people": [{"id": actor,
                      "joints_world_m": {joint: [0, 0, 0] for joint in JOINTS}} for actor in ACTORS]})
    annotations = {"status": "CAPTURE_RENDER_COMPLETE", "images": images, "frames": truth}
    proof = {"status": "THREE_PERSON_CATALOG_COVERAGE_VERIFIED", "frame_count": 3,
             "subset_count": 48, "observation_count": 12}
    return design, plan, measurements, annotations, proof


class LockedWitnessTests(unittest.TestCase):
    def setUp(self):
        self.design, self.plan, self.measurements, self.annotations, self.proof = fixture()

    def validate(self):
        return validate_witnesses(self.design, self.plan, self.measurements)

    def record(self, frame=701, camera="room_NE", witness=0):
        sid = self.design["witnesses"][witness]["sample_id"]
        return self.measurements[frame]["views"][f"view_{frame}_{camera}"]["surface_samples"][sid]

    def test_full_frozen_claim_matrix_and_owner_inventories(self):
        report = self.validate()
        self.assertEqual(report["status"], "LOCKED_WITNESSES_VERIFIED")
        self.assertEqual(report["locked_observation_records"], 24)
        self.assertEqual(report["locked_state_checks"], 24)
        self.assertEqual(report["locked_first_owner_checks"], 24)
        self.assertEqual(report["locked_scalar_checks"], 48)
        # Two samples * three times * four cameras = 24 records, each with both
        # its state and its first-owner identity checked (48 scalar claims).
        self.assertEqual(report["observation_count"], 12)
        self.assertEqual(report["joint_query_count"], 1152)
        self.assertEqual(report["material_samples_by_actor"], {actor: 2 for actor in ACTORS})
        for row in report["frames"]:
            self.assertEqual(row["complete_joint_target_count"], 96)
            leg, torso = row["witnesses"]
            self.assertEqual(leg["exposed_camera_ids"], ["room_NW", "room_SW"])
            self.assertEqual(torso["exposed_camera_ids"], ["room_SW"] if row["source_frame"] == 797 else ["room_NW"])

    def test_every_state_claim_is_enforced(self):
        original = copy.deepcopy(self.measurements)
        for frame in FRAMES:
            for camera in CAMERAS:
                for witness in range(2):
                    with self.subTest(frame=frame, camera=camera, witness=witness):
                        self.measurements = copy.deepcopy(original)
                        record = self.record(frame, camera, witness)
                        record["state"] = "boundary_unresolved"
                        with self.assertRaises(ValueError): self.validate()

    def test_every_first_owner_claim_is_enforced(self):
        original = copy.deepcopy(self.measurements)
        for frame in FRAMES:
            for camera in CAMERAS:
                for witness in range(2):
                    with self.subTest(frame=frame, camera=camera, witness=witness):
                        self.measurements = copy.deepcopy(original)
                        self.record(frame, camera, witness)["hit"]["owner_id"] = "wrong_person"
                        with self.assertRaises(ValueError): self.validate()

    def test_locked_address_cannot_change_or_be_substituted(self):
        sid = self.design["witnesses"][0]["sample_id"]
        self.plan["samples"][sid]["vertex_indices"] = [90, 91, 92]
        with self.assertRaises(ValueError): self.validate()
        self.design, self.plan, self.measurements, _, _ = fixture()
        sid = self.design["witnesses"][0]["sample_id"]
        self.plan["samples"]["replacement_sample"] = self.plan["samples"].pop(sid)
        with self.assertRaises(ValueError): self.validate()

    def test_extra_plan_metadata_does_not_change_locked_address(self):
        sid = self.design["witnesses"][0]["sample_id"]
        self.plan["samples"][sid]["description"] = "Additional provenance metadata"
        self.assertEqual(self.validate()["status"], "LOCKED_WITNESSES_VERIFIED")

    def test_material_evidence_must_cover_every_actor(self):
        first = self.measurements[701]["views"]["view_701_room_NE"]["surface_samples"]
        del first["surface_dancer_001_0"]
        with self.assertRaises(ValueError): self.validate()
        self.design, self.plan, self.measurements, _, _ = fixture()
        self.plan["samples"]["surface_dancer_001_0"]["owner_id"] = "dancer_002"
        with self.assertRaises(ValueError): self.validate()

    def test_joint_queries_must_retain_32_distinct_joints_for_each_actor(self):
        queries = self.measurements[701]["views"]["view_701_room_NE"]["joint_queries"]
        queries[-1]["person_id"] = "dancer_002"
        with self.assertRaises(ValueError): self.validate()
        self.design, self.plan, self.measurements, _, _ = fixture()
        queries = self.measurements[701]["views"]["view_701_room_NE"]["joint_queries"]
        queries[-1]["joint"] = queries[-2]["joint"]
        with self.assertRaises(ValueError): self.validate()

    def test_observation_camera_frame_and_time_identity(self):
        self.measurements[701]["views"]["view_701_room_NW"]["observation_id"] = "obs_701_room_NE"
        with self.assertRaises(ValueError): self.validate()
        self.design, self.plan, self.measurements, _, _ = fixture()
        self.measurements[701]["views"]["view_701_room_NW"]["camera_id"] = "room_NE"
        with self.assertRaises(ValueError): self.validate()
        self.design, self.plan, self.measurements, _, _ = fixture()
        self.measurements["701"] = self.measurements.pop(701)
        with self.assertRaises(ValueError): self.validate()
        self.design, self.plan, self.measurements, _, _ = fixture()
        self.measurements[749]["time_seconds"] = self.measurements[701]["time_seconds"]
        with self.assertRaises(ValueError): self.validate()

    def test_projection_and_exposed_endpoint_must_be_resolved(self):
        self.record()["projection"]["pixel_xy"][0] = float("nan")
        with self.assertRaises(ValueError): self.validate()
        self.design, self.plan, self.measurements, _, _ = fixture()
        self.record(camera="room_NW")["endpoint_competitor"] = {"owner_id": "dancer_001"}
        with self.assertRaises(ValueError): self.validate()


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []
        self.svg_count = 0
        self.checkbox_count = 0
        self.scripts = []
        self.current_script = None

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if tag == "img": self.images.append(attrs)
        if tag == "svg": self.svg_count += 1
        if tag == "input" and attrs.get("type") == "checkbox": self.checkbox_count += 1
        if tag == "script": self.current_script = {"attributes": attrs, "text": ""}

    def handle_data(self, data):
        if self.current_script is not None: self.current_script["text"] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.scripts.append(self.current_script)
            self.current_script = None


class ReviewPageTests(unittest.TestCase):
    def setUp(self):
        self.design, self.plan, self.measurements, self.annotations, self.proof = fixture()

    def page(self, report=None):
        if report is None:
            report = validate_witnesses(self.design, self.plan, self.measurements)
        return review_html(self.annotations, self.measurements, self.plan, self.design, report, self.proof)

    def test_twelve_original_images_overlays_controls_and_truth(self):
        page = self.page()
        parser = PageParser(); parser.feed(page)
        self.assertEqual(len(parser.images), 12)
        self.assertEqual(parser.svg_count, 12)
        self.assertEqual(parser.checkbox_count, 12)
        self.assertTrue(all(image["src"].startswith("../../renders/capture_step64_smoke/") for image in parser.images))
        self.assertTrue(all(image.get("alt") for image in parser.images))
        self.assertIn("3 people · 96 joints", page)
        self.assertIn("projected position", page)
        self.assertIn("not joint visibility", page)
        self.assertIn("catalog_proof.json", page)
        data = json.loads(parser.scripts[0]["text"])
        self.assertEqual(len(data["frames"]), 3)
        for frame in data["frames"]:
            for camera, view in frame["views"].items():
                self.assertEqual(view["observation_id"], f'obs_{frame["source_frame"]}_{camera}')

    def test_script_data_and_html_labels_are_escaped(self):
        payload = '</script><script>alert("bad")</script>&\u2028'
        self.design["witnesses"][0]["label"] = payload
        page = self.page()
        self.assertNotIn('<script>alert("bad")</script>', page)
        parser = PageParser(); parser.feed(page)
        self.assertEqual(len(parser.scripts), 2)
        self.assertEqual(json.loads(parser.scripts[0]["text"])["witnesses"][0]["label"], payload)

    def test_report_binding_prevents_showing_other_measurements(self):
        report = validate_witnesses(self.design, self.plan, self.measurements)
        self.measurements[701]["views"]["view_701_room_NE"]["observation_id"] = "replacement"
        with self.assertRaises(ValueError): self.page(report)

    def test_missing_world_targets_and_catalog_audit_are_rejected(self):
        self.annotations["frames"][0]["people"].pop()
        with self.assertRaises(ValueError): self.page()
        self.design, self.plan, self.measurements, self.annotations, self.proof = fixture()
        self.proof["subset_count"] = 47
        with self.assertRaises(ValueError): self.page()

    def test_image_reference_cannot_escape_or_be_an_external_uri(self):
        for path in ("../outside.png", "renders/../../outside.png", "https://invalid/image.png", "renders/a.png?query=1"):
            with self.subTest(path=path):
                self.annotations["images"][0]["path"] = path
                with self.assertRaises(ValueError): self.page()

    def test_actual_javascript_selection_behaviour(self):
        node = shutil.which("node") or os.environ.get("CODEX_PRIMARY_RUNTIME_NODE")
        if not node or not os.path.isfile(node):
            self.skipTest("Node is unavailable; Python review contracts still run")
        parser = PageParser(); parser.feed(self.page())
        payload = parser.scripts[0]["text"]
        script = parser.scripts[1]["text"]
        harness = r'''
const vm=require("node:vm");const assert=require("node:assert/strict");
const input=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
class Element{constructor(tag){this.tag=tag;this.children=[];this.textContent="";this.dataset={};this.callbacks={};this.classList={toggle:()=>{}};}append(...x){this.children.push(...x);}replaceChildren(...x){this.children=x;}addEventListener(name,f){this.callbacks[name]=f;}}
const frames=JSON.parse(input.payload).frames;const sections={};
for(const frame of frames){const boxes=frame.camera_order.map(camera=>{const b=new Element("input");b.checked=true;b.dataset.camera=camera;return b;});const buttons=["all","east","west","none"].map(preset=>{const b=new Element("button");b.dataset.preset=preset;return b;});const output=new Element("div");const cards=frame.camera_order.map(camera=>{const c=new Element("figure");c.dataset.camera=camera;return c;});sections["frame-"+frame.source_frame]={boxes,buttons,output,querySelectorAll:s=>s.startsWith("input")?boxes:s.startsWith("button")?buttons:cards,querySelector:()=>output};}
const document={getElementById:id=>id==="review-data"?{textContent:input.payload}:sections[id],createElement:tag=>new Element(tag)};
vm.runInNewContext(input.script,{document});
const text=e=>e.textContent+e.children.map(text).join("\n");
for(const frame of frames){const section=sections["frame-"+frame.source_frame];const click=preset=>section.buttons.find(b=>b.dataset.preset===preset).callbacks.click();
assert.equal(section.output.children.length,2);let all=text(section.output);assert(all.includes("obs_"+frame.source_frame+"_room_NW"));assert(all.includes("obs_"+frame.source_frame+"_room_SW"));
click("east");let east=text(section.output);assert.equal((east.match(/No selected camera exposes/g)||[]).length,2);assert(!east.includes("obs_"));
click("none");assert(section.boxes.every(b=>!b.checked));assert.equal((text(section.output).match(/No selected camera exposes/g)||[]).length,2);
click("west");let torso=text(section.output.children[1]);const expected=frame.source_frame===797?"room_SW":"room_NW";const excluded=frame.source_frame===797?"room_NW":"room_SW";assert(torso.includes("obs_"+frame.source_frame+"_"+expected));assert(!torso.includes("obs_"+frame.source_frame+"_"+excluded));
assert(text(section.output).includes("complete simulator target remains available"));
}
process.stdout.write("ALL_CAMERA_SELECTION_CHECKS_PASSED\n");
'''
        result = subprocess.run([node, "-e", harness], input=json.dumps({"payload": payload, "script": script}),
                                text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ALL_CAMERA_SELECTION_CHECKS_PASSED", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
