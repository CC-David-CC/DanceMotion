#!/usr/bin/env python3
"""Metadata-only HTML join/link check; this is not a new visual verification.

The real Step65 documents establish the image field names and path convention.
New slots are explicitly marked, minimal metadata fixtures. No native witness,
physical state, image contents, PNG, or simulated capture receipt is fabricated.
Generated HTML is parsed only in memory and is not published as a review page.
"""
from __future__ import annotations

import hashlib
from html.parser import HTMLParser
import importlib
import json
from pathlib import Path
import posixpath
import sys
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
PACKAGE = WORKSPACE / "work/step67_package"
PLAN = PACKAGE / "evidence/actual_source_plan.json"
OLD_ROOT = WORKSPACE / "work/step65_return"
FIXTURE_KIND = "EXPLICIT_METADATA_ONLY_REVIEW_JOIN_FIXTURE_NOT_NATIVE_EVIDENCE"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def resolve_link(relative):
    require(not relative.startswith(("/", "http:", "https:", "data:")), "Unexpected external/absolute link")
    return posixpath.normpath(posixpath.join("renders/motion_step67", relative))


class AtlasParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.sections = []
        self.section = self.grid = self.figure = None
        self.text_tag = None
        self.text_parts = []
        self.pending_heading = self.pending_caption = None
        self.anchors = []
        self.images = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "section":
            self.section = {"title": None, "grids": []}
            self.sections.append(self.section)
        if tag in ("h2", "h3", "figcaption") or (tag == "p" and attrs.get("class") == "caption"):
            self.text_tag = tag
            self.text_parts = []
        if tag == "div" and attrs.get("class") == "views":
            self.grid = {"heading": self.pending_heading, "reason": self.pending_caption, "figures": []}
            require(self.section is not None, "Image grid outside a source section")
            self.section["grids"].append(self.grid)
        if tag == "figure":
            require(self.grid is not None, "Figure outside a state grid")
            self.figure = {"href": None, "image": None, "caption": None}
        if tag == "a":
            self.anchors.append(attrs["href"])
            if self.figure is not None:
                self.figure["href"] = attrs["href"]
        if tag == "img":
            require(self.figure is not None, "Raw image outside a figure")
            self.figure["image"] = attrs
            self.images.append(attrs)

    def handle_data(self, data):
        if self.text_tag is not None:
            self.text_parts.append(data)

    def handle_endtag(self, tag):
        if self.text_tag == tag:
            value = "".join(self.text_parts)
            if tag == "h2":
                self.section["title"] = value
            elif tag == "h3":
                self.pending_heading = value
            elif tag == "p":
                self.pending_caption = value
            else:
                self.figure["caption"] = value
            self.text_tag = None
            self.text_parts = []
        if tag == "figure":
            self.grid["figures"].append(self.figure)
            self.figure = None
        elif tag == "div":
            self.grid = None
        elif tag == "section":
            self.section = None


def main():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(PACKAGE))
    sys.path.insert(0, str(WORKSPACE / "work/step67_test_project/tools/capture_step40"))
    review = importlib.import_module("dm67_review")
    capture = importlib.import_module("capture_core")
    watched = {PLAN, PACKAGE / "dm67_review.py", Path(capture.__file__).resolve()}
    before = {path: path.read_bytes() for path in watched}
    plan = json.loads(before[PLAN])
    require(digest(before[PLAN]) == "fe64f6d017fe877fba910c0db39a79437c8f8f16e93de0c075f17f31fcc64f88",
            "Actual-source plan changed")
    schemas = {}
    with ZipFile(WORKSPACE / "upload/crowd_step65_return.zip") as archive:
        for label in ("fixed", "moving"):
            relative = "data/capture_step65_" + label + "/annotations.json"
            raw = (OLD_ROOT / relative).read_bytes()
            require(raw == archive.read(relative), "Old annotation bytes differ from the genuine return")
            document = json.loads(raw)
            for image in document["images"]:
                require({"source_frame", "camera_id", "path", "time_seconds"} <= set(image),
                        "Genuine image field schema differs")
                require(image["path"] == capture.image_relative(document["output_name"], image["camera_id"],
                        image["source_frame"], camera_order=document["camera_order"]),
                        "Genuine image path differs from the shared production filename convention")
            schemas[label] = {"annotation_sha256": digest(raw), "schema": document["schema"],
                              "genuine_images_checked": len(document["images"]),
                              "image_fields": list(document["images"][0])}
    fixtures = {}
    expected_images = {}
    for case in plan["cases"]:
        documents = []
        for label, cameras in (("fixed", plan["camera_order"][:4]), ("moving", plan["camera_order"][4:])):
            images = []
            for frame, timestamp in zip(case["selected_source_frames"], case["selected_timestamps_seconds"]):
                for camera in cameras:
                    path = capture.image_relative(case["paths"][label + "_capture"], camera, frame, camera_order=cameras)
                    # Exactly the real consumed field names, with no invented
                    # file hashes, native witnesses, physical state or pixels.
                    image = {"source_frame": frame, "camera_id": camera, "path": path, "time_seconds": timestamp}
                    images.append(image)
                    expected_images[(case["name"], frame, camera)] = path
            documents.append({"fixture_kind": FIXTURE_KIND, "source_annotation_schema": schemas[label]["schema"],
                              "images": list(reversed(images))})
        # Deliberately reverse both document and row order: the review must join
        # by (source_frame, camera_id), not depend on incidental list position.
        fixtures[case["name"]] = list(reversed(documents))
    html_bytes = review.review_html(plan, fixtures)
    require(isinstance(html_bytes, bytes), "Review did not return HTML bytes")
    parser = AtlasParser()
    text = html_bytes.decode("utf-8")
    parser.feed(text); parser.close()
    require(len(parser.sections) == 2 and len(parser.images) == 60, "Wrong source-section/raw-image count")
    require(len({image["src"] for image in parser.images}) == 60, "Raw image slots repeat a path")
    require("figure:last-child{grid-column:1/-1;" in text, "Separate fifth-camera layout changed")
    verified_states = []
    for section, case in zip(parser.sections, plan["cases"]):
        require(section["title"] == case["trial"] and len(section["grids"]) == 6, "Source grouping changed")
        reasons = {row["source_frame"]: row["selection_reason"] for row in case["selection"]["selected_existing_frames"]}
        for grid, frame, timestamp in zip(section["grids"], case["selected_source_frames"], case["selected_timestamps_seconds"]):
            expected_heading = "Frame " + str(frame) + " · recorded t = " + format(timestamp, ".15g") + " s"
            require(grid["heading"] == expected_heading and grid["reason"] == reasons[frame],
                    "Source frame/time/reason display differs")
            require(len(grid["figures"]) == 5, "A selected state lacks a camera view")
            for figure, camera in zip(grid["figures"], plan["camera_order"]):
                image = figure["image"]
                expected = expected_images[(case["name"], frame, camera)]
                label = camera + " / " + case["person_id"]
                require(resolve_link(image["src"]) == expected and figure["href"] == image["src"],
                        "Raw image src/anchor points at the wrong slot")
                require(image["alt"] == figure["caption"] == label, "Camera/person labeling differs")
            require(grid["figures"][-1]["caption"].startswith("camera_sweep_001 / "), "Moving view is not the distinct fifth slot")
            verified_states.append({"case": case["name"], "source_frame": frame,
                                    "native_time_s": timestamp, "displayed_heading": grid["heading"],
                                    "reason": grid["reason"]})
    expected_overlay_paths = {"renders/" + case["paths"][kind + "_capture"] + "/index.html"
                              for case in plan["cases"] for kind in ("fixed", "moving")}
    actual_overlay_paths = {resolve_link(href) for href in parser.anchors if href.endswith("/index.html")}
    require(actual_overlay_paths == expected_overlay_paths, "Separate fixed/moving overlay links differ")
    require({resolve_link(href) for href in parser.anchors if href.endswith(".json")}
            == {"data/motion_step67/report.json", "data/motion_step67/plan.json"}, "Report/plan relative links differ")
    require(len(parser.anchors) == 66, "Unexpected image/overlay/evidence link inventory")
    require(all(path.read_bytes() == raw for path, raw in before.items()), "Source changed during HTML test")
    result = {"schema": "dancemotion.step67.review_html_metadata_test.v1",
              "status": "REVIEW_HTML_METADATA_JOINS_AND_LINKS_VERIFIED",
              "scope": __doc__, "fixture_kind": FIXTURE_KIND,
              "real_schema_inputs": schemas,
              "source_sha256": {str(path.relative_to(WORKSPACE)): digest(raw) for path, raw in before.items()},
              "source_files_unchanged": True,
              "html_examined_in_memory_sha256": digest(html_bytes),
              "source_sections": 2, "selected_state_grids": 12,
              "raw_image_slots": 60, "unique_raw_image_paths": 60,
              "fixed_camera_slots": 48, "moving_camera_slots": 12,
              "separate_overlay_links": 4, "plan_and_report_links": 2,
              "joins_verified_with_reversed_input_order": True,
              "raw_image_path_field": "path",
              "all_relative_links_resolve_to_expected_project_paths": True,
              "moving_camera_is_separate_fifth_view": True,
              "source_time_display": "Original native timestamps formatted for text with .15g; no annotation clocks altered.",
              "verified_state_labels": verified_states,
              "html_published": False, "pngs_created": 0, "native_render_evidence_created": False,
              "new_visual_verification_performed": False, "passed": True,
              "test_script_sha256": digest(Path(__file__).read_bytes())}
    with (HERE / "review_metadata_check.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(result["status"] + " slots=60 moving=12 native_renders=0", flush=True)


if __name__ == "__main__":
    main()
