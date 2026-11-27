'use strict';
// Exercise the actual returned review API against independently computed sets.
// This does not launch a browser or validate image-loading event sequencing.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

const [root, output] = process.argv.slice(2);
if (!root || !output) throw new Error('Usage: node audit_viewer.cjs RETURN_DIR OUTPUT_JSON');
const html = fs.readFileSync(path.join(root, 'renders/framing_step62/index.html'), 'utf8');
const data = JSON.parse(html.match(/<script id="DATA" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const api = require(path.resolve(root, 'renders/framing_step62/review.js'));

function* permutations(items) {
  if (!items.length) { yield []; return; }
  for (let i = 0; i < items.length; i++) {
    for (const tail of permutations(items.filter((_, j) => j !== i))) yield [items[i], ...tail];
  }
}

let subsets = 0, orderedSelections = 0, sampleAttributions = 0, jointDomainChecks = 0;
for (const frame of data.frames) {
  const frozen = JSON.stringify(frame);
  const beforeSamples = JSON.stringify(data.samples);
  for (let mask = 0; mask < 1 << data.camera_order.length; mask++) {
    const selected = data.camera_order.filter((_, i) => (mask & (1 << i)) !== 0);
    const expected = {};
    for (const sid of Object.keys(data.samples)) {
      expected[sid] = frame.views
        .filter(v => selected.includes(v.camera_id) && v.surface_samples[sid].state === 'exposed_sample')
        .map(v => v.camera_id).sort();
    }
    for (const order of permutations(selected)) {
      assert.deepEqual(api.coverage(frame, order, data.samples), expected);
      const chosen = api.selectedViews(frame, order);
      assert.equal(chosen.length, selected.length);
      assert.deepEqual(chosen.map(v => v.camera_id).sort(), selected.slice().sort());
      orderedSelections++;
      sampleAttributions += Object.keys(data.samples).length;
    }
    subsets++;
  }
  for (const view of frame.views) {
    for (const person of view.people) for (const projection of Object.values(person.joints)) {
      const [x, y] = projection.pixel_xy;
      const expected = projection.within_clip && projection.in_image && Number.isFinite(x) && Number.isFinite(y)
        && x >= 0 && x < view.width && y >= 0 && y < view.height;
      assert.equal(api.inImage(projection, view.width, view.height), expected);
      jointDomainChecks++;
    }
  }
  assert.equal(JSON.stringify(frame), frozen);
  assert.equal(JSON.stringify(data.samples), beforeSamples);
}
const result = {
  schema: 'dancemotion.step62.viewer_api_audit.v1',
  status: 'RETURNED_VIEWER_API_CHECKS_PASSED',
  camera_subsets_including_empty: subsets,
  ordered_camera_selections_including_empty: orderedSelections,
  attributed_material_sample_checks: sampleAttributions,
  joint_domain_checks: jointDomainChecks,
  source_evidence_mutated: false,
  limitations: ['Actual returned exported JavaScript API executed in Node; no browser interaction or asynchronous image-loading test.'],
};
fs.writeFileSync(output, JSON.stringify(result, null, 2) + '\n');
console.log(JSON.stringify(result, null, 2));
