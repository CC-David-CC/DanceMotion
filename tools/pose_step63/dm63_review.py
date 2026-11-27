"""Static diagnostic atlas over the original native PNGs; no image mutation."""
from __future__ import annotations

import html
import os
from pathlib import PurePosixPath


def review_html(plan, captures):
    cards = []
    for case in plan['cases']:
        name = case['name']
        cap = captures[name]
        frames = {frame['source_frame']: frame for frame in cap['frames']}
        novelty = {row['source_frame']: row for row in case['atlas']['selection_order']}
        coverage = case['atlas']['coverage']
        cards.append('<section><h2>' + html.escape(case['trial']) + '</h2>'
                     '<p>Actor ' + html.escape(case['person_id']) + '; original placement retained. '
                     'Six sampled poses, one original performance. '
                     'Each row contains four synchronized views of one source state.</p>'
                     '<p class="metadata">Coverage statistics and complete provenance: '
                     '<a href="../../data/pose_step63/' + name + '_coverage.json">' + name + '_coverage.json</a> · '
                     '<a href="../' + case['paths']['capture'] + '/index.html">existing capture overlays</a></p>')
        for source_frame in case['selected_source_frames']:
            source = frames[source_frame]
            cards.append('<h3>Frame ' + str(source_frame) + ' · recorded t = '
                         + format(source['time_seconds'], '.12g') + ' s</h3><div class="views">')
            for camera in plan['camera_order']:
                image = next(item for item in cap['images']
                             if item['source_frame'] == source_frame and item['camera_id'] == camera)
                relative = os.path.relpath(image['path'], 'renders/pose_step63').replace(os.sep, '/')
                label = html.escape(camera + ' / ' + case['person_id'])
                cards.append('<figure><a href="' + html.escape(relative, quote=True) + '">'
                             '<img loading="lazy" src="' + html.escape(relative, quote=True) + '" alt="' + label + '">'
                             '</a><figcaption>' + label + '</figcaption></figure>')
            cards.append('</div>')
        cards.append('</section>')
    text = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DanceMotion · Step 63 · Pose atlas</title>
<style>
:root{color-scheme:dark;font-family:system-ui,sans-serif;background:#111820;color:#e8eef3}
body{max-width:1600px;margin:auto;padding:22px}h1{font-size:1.65rem;margin:.4rem 0}
h2{color:#8bd9cf;margin-top:2rem}h3{font-size:1rem;font-weight:550;margin:1.5rem 0 .5rem}
p{line-height:1.55;max-width:1000px}a{color:#87c9ff}.note{padding:14px 18px;border-left:3px solid #d7b96c;background:#202931}
.metadata{font-size:.9rem;color:#bac7d2}.views{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
figure{margin:0;border:1px solid #34414c;border-radius:6px;overflow:hidden;background:#17222a}
img{display:block;width:100%;height:auto}figcaption{padding:7px 10px;font-size:.82rem;color:#bac7d2}
@media(max-width:720px){body{padding:12px}.views{grid-template-columns:1fr}}
</style></head><body><h1>DanceMotion / Step 63</h1><p>Single-dancer pose atlas from accepted recorded motion.</p>
<p class="note">These are sparse, original timestamps selected for pose coverage. They are not a video, new choreography,
independent training episodes, or measured visibility labels. Each case contains one dancer. The existing capture viewer
provides optional joint overlays; these atlas images remain raw native RGB.</p>
<p><a href="../../data/pose_step63/report.json">Verified native report</a> ·
<a href="../../data/pose_step63/plan.json">Selection, source bindings, and experiment plan</a></p>
'''+''.join(cards)+'''<p class="note">Review the range of limb arrangements, whether the displayed body matches its overlays,
and which cameras conceal parts of the body. No numerical success marker is a substitute for this new visual inspection.
Do not repeat the already accepted Step 62 inspection.</p></body></html>'''
    return text.encode('utf-8')
