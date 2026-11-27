"""An atlas of native RGB files with separate links to existing joint overlays."""
from __future__ import annotations

import html
import os


def review_html(plan, captures):
    escape = html.escape
    body = []
    for case in plan['cases']:
        annotations = captures[case['name']]
        images = {(image['source_frame'], image['camera_id']): image
                  for document in annotations for image in document['images']}
        reasons = {row['source_frame']: row for row in case['selection']['selected_existing_frames']}
        body.append('<section><h2>' + escape(case['trial']) + '</h2>'
                    '<p>One original physical performance. Four fixed views and one prescribed moving view at each selected state.</p>'
                    '<p><a href="../' + escape(case['paths']['fixed_capture']) + '/index.html">Fixed-camera joint overlays</a> · '
                    '<a href="../' + escape(case['paths']['moving_capture']) + '/index.html">Moving-camera joint overlays</a></p>')
        for frame, timestamp in zip(case['selected_source_frames'], case['selected_timestamps_seconds']):
            row = reasons[frame]
            body.append('<h3>Frame ' + str(frame) + ' · recorded t = ' + format(timestamp, '.15g') + ' s</h3>'
                        '<p class="caption">' + escape(row['selection_reason']) + '</p><div class="views">')
            for camera in plan['camera_order']:
                image = images[(frame, camera)]
                path = os.path.relpath(image['path'], 'renders/motion_step67').replace(os.sep, '/')
                label = camera + ' / ' + case['person_id']
                body.append('<figure><a href="' + escape(path, quote=True) + '">'
                            '<img loading="lazy" src="' + escape(path, quote=True) + '" alt="' + escape(label, quote=True) + '">'
                            '</a><figcaption>' + escape(label) + '</figcaption></figure>')
            body.append('</div>')
        body.append('</section>')
    return ('''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DanceMotion · Step67 · New motion atlas</title>
<style>
:root{color-scheme:dark;font-family:system-ui,sans-serif;background:#101820;color:#e9f0f6}
body{max-width:1800px;margin:auto;padding:22px}h1{font-size:1.8rem}h2{color:#92ddd0;margin-top:2.4rem}
h3{font-size:1rem;margin:1.5rem 0 .35rem}p{line-height:1.55;max-width:1100px}a{color:#92caff}
.note{background:#1d2a35;border-left:3px solid #d9b878;padding:14px 18px}.caption{color:#b8c8d6;font-size:.9rem;margin:.3rem 0 .6rem}
.views{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
figure{margin:0;background:#16242f;border:1px solid #344655;border-radius:7px;overflow:hidden}
figure:last-child{grid-column:1/-1;max-width:900px;width:100%;justify-self:center}
img{display:block;width:100%;height:auto}figcaption{padding:8px 12px;color:#c0d0dc;font-size:.85rem}
@media(max-width:750px){body{padding:12px}.views{grid-template-columns:1fr}figure:last-child{grid-column:auto}}
</style></head><body><h1>DanceMotion / Step67</h1>
<p>Two newly qualified arm-coordination performances, viewed through the established camera pipeline.</p>
<p class="note">These are sparse original timestamps, including a measured new-configuration witness and final rest.
The images are raw native RGB. The overlay viewers are separate. Projection labels do not establish visibility or learned pose detection.</p>
<p><a href="../../data/motion_step67/report.json">Native verification report</a> ·
<a href="../../data/motion_step67/plan.json">Source selection and camera plan</a></p>
''' + ''.join(body) + '''
<p class="note">Review the changed arm coordination, the starting and final resting poses, and agreement between the bodies and joint overlays.
The fifth camera moves along its declared path; the four room cameras retain their original calibration.
These related performances remain unassigned to training or evaluation splits.</p>
</body></html>''').encode()
