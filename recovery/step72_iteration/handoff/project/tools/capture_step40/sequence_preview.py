"""Offline synchronized preview derived from the verified camera/sample mapping."""
import html
import json
from pathlib import Path


def preview_html(manifest):
    schedule = manifest['capture_schedule']
    cameras = manifest['camera_order']
    by_key = {(i['source_frame'],i['camera_id']):i for i in manifest['images']}
    frames = []
    for sample in schedule['samples']:
        images=[]
        for camera in cameras:
            image = by_key[(sample['source_frame'],camera)]
            images.append({'camera_id':camera, 'source_frame':image['source_frame'],
                           'time_seconds':image['time_seconds'], 'filename':Path(image['path']).name,
                           'people':image['people']})
        frames.append({**sample, 'images':images})
    width,height=manifest['render_settings']['resolution']
    view = {'frames':frames, 'cameras':cameras, 'fps':schedule['presentation_fps'],
            'width':width, 'height':height,'edges':manifest['skeleton_edges']}
    if manifest.get('recording_instances') is not None:
        view['recording_instances'] = manifest['recording_instances']
    # Script content is JSON data, escaped even though identifiers are validated.
    data=json.dumps(view,allow_nan=False,separators=(',',':')).replace('<','\\u003c').replace('&','\\u0026')
    panels=''.join(f'<article><header>{html.escape(c)} <a id="raw-{i}" href="#">Original PNG</a></header>'
                   f'<canvas id="view-{i}" width="{width}" height="{height}" aria-label="{html.escape(c)}"></canvas></article>'
                   for i,c in enumerate(cameras))
    js=(Path(__file__).parent/'sequence_player.js').read_text()
    text='''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DanceMotion · synchronized camera sequence</title>
<style>
body{margin:20px;font:15px system-ui,sans-serif;background:#111b23;color:#edf2f6}
h1{font-size:24px;margin-bottom:8px}p{max-width:1100px;line-height:1.5}
.controls{display:flex;align-items:center;flex-wrap:wrap;gap:12px;padding:12px;background:#20313e}
button,select{font:inherit;padding:7px 12px}input[type=range]{flex:1;min-width:200px}
main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:14px}
article{background:#20313e;padding:8px}header{display:flex;justify-content:space-between;margin-bottom:6px}
canvas{display:block;width:100%;height:auto}a{color:#a6e2ff}#status{font-family:monospace;overflow-wrap:anywhere}
@media(max-width:650px){main{grid-template-columns:1fr}body{margin:10px}}</style>
<h1>Four cameras · one recorded clock</h1>
<p>The same original sample is displayed in every panel. Overlays are geometric joint projections,
<strong>not detected or visible landmarks</strong>. Raw PNGs are unchanged. No interpolation or inferred visibility.
Playback is a display aid; scrub for exact sample inspection. The replay boundary is not continuous physical motion.</p>
<div class="controls"><button id="play" data-control disabled>Play</button>
<button id="previous" data-control disabled>Previous</button><button id="next" data-control disabled>Next</button>
<input id="scrub" type="range" min="0" max="COUNT" value="0" step="1" data-control disabled aria-label="Shared sample">
<label>Speed <select id="speed" data-control disabled><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label>
<label><input id="overlay" type="checkbox" checked data-control disabled> Geometric overlay</label>
<label><input id="loop" type="checkbox" data-control disabled> Loop replay</label></div>
<p id="status" role="status">Loading images…</p><main>PANELS</main>
<script id="sequence-data" type="application/json">DATA</script><script>PLAYER</script></html>'''
    return text.replace('COUNT',str(len(frames)-1)).replace('PANELS',panels).replace('DATA',data).replace('PLAYER',js).encode()
