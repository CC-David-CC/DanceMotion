"""Compare lighting captures through the shared geometric verifier. No rendering."""
from __future__ import annotations
import copy,hashlib,html,json,posixpath,struct,zlib
from pathlib import Path
from common import require,safe,sha,encoded,digest
PROFILES=('single_small','single_soft','neutral')
FRAMES=(401,751,1101)


def compare_labels(manifests):
    require(tuple(manifests)==PROFILES,'Lighting comparison inventory/order changed')
    from stage_lighting import lighting_spec
    for label in ('single_soft','neutral'):
        req=manifests[label].get('capture_lighting',{})
        require(req.get('id')==label and req.get('lighting')==lighting_spec(label),'Wrong declared lighting condition: '+label)
    base=manifests['single_small']
    fields=('source_manifest','inspection_report','blend_file','source_sample_count','source_fps',
            'selected_source_frames','camera_order','joint_names','skeleton_edges','cameras','frames',
            'recording_instances','capture_schedule','render_settings')
    require(base['selected_source_frames']==list(FRAMES),'Changed comparison samples')
    require(len(base['images'])==12,'Expected twelve baseline images')
    for label,m in manifests.items():
        for key in fields:require(m[key]==base[key],f'Lighting changed geometric/calibration/render field {key}: {label}')
        require(len(m['images'])==12,'Incomplete illumination capture: '+label)
        for a,b in zip(base['images'],m['images']):
            for key in ('source_frame','time_seconds','camera_id','people'):
                require(a[key]==b[key],f'Cross-lighting {key} differs: {label}')
            aw,bw=a['native_witness'],b['native_witness']
            for key in ('active_camera','source_frame','frame_subframe','camera_signature','scene_snapshot_before','scene_snapshot_after','projected_joint_pixels'):
                require(aw[key]==bw[key],f'Cross-lighting evaluated scene differs: {key}/{label}')
    # New captures measure actual shader values, not just material names.
    soft=manifests['single_soft'];neutral=manifests['neutral']
    for a,b in zip(soft['images'],neutral['images']):
        require(a['native_witness']['materials_before']==b['native_witness']['materials_before'],
                'Material values differ between new lighting captures')
    return {'same_people_poses_times_calibrations_and_projections':True,
            'same_evaluated_nonlighting_snapshots':True,'same_render_and_color_settings':True,
            'new_capture_material_signatures_equal':True,
            'image_records':36,'unique_camera_time_label_sets':12,
            'joint_projections_per_condition':sum(len(p['joints']) for i in base['images'] for p in i['people'])}


def decode_rgb(path,core):
    """Unfilter the already validated noninterlaced RGB8 PNG; stdlib only."""
    info=core.png_info(path,(1280,720));raw=Path(path).read_bytes();pos=8;compressed=[]
    while pos<len(raw):
        n=struct.unpack('>I',raw[pos:pos+4])[0];k=raw[pos+4:pos+8]
        if k==b'IDAT':compressed.append(raw[pos+8:pos+8+n])
        pos+=n+12
    w,h=info['width'],info['height'];stride=3*w
    obj=zlib.decompressobj();data=obj.decompress(b''.join(compressed),h*(stride+1)+1)
    require(len(data)==h*(stride+1) and obj.eof and not obj.unused_data and not obj.unconsumed_tail,'PNG decode length changed')
    previous=bytearray(stride);result=bytearray()
    for y in range(h):
        start=y*(stride+1);kind=data[start];row=bytearray(data[start+1:start+1+stride])
        if kind==1:
            for i in range(3,stride):row[i]=(row[i]+row[i-3])&255
        elif kind==2:
            for i in range(stride):row[i]=(row[i]+previous[i])&255
        elif kind in (3,4):
            for i in range(stride):
                a=row[i-3] if i>=3 else 0;b=previous[i];c=previous[i-3] if i>=3 else 0
                if kind==3:p=(a+b)//2
                else:
                    v=a+b-c;pa,pb,pc=abs(v-a),abs(v-b),abs(v-c)
                    p=a if pa<=pb and pa<=pc else b if pb<=pc else c
                row[i]=(row[i]+p)&255
        else:require(kind==0,'Invalid PNG filter')
        result.extend(row);previous=row
    return bytes(result)


def pixel_statistics(a,b):
    require(len(a)==len(b) and len(a)>0 and len(a)%3==0,'Pixel dimensions differ')
    return {'decoded_rgb_identical':a==b,'pixels_compared':len(a)//3,
            'scope':'Exact decoded RGB8 comparison, not a radiance or perception-quality score'}


def compare_pixels(root,manifests,core):
    out=[]
    for ordinal,base in enumerate(manifests['single_small']['images']):
        decoded={name:decode_rgb(safe(root,m['images'][ordinal]['path'],True),core) for name,m in manifests.items()}
        row={'source_frame':base['source_frame'],'camera_id':base['camera_id'],
             'pixel_sha256':{n:digest(b) for n,b in decoded.items()},'comparisons':{}}
        for a,b in [('single_small','single_soft'),('single_small','neutral'),('single_soft','neutral')]:
            stats=pixel_statistics(decoded[a],decoded[b]);require(not stats['decoded_rgb_identical'],f'Identical pixels for distinct lighting: {a}/{b}')
            row['comparisons'][a+'__'+b]=stats
        out.append(row)
        print(f'STEP53_PIXEL_COMPARISON {ordinal+1}/12',flush=True)
    return out


def preview(manifests):
    base=manifests['single_small'];sections=[]
    labels={'single_small':'Accepted small light · original images','single_soft':'One large soft light · new capture','neutral':'Four broad lights + world fill · new capture'}
    for ordinal,image in enumerate(base['images']):
        cards=[]
        for profile,m in manifests.items():
            im=m['images'][ordinal];marks=[]
            for p in im['people']:
                x,y=p['joints']['pelvis']['pixel_xy'];marks.append(f'<text x="{x+6}" y="{y-6}">{html.escape(p["id"])}</text>')
                for a,b in m['skeleton_edges']:
                    x,y=p['joints'][a]['pixel_xy'];u,v=p['joints'][b]['pixel_xy'];marks.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}"/>')
                for j in p['joints'].values():
                    x,y=j['pixel_xy'];marks.append(f'<circle cx="{x}" cy="{y}" r="2"/>')
            rel=posixpath.relpath(im['path'],'renders/lighting_step53');url=html.escape(rel,quote=True)
            title=html.escape(labels[profile]);cards.append(f'<article><h3>{title}</h3><div class="view"><img src="{url}" alt="{title}"><svg viewBox="0 0 1280 720">{"".join(marks)}</svg></div><a href="{url}">Original 1280 × 720 PNG</a></article>')
        title=f'{image["camera_id"]} · source frame {image["source_frame"]} · t={image["time_seconds"]:.12g} s'
        sections.append('<section><h2>'+html.escape(title)+'</h2><div class="row">'+''.join(cards)+'</div></section>')
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DanceMotion · lighting-only comparison</title><style>'
            'body{margin:20px;background:#111b23;color:#edf2f6;font:16px system-ui}h1{font-size:26px}h2{font-size:19px}h3{font-size:15px;font-weight:500}.row{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}article{background:#1e2c37;padding:12px;border-radius:8px}.view{position:relative}img{display:block;width:100%;height:auto}svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}svg line{stroke:#00e9ea;stroke-width:1}svg circle{fill:#ffcf39;stroke:#121212;stroke-width:.6}svg text{font-size:14px;fill:white;stroke:black;stroke-width:.4}.hide svg{display:none}a{color:#9fddff}p{max-width:1100px;line-height:1.5}@media(max-width:850px){.row{grid-template-columns:1fr}}</style>'
            '<h1>Same ten dancers, poses and cameras · three lighting conditions</h1><p>Each row is the same original camera and recorded timestamp. Left: reused accepted capture. Middle and right: new illumination only. The raw PNGs are unmarked. Geometric projections include hidden joint centers; no visibility or learned perception is claimed.</p><p><label><input id="overlay" type="checkbox" checked> Show the same geometric labels</label></p>'+''.join(sections)+
            '<script>document.getElementById("overlay").onchange=function(){document.body.classList.toggle("hide",!this.checked)}</script></html>').encode()
