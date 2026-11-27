"""Package a reviewed synthetic take and its synchronized movies for the Page 6 static host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def read(path):
    return json.loads(path.read_text())


def export(source,destination,clip):
    reviewed=read(source/'review.json')
    takes=[r for r in reviewed['takes'] if r['clip']==clip]
    if not takes:
        raise ValueError(f'No reviewed capture for {clip}')
    destination.mkdir(parents=True,exist_ok=True)
    stances=set()
    for take in takes:
        meta=read(source/clip/take['rig']/'motion-check.json')['physics']
        assert meta['original_pass']
        stances.add(Path(meta['source']).parent.name)
        for room in take['rooms'].values():
            movie=Path(room['movie'])
            assert movie.parts[:2]==(clip,take['rig']) and '..' not in movie.parts
            with (source/movie).open('rb') as stream:
                assert hashlib.file_digest(stream,'sha256').hexdigest()==room['sha256']
            target=destination/movie
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                with target.open('rb') as stream:
                    if hashlib.file_digest(stream,'sha256').hexdigest()==room['sha256']:
                        continue
                raise ValueError(f'A different published movie already occupies {target}')
            try:
                os.link(source/movie,target)
            except OSError:
                shutil.copyfile(source/movie,target)
    side,=stances
    advertised=dict(cameras=reviewed['cameras'],takes=takes)
    (destination/'review.json').write_text(json.dumps(advertised,indent=2)+'\n')
    data=json.dumps(advertised).replace('<',r'\u003c')
    html=Path(__file__).with_name('dip_review_template.html').read_text().replace('__REPORT__',data)
    html=html.replace('__STANCE__',{'right-stance':'right','left-stance':'left'}[side])
    # The public host permits same-origin external scripts and styles.
    for tag,name,element in [('style','balance.css','<link rel="stylesheet" href="balance.css">'),
                             ('script','balance.js','<script src="balance.js"></script>')]:
        before,contents=html.split(f'<{tag}>')
        body,after=contents.split(f'</{tag}>')
        (destination/name).write_text(body.lstrip('\n'))
        html=before+element+after
    (destination/'index.html').write_text(html)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--clip',required=True)
    a=p.parse_args()
    export(a.source,a.destination,a.clip)
