'use strict';
(function () {
  const data = JSON.parse(document.getElementById('evidence').textContent);
  const ids = ['frame', 'lighting', 'person', 'category', 'overlay', 'bones'];
  const ui = Object.fromEntries(ids.map(id => [id, document.getElementById(id)]));
  function option(select, value, text) {
    const o = document.createElement('option'); o.value = String(value); o.textContent = text; select.appendChild(o);
  }
  for (const f of data.frames) option(ui.frame, f, `Frame ${f} · nominal ${(f - 1) / 100} s`);
  for (const [v, t] of [['single_small','Accepted small light'], ['single_soft','Single soft light'], ['neutral','Broad room lighting']]) option(ui.lighting,v,t);
  option(ui.person,'all','All dancers'); for (const p of data.people) option(ui.person,p,p);
  option(ui.category,'all','All classifications'); for (const c of Object.keys(data.counts)) option(ui.category,c,c.replaceAll('_',' '));
  const ns = 'http://www.w3.org/2000/svg';
  function svgNode(tag, attrs) {
    const n = document.createElementNS(ns,tag); for (const [k,v] of Object.entries(attrs)) n.setAttribute(k,String(v)); return n;
  }
  function details(r) {
    document.getElementById('selection').textContent = `${r.person_id} · ${r.joint} · ${r.camera_id} · frame ${r.source_frame}: ${r.surface.classification.replaceAll('_',' ')}`;
    document.getElementById('details').textContent = JSON.stringify(r,null,2);
  }
  function draw() {
    const f = Number(ui.frame.value), profile = ui.lighting.value;
    document.getElementById('selection').textContent = 'Select a projected joint in the current view.';
    document.getElementById('details').textContent = 'No point selected.';
    const views = document.getElementById('views'); views.replaceChildren();
    document.getElementById('totals').textContent = 'All 3,840 queries: '+Object.entries(data.counts).map(([k,v]) => `${k.replaceAll('_',' ')} ${v}`).join(' · ');
    for (const cam of data.cameras) {
      const im = data.images[profile].find(i => i.source_frame === f && i.camera_id === cam);
      if (!im) throw new Error('Missing accepted image');
      const rows = data.queries.filter(r => r.source_frame === f && r.camera_id === cam && (ui.person.value === 'all' || r.person_id === ui.person.value));
      const card = document.createElement('article'), title = document.createElement('h2'), view = document.createElement('div');
      title.textContent = `${cam} · frame ${f} · ${profile.replaceAll('_',' ')}`; view.className = 'view';
      const image = document.createElement('img'); image.src = im.src; image.alt = title.textContent; view.appendChild(image);
      const svg = svgNode('svg',{viewBox:'0 0 1280 720','aria-label':'First-surface geometric overlays'});
      if (ui.overlay.checked) {
        for (const pid of data.people) {
          const ps = rows.filter(r => r.person_id === pid), joints = Object.fromEntries(ps.map(r => [r.joint,r]));
          if (ui.bones.checked) for (const [a,b] of data.skeleton_edges) {
            if (!joints[a] || !joints[b]) continue;
            const [x,y] = joints[a].original_projection.pixel_xy, [u,v] = joints[b].original_projection.pixel_xy;
            svg.appendChild(svgNode('line',{x1:x,y1:y,x2:u,y2:v}));
          }
          if (joints.pelvis) {
            const [x,y] = joints.pelvis.original_projection.pixel_xy, text = svgNode('text',{x:x+6,y:y-6});
            text.textContent = pid; svg.appendChild(text);
          }
          for (const r of ps) {
            const s = r.surface, cat = s.classification;
            if (ui.category.value !== 'all' && ui.category.value !== cat) continue;
            const [x,y] = r.original_projection.pixel_xy;
            const circle = svgNode('circle',{cx:x,cy:y,r:cat==='other_dancer'?4:2.6,class:cat,tabindex:0,role:'button','aria-label':`${pid} ${r.joint} ${cat}`});
            const tip = svgNode('title',{}); tip.textContent = `${pid}/${r.joint}: ${cat}; first object ${s.hit ? s.hit.object_name : 'none'}`; circle.appendChild(tip);
            circle.addEventListener('click',() => details(r)); circle.addEventListener('focus',() => details(r));
            circle.addEventListener('keydown',event => { if(event.key==='Enter' || event.key===' ') {event.preventDefault();details(r);} });
            svg.appendChild(circle);
          }
        }
      }
      view.appendChild(svg); const link = document.createElement('a');link.href=im.src;link.textContent='Original unmodified 1280 × 720 PNG';
      card.append(title,view,link);views.appendChild(card);
    }
  }
  for (const u of Object.values(ui)) u.addEventListener('change',draw);
  draw();
})();
