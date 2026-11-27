"use strict";
const pair = document.querySelector("#pair");
const model = document.querySelector("#model");
const sample = document.querySelector("#sample");
const labels = {"studio/front":"Studio front","studio/orbit":"Studio diagonal","low-high/front":"Low camera · 0.55 m","low-high/orbit":"High camera · 2.80 m"};
async function start() {
  const response = await fetch("frames.json");
  if (!response.ok) throw Error("Camera data unavailable");
  const frames = await response.json();
  const images = new Map();
  for (const group of Object.keys(frames[0].pairs)) {
    pair.add(new Option(group.split("|").map(v => labels[v]).join(" + "), group));
  }
  pair.value = "studio/front|studio/orbit";
  // Decode the small fixture before enabling scrubbing so both views change together.
  await Promise.all(frames.flatMap(f => Object.values(f.views).map(async view => {
    const image = new Image();
    image.src = view.image;
    await image.decode();
    images.set(view.image,image);
  })));
  function render() {
    const frame = frames[Number(sample.value)-1];
    const names = pair.value.split("|");
    document.querySelector("#time").textContent = `Sample ${sample.value} of 12 · ${frame.time.toFixed(2)} s`;
    document.querySelectorAll("figure").forEach((figure,i) => {
      const view = frame.views[names[i]];
      const ctx = figure.querySelector("canvas").getContext("2d");
      ctx.drawImage(images.get(view.image),0,0);
      ctx.lineWidth=2;
      ctx.strokeStyle="#00ffff";
      ctx.beginPath(); ctx.arc(...view.truth,8,0,2*Math.PI); ctx.stroke();
      const point=view[model.value];
      if (point) {
        const [x,y]=point;
        ctx.strokeStyle="#ff9c38";
        ctx.beginPath(); ctx.moveTo(x-6,y); ctx.lineTo(x+6,y); ctx.moveTo(x,y-6); ctx.lineTo(x,y+6); ctx.stroke();
      }
      figure.querySelector("figcaption").textContent=labels[names[i]];
    });
    const result = frame.pairs[pair.value][model.value];
    document.querySelector("#decision").textContent = result.accepted
      ? `Reported wrist · ${result.error.toFixed(1)} cm from simulated wrist · ${result.error<=5?"within":"outside"} tolerance.`
      : "Wrist position withheld at this sample.";
    const accepted = frames.map(f=>f.pairs[pair.value][model.value]).filter(r=>r.accepted);
    const accurate = accepted.filter(r=>r.error<=5).length;
    document.querySelector("#summary").textContent = `Across 12 samples, ${accurate} accurate, ${accepted.length-accurate} outside tolerance, ${12-accepted.length} withheld.`;
  }
  for (const control of [pair,model,sample]) control.addEventListener("input",render);
  function restore() {
    const params = new URLSearchParams(location.hash.slice(1));
    const wanted = params.get("pair");
    pair.value = Object.hasOwn(frames[0].pairs,wanted) ? wanted : "studio/front|studio/orbit";
    model.value = params.get("model")==="refined" ? "refined" : "raw";
    const number = Number(params.get("sample"));
    sample.value = Number.isInteger(number) && number>=1 && number<=frames.length ? number : 1;
    render();
  }
  for (const control of [pair,model,sample]) control.addEventListener("input", () => {
    const params = new URLSearchParams({pair:pair.value,model:model.value,sample:sample.value});
    history.replaceState(null,"","#"+params);
  });
  window.addEventListener("hashchange",restore);
  restore();
}
start().catch(()=>document.querySelector("#decision").textContent="Could not load this replay. Reload to try again.");
