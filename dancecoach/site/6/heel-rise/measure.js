async function setup(section) {
  const video = section.querySelector("video");
  const output = section.querySelector(".measure");
  const response = await fetch(section.dataset.scale + ".json");
  if (!response.ok) throw Error("samples unavailable");
  const frames = await response.json();
  function show(time) {
    const index = Math.min(frames.length - 1, Math.floor(time * 25 + 0.00001));
    const [sim, left, right, forceL, forceR] = frames[index];
    output.textContent = "Simulation " + sim.toFixed(2) + " s · Heel height L / R " +
      left.toFixed(1) + " / " + right.toFixed(1) + " cm · Forefoot load L / R " +
      Math.round(forceL) + " / " + Math.round(forceR) + " N";
  }
  show(video.currentTime);
  video.addEventListener("seeked", () => show(video.currentTime));
  if (video.requestVideoFrameCallback) {
    const onFrame = (_, frame) => {
      show(frame.mediaTime);
      video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
  } else {
    video.addEventListener("timeupdate", () => show(video.currentTime));
  }
  const params = new URLSearchParams(location.search);
  const frame = Number(params.get("frame"));
  if (params.get("scale") === section.dataset.scale && params.has("frame") &&
      Number.isInteger(frame) && frame >= 0 && frame < frames.length) {
    const seek = () => { video.currentTime = frame / 25; };
    if (video.readyState >= 1) seek();
    else video.addEventListener("loadedmetadata", seek, {once:true});
  }
  section.querySelector("button").onclick = () => {
    video.pause();
    video.currentTime = 3;
  };
}
for (const section of document.querySelectorAll("[data-scale]")) {
  setup(section).catch(() => section.querySelector(".measure").textContent = "Measurements unavailable.");
}
