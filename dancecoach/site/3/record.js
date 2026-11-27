const video = document.querySelector('video');
const statusLine = document.querySelector('[role=status]');
const record = document.querySelector('#record');
const stopButton = document.querySelector('#stop');
const keep = document.querySelector('#keep');
const discard = document.querySelector('#discard');
const importVideo = document.querySelector('#import-video');
const saveVideo = document.querySelector('#save-video');
let db, stream, take, url;
let capture;
function controls(mode) {
  record.disabled = mode !== 'empty';
  importVideo.disabled = mode !== 'empty';
  saveVideo.hidden = !['preview','saved'].includes(mode);
  stopButton.disabled = mode !== 'recording';
  keep.disabled = mode !== 'preview';
  discard.disabled = !['preview','saved'].includes(mode);
}
function releaseCamera() {
  stream?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  stream = null;
}
function preview(blob, saved) {
  take = blob;
  if (url) URL.revokeObjectURL(url);
  url = URL.createObjectURL(blob);
  video.src = url;
  saveVideo.href = url;
  const extension = blob.type.split(';')[0] === 'video/mp4' ? 'mp4' : 'webm';
  saveVideo.download = 'dancecoach-take.' + extension;
  video.controls = true;
  controls(saved ? 'saved' : 'preview');
  statusLine.textContent = saved ? 'Draft saved on this device.' : 'Replay your take before keeping it.';
}
importVideo.onchange = async () => {
  const file = importVideo.files[0];
  importVideo.value = '';
  if (!file) return;
  const mime = file.type || ({mp4:'video/mp4',webm:'video/webm'})[file.name.split('.').pop().toLowerCase()];
  if (!['video/mp4','video/webm'].includes(mime) || !file.size || file.size > 64*1024*1024) {
    statusLine.textContent = 'Choose a nonempty MP4 or WebM video up to 64 MiB.';
    return;
  }
  // Keep the original bytes. A local metadata check catches unreadable files
  // before the visitor can save or submit them.
  controls('busy');
  const blob = file.type ? file : file.slice(0,file.size,mime);
  const probe = document.createElement('video');
  const source = URL.createObjectURL(blob);
  try {
    statusLine.textContent = 'Opening video on this device…';
    await new Promise((resolve,reject) => {
      const timer = setTimeout(() => reject(Error('Video load timed out.')),15000);
      probe.onloadedmetadata = () => { clearTimeout(timer); resolve(); };
      probe.onerror = () => { clearTimeout(timer); reject(Error('Video could not open.')); };
      probe.preload = 'metadata';
      probe.src = source;
    });
    if (!(probe.videoWidth && probe.videoHeight)) throw Error('No video track.');
    video.muted = false;
    preview(blob,false);
  } catch {
    controls('empty');
    statusLine.textContent = 'This browser could not open the video. Choose another file.';
  } finally {
    probe.onerror = probe.onloadedmetadata = null;
    probe.removeAttribute('src');
    probe.load();
    URL.revokeObjectURL(source);
  }
};
function changeDraft(action) {
  return new Promise((resolve,reject) => {
    const tx = db.transaction('takes','readwrite');
    action(tx.objectStore('takes'));
    tx.oncomplete = resolve;
    tx.onabort = () => reject(tx.error);
  });
}
const open = indexedDB.open('dancecoach-recorder-v1',1);
open.onupgradeneeded = () => open.result.createObjectStore('takes');
open.onerror = () => statusLine.textContent = 'Draft storage is unavailable.';
open.onsuccess = () => {
  db = open.result;
  const read = db.transaction('takes').objectStore('takes').get('draft');
  read.onsuccess = () => {
    if (read.result) preview(read.result,true);
    else { controls('empty'); statusLine.textContent = 'Ready to record.'; }
  };
};
// The same stop path handles the button, camera loss and page suspension.
function stopCapture(message = '') {
  if (!capture) return;
  capture.stopping = true;
  capture.message ||= message;
  controls('busy');
  if (capture.recorder?.state === 'recording') capture.recorder.stop();
  else if (!capture.recorder && stream) releaseCamera();
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stopCapture('Recording stopped when the page went into the background.');
});
document.addEventListener('freeze', () => stopCapture('Recording stopped when the browser suspended this page.'));
window.addEventListener('pagehide', () => stopCapture('Recording stopped when you left the page.'));

record.onclick = async () => {
  controls('busy');
  const session = {stopping:false, message:''};
  capture = session;
  try {
    stream = await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'}},audio:false});
    const track = stream.getVideoTracks()[0];
    track.onended = () => {
      if (capture === session) stopCapture('The camera stopped during this take.');
    };
    if (!session.stopping) {
      video.controls = false;
      video.muted = true;
      video.srcObject = stream;
      await video.play();
    }
    if (session.stopping || document.hidden || track.readyState === 'ended') {
      releaseCamera();
      capture = null;
      controls('empty');
      statusLine.textContent = 'Camera start was interrupted. Tap Record to try again.';
      return;
    }
    const recorder = new MediaRecorder(stream);
    session.recorder = recorder;
    const chunks = [];
    recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
    recorder.onerror = () => stopCapture('The camera recording was interrupted.');
    recorder.onstop = () => {
      capture = null;
      releaseCamera();
      if (chunks.length) {
        preview(new Blob(chunks,{type:recorder.mimeType}),false);
        if (session.message) statusLine.textContent = session.message+' Replay the captured portion, then choose whether to keep it.';
      } else {
        controls('empty');
        statusLine.textContent = 'The camera returned no video. Tap Record to try again.';
      }
    };
    recorder.start(1000);
    controls('recording');
    statusLine.textContent = 'Recording on device…';
  } catch (err) {
    releaseCamera();
    capture = null;
    controls('empty');
    statusLine.textContent = session.stopping ? 'Camera start was interrupted. Tap Record to try again.' : 'Camera could not start: ' + err.message;
  }
};
stopButton.onclick = () => stopCapture();
keep.onclick = async () => {
  controls('busy');
  try { await changeDraft(store => store.put(take,'draft')); preview(take,true); }
  catch { controls('preview'); statusLine.textContent = 'Save failed. Your preview is still open.'; }
};
discard.onclick = async () => {
  const wasSaved = keep.disabled;
  controls('busy');
  try {
    await changeDraft(store => store.delete('draft'));
    video.removeAttribute('src'); video.load();
    URL.revokeObjectURL(url); url = null; take = null; saveVideo.removeAttribute('href');
    controls('empty'); statusLine.textContent = 'Take discarded.';
  } catch { controls(wasSaved?'saved':'preview'); statusLine.textContent = 'Could not discard the take.'; }
};

const submit = document.querySelector('#submit');
const accountStatus = document.querySelector('#private-status');
let uploading = false;
async function accountRequest(path, options = {}) {
  const response = await fetch('../private/takes' + path, {
    ...options, cache:'no-store',
    headers:options.headers
  });
  if (!response.ok) throw Error('Request failed (' + response.status + ')');
  return response;
}
async function refreshAccount() {
  const rows = await (await accountRequest('')).json();
  const list = document.querySelector('#takes');
  list.replaceChildren();
  for (const row of rows) {
    const item = document.createElement('li');
    item.textContent = 'Take '+row.id.slice(0,8)+' ';
    const play = document.createElement('button');
    play.textContent = 'Replay submitted copy';
    let remote;
    play.onclick = async () => {
      play.disabled = true;
      if (!remote) {
        remote = document.createElement('video');
        remote.controls = true; remote.playsInline = true;
        remote.setAttribute('aria-label', 'Submitted take '+row.id.slice(0,8));
        item.append(remote);
      }
      try {
        remote.src='../private/takes/'+row.id;
        await remote.play();
        accountStatus.textContent = 'Playing submitted copy · '+row.id.slice(0,8);
      } catch {
        play.disabled = false;
        accountStatus.textContent = 'Submitted copy could not play. Tap Replay submitted copy to try again.';
      }
    };
    const remove = document.createElement('button');
    remove.textContent = 'Delete submitted copy';
    remove.onclick = async () => {
      if (!confirm('Delete this submitted copy?')) return;
      try { await accountRequest('/'+row.id,{method:'DELETE'}); await refreshAccount(); }
      catch (err) { accountStatus.textContent = err.message; }
    };
    const discuss=document.createElement('a');
    discuss.textContent='Discuss this take';discuss.href='../4/#take='+row.id;
    const create=document.createElement('button'),revoke=document.createElement('button'),details=document.createElement('div');
    create.textContent='Create laptop review link';revoke.textContent='Revoke laptop access';
    create.onclick=async()=>{
      create.disabled=true;
      try{
        const {ticket}=await (await accountRequest('/'+row.id+'/review-link',{method:'POST'})).json();
        const link=new URL('../4/',location.href);
        link.hash=new URLSearchParams({take:row.id,ticket}).toString();
        const field=document.createElement('input');field.readOnly=true;field.value=link.href;
        const label=document.createElement('label');label.textContent='Single-use review link ';label.append(field);
        const copy=document.createElement('button');copy.textContent='Copy link';
        copy.onclick=async()=>{try{await navigator.clipboard.writeText(field.value);copy.textContent='Copied';}
          catch{field.focus();field.select();}};
        details.replaceChildren(label,copy,document.createTextNode(' Open within 10 minutes. The receiving browser can replay this take and discuss existing results for 30 minutes.'));
      }catch(err){details.textContent=err.message;}
      finally{create.disabled=false;}
    };
    revoke.onclick=async()=>{
      try{await accountRequest('/'+row.id+'/review-link',{method:'DELETE'});details.textContent='Laptop access revoked.';}
      catch(err){details.textContent=err.message;}
    };
    item.append(play,remove,discuss,create,revoke,details); list.append(item);
  }
  accountStatus.textContent = rows.length + ' private submissions.';
  submit.disabled = uploading || !take || discard.disabled;
}
refreshAccount().catch(err => {accountStatus.textContent = err.message;});
new MutationObserver(() => {submit.disabled = uploading || !take || discard.disabled;})
  .observe(discard,{attributes:true,attributeFilter:['disabled']});
submit.onclick = async () => {
  if (uploading || !take) return;
  uploading = true;
  submit.disabled = true;
  try {
    const recording = take;
    const openSession = () => accountRequest('/submission-session',{method:'POST'});
    if (navigator.locks) await navigator.locks.request('dancecoach-submission-session',openSession);
    else await openSession();
    const bytes = await recording.arrayBuffer();
    const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),v=>v.toString(16).padStart(2,'0')).join('');
    const receipt = await (await accountRequest('',{method:'POST',body:recording,headers:{'X-Content-SHA256':hash,'X-Reuse-Identical-Take':'1'}})).json();
    if (receipt.sha256 !== hash) throw Error('Receipt hash differs.');
    await refreshAccount();
    accountStatus.textContent = 'Private submission verified · '+receipt.id.slice(0,8);
  } catch(err) {accountStatus.textContent = err.message+'. Tap Submit to retry the same recording.'; }
  finally {uploading = false; submit.disabled = !take || discard.disabled;}
};
