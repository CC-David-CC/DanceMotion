const form = document.querySelector('form');
const transcript = document.querySelector('#history');
const player = document.querySelector('video');
const statusLine = document.querySelector('#status');
const key = form.dataset.memory || 'dancecoach.reference.phrase-v2.v1';
let turns = JSON.parse(sessionStorage.getItem(key) || '[]');
let playback = 0;
async function playEvidence(event) {
  const run = ++playback;
  player.pause();
  player.currentTime = event.start_s;
  try {
    await player.play();
    if (!form.dataset.clip) return;
    function checkEnd() {
      if (playback !== run || player.paused) return;
      if (player.currentTime >= event.end_s) {
        player.pause();
        player.currentTime = event.end_s;
      } else {
        requestAnimationFrame(checkEnd);
      }
    }
    checkEnd();
  } catch {
    if (run === playback) statusLine.textContent = 'Press play to inspect the selected interval.';
  }
}
function display(turn) {
  const article = document.createElement('article');
  const question = document.createElement('strong');
  question.textContent = turn.question;
  const answer = document.createElement('p');
  answer.textContent = turn.answer;
  article.append(question, answer);
  for (const event of turn.events) {
    const button = document.createElement('button');
    button.textContent = event.label + ' · ' + event.start_s + (form.dataset.clip ? '–' + event.end_s : '') + ' s';
    button.onclick = () => playEvidence(event);
    article.append(button);
  }
  transcript.append(article);
}
turns.forEach(display);
form.onsubmit = async e => {
  e.preventDefault();
  const question = form.querySelector('textarea').value.trim();
  if (!question) return;
  const button = form.querySelector('button');
  button.disabled = true;
  statusLine.textContent = 'Reading the performance record…';
  try {
    const result = await fetch(form.action, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,clip:form.dataset.clip,history:turns.slice(-4).map(({question,answer})=>({question,answer}))})});
    if (!result.ok) throw Error();
    const turn = {question, ...await result.json()};
    display(turn); turns.push(turn);
    sessionStorage.setItem(key,JSON.stringify(turns)); form.reset(); statusLine.textContent = '';
  } catch {statusLine.textContent = 'The coach could not answer. Please retry.';}
  finally {button.disabled = false;}
};
